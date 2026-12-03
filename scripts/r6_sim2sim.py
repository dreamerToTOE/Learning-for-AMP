"""Run frozen G1 Actors in an independent native MuJoCo CPU feedback loop."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from r6_actor import load_actor, require_cpu


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
SIDE = ("left", "right")


class G1Simulation:
    def __init__(self, xml, config, floor_mode="single"):
        digest = hashlib.sha256(xml.read_bytes()).hexdigest()
        if digest != config["robot_sha256"]:
            raise ValueError(f"Unexpected G1 MJCF SHA-256: {digest}")
        spec = mj.MjSpec.from_file(str(xml))
        if floor_mode == "dual":
            # The second plane is the one isolated by Newton's ground* SensorContact filter.
            spec.worldbody.add_geom(name="ground_plane", type=mj.mjtGeom.mjGEOM_PLANE,
                                    size=(0.0, 0.0, 0.05), friction=(1e-4, .005, .0001))
        m = spec.compile()
        self.model, self.data, self.config = m, mj.MjData(m), config
        self.floor_mode = floor_mode
        assert (m.nq, m.nv, m.nu, m.nbody - 2) == (36, 35, 29, 30)
        assert m.body("head_link").jntnum.item() == 0 and m.joint(0).name == "root"
        assert np.array_equal(m.jnt_qposadr[1:], np.arange(7, 36))
        assert np.array_equal(m.jnt_dofadr[1:], np.arange(6, 35))
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
        assert np.all(m.jnt_limited[1:]) and np.all(m.jnt_actfrclimited[1:])
        self.joint_names = [m.joint(j).name for j in range(1, m.njnt)]
        self.pelvis = m.body("pelvis").id
        self.key_ids = [m.body(n).id for n in config["key_bodies"]]
        self.foot_ids = [m.body(n).id for n in FEET]
        self.r2_forbidden = np.array([b for b in range(1, m.nbody)
                                      if m.body(b).name not in config["r2_allowed_contact_bodies"]])
        self.r3_forbidden = np.array([b for b in range(1, m.nbody) if b not in self.foot_ids])
        self.spheres = [np.flatnonzero((m.geom_bodyid == i) & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
                                       & (m.geom_contype != 0)) for i in self.foot_ids]
        assert len(self.spheres[0]) == len(self.spheres[1]) > 0
        self.axes = m.jnt_axis[1:].copy()
        assert np.allclose(np.linalg.norm(self.axes, axis=1), 1.)
        # Slot order is the non-root body traversal, including head_link's identity rotation.
        self.hinge_slots = m.jnt_bodyid[1:] - 2
        assert len(np.unique(self.hinge_slots)) == 29
        assert set(range(30)) - set(self.hinge_slots) == {m.body("head_link").id - 2}
        self.ground_sensor_id = m.geom("ground_plane" if floor_mode == "dual" else "floor").id
        self.ground_ids = {m.geom("floor").id, self.ground_sensor_id}

        m.opt.timestep = 1 / config["simulation_hz"]
        self.decimation = round(config["simulation_hz"] / config["control_hz"])
        assert np.isclose(self.decimation * m.opt.timestep, 1 / config["control_hz"])
        m.opt.solver = mj.mjtSolver.mjSOL_NEWTON
        m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_MULTICCD)
        for key, value in config["solver"].items():
            setattr(m.opt, key, value)

        self.kp = m.jnt_stiffness[1:].copy()
        self.kd = m.dof_damping[6:].copy()
        self.effort = m.jnt_actfrcrange[1:, 1].copy()
        assert np.array_equal(-self.effort, m.jnt_actfrcrange[1:, 0])
        assert (self.kp > 0).all() and (self.kd > 0).all() and (self.effort > 0).all()
        # Newton consumes MJCF passive gains into its position actuator and uses a unit transmission.
        m.jnt_stiffness[:] = 0.
        m.dof_damping[:] = 0.
        m.actuator_gear[:] = 0.
        m.actuator_gear[:, 0] = 1.
        m.actuator_gaintype[:] = mj.mjtGain.mjGAIN_FIXED
        m.actuator_biastype[:] = mj.mjtBias.mjBIAS_AFFINE
        m.actuator_gainprm[:] = 0.
        m.actuator_gainprm[:, 0] = self.kp
        m.actuator_biasprm[:] = 0.
        m.actuator_biasprm[:, 1] = -self.kp
        m.actuator_biasprm[:, 2] = -self.kd
        m.actuator_forcelimited[:] = 1
        m.actuator_forcerange[:] = np.column_stack((-self.effort, self.effort))
        m.actuator_ctrllimited[:] = 0  # Actor applies the frozen policy's position bound.

        self.wrench = np.zeros(6)
        self.jac = np.zeros((3, m.nv))

    def reset(self, init):
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        quat = np.asarray(init["root_quat_xyzw"])
        if quat.shape != (4,) or not np.isclose(np.linalg.norm(quat), 1, atol=1e-5):
            raise ValueError("Expected a finite unit xyzw root quaternion")
        rotation = Rotation.from_quat(quat).as_matrix()
        omega = np.asarray(init["root_ang_vel_world"])
        com_offset = rotation @ m.body_ipos[self.pelvis]
        d.qpos[:] = np.r_[init["root_pos"], quat[[3, 0, 1, 2]], init["joint_pos"]]
        # MotionLib/Newton linear velocity is the COM's world velocity, angular velocity is world.
        d.qvel[:] = np.r_[np.asarray(init["root_vel_world"]) - np.cross(omega, com_offset),
                        rotation.T @ omega, init["joint_vel"]]
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise ValueError("Non-finite reset state")
        mj.mj_forward(m, d)

    def velocities(self):
        rotation = self.data.xmat[self.pelvis].reshape(3, 3)
        omega = rotation @ self.data.qvel[3:6]
        vel = self.data.qvel[:3] + np.cross(omega, rotation @ self.model.body_ipos[self.pelvis])
        return vel, omega

    def observation(self, command):
        d = self.data
        root = d.qpos[:3]
        rotation = d.xmat[self.pelvis].reshape(3, 3)
        joint_mats = Rotation.from_rotvec(self.axes * d.qpos[7:, None]).as_matrix()
        joint_features = np.tile([1., 0., 0., 0., 0., 1.], (30, 1))
        joint_features[self.hinge_slots] = joint_mats[:, :, [0, 2]].transpose(0, 2, 1).reshape(29, 6)
        vel, omega = self.velocities()
        terms = [root[2:3], rotation[:, [0, 2]].T.ravel(), vel, omega,
                 joint_features.ravel(), d.qvel[6:], (d.xpos[self.key_ids] - root).ravel()]
        if command is not None:
            if not np.isfinite(command):
                raise ValueError("Non-finite speed command")
            terms.append([command])
        return np.concatenate(terms).astype(np.float32)

    def servo_check(self):
        m, d = self.model, self.data
        q = m.qpos0[7:]
        error = np.linspace(-3.0, 3.0, 29)
        velocity = np.linspace(-2.0, 2.0, 29)
        mj.mj_resetData(m, d)
        d.qvel[6:] = velocity
        d.ctrl[:] = q + error
        mj.mj_forward(m, d)
        expected = np.clip(self.kp * error - self.kd * velocity, -self.effort, self.effort)
        difference = float(np.max(np.abs(expected - d.qfrc_actuator[6:])))
        if difference > 1e-8:
            raise AssertionError(f"Position servo torque mismatch {difference}")
        return difference

    def ground_contacts(self):
        m, d = self.model, self.data
        measured = np.zeros((m.nbody, 3))
        combined = np.zeros_like(measured)
        tangential_sum = np.zeros(2)
        normal_sum = np.zeros(2)
        for i in range(d.ncon):
            contact = d.contact[i]
            geom1, geom2 = contact.geom
            if geom1 in self.ground_ids:
                ground, body, sign = geom1, m.geom_bodyid[geom2], 1
            elif geom2 in self.ground_ids:
                ground, body, sign = geom2, m.geom_bodyid[geom1], -1
            else:
                continue
            if body == 0 or contact.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, i, self.wrench)
            contact_frame = contact.frame.reshape(3, 3)
            force = sign * (contact_frame.T @ self.wrench[:3])
            combined[body] += force
            if ground == self.ground_sensor_id:
                measured[body] += force
            if body in self.foot_ids and self.wrench[0] > 0:
                side = self.foot_ids.index(body)
                mj.mj_jac(m, d, self.jac, None, contact.pos, body)
                tangential_sum[side] += self.wrench[0] * np.linalg.norm((self.jac @ d.qvel)[:2])
                normal_sum[side] += self.wrench[0]
        slip = np.divide(tangential_sum, normal_sum, out=np.zeros(2), where=normal_sum > 0)
        return measured, combined, slip

    def stop_reasons(self, policy, measured):
        if policy == "r2":
            return ["nonfoot_contact"] if (np.abs(measured[self.r2_forbidden]).max()
                                           > self.config["r2_disallowed_component_n"]) else []
        root_up = self.data.xmat[self.pelvis, 8]
        return [name for name, flag in (
            ("low_pelvis", self.data.qpos[2] < self.config["r3_min_pelvis_height_m"]),
            ("pelvis_tilt", root_up < np.cos(np.deg2rad(self.config["r3_max_pelvis_tilt_deg"]))),
            ("nonfoot_contact", np.linalg.norm(measured[self.r3_forbidden], axis=1).max()
             > self.config["foot_contact_n"]),
        ) if flag]

    def advance(self, target):
        self.data.ctrl[:] = target
        mj.mj_step(self.model, self.data, nstep=self.decimation)

    @torch.inference_mode()
    def run(self, case, actor, steps):
        m, d = self.model, self.data
        self.reset(case["init"])
        command = case["command_m_s"]
        origin = d.qpos[:3].copy()
        dt = self.decimation * m.opt.timestep
        trace = {k: [] for k in ("observation", "target", "qpos", "qvel", "root_vx", "foot_force",
                                 "all_foot_force", "foot_xy", "flight", "contact_slip", "inference_ms")}
        terminal = "TIME"
        reasons = []
        for step in range(1, steps + 1):
            obs = self.observation(command)
            since = perf_counter()
            target = actor(torch.from_numpy(obs)).numpy()
            elapsed_ms = (perf_counter() - since) * 1000
            self.advance(target)
            if not np.isclose(d.time, step * dt, atol=1e-10) or any(item.number for item in d.warning):
                raise RuntimeError(f"Native MuJoCo numerical warning or time reset at {case['id']}:{step}")
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise FloatingPointError(f"Non-finite native simulation at {case['id']}:{step}")
            mj.mj_forward(m, d)
            measured, combined, slip = self.ground_contacts()
            foot_force = np.linalg.norm(measured[self.foot_ids], axis=1)
            all_foot_force = np.linalg.norm(combined[self.foot_ids], axis=1)
            sole_z = np.array([(d.geom_xpos[g, 2] - m.geom_size[g, 0]).min() for g in self.spheres])
            flight = bool((foot_force < self.config["foot_contact_n"]).all()
                          and (sole_z > self.config["flight_clearance_m"]).all())
            values = (obs, target, d.qpos.copy(), d.qvel.copy(), self.velocities()[0][0], foot_force,
                      all_foot_force, d.xpos[self.foot_ids, :2].copy(), flight, slip, elapsed_ms)
            for column, value in zip(trace.values(), values, strict=True):
                column.append(value)
            reasons = self.stop_reasons(case["policy"], measured)
            if reasons:
                terminal = "FAIL"
                break
        trace = {name: np.asarray(values) for name, values in trace.items()}
        n = len(trace["observation"])
        foot_contact = trace["foot_force"] >= self.config["foot_contact_n"]
        true_foot_contact = trace["all_foot_force"] >= self.config["foot_contact_n"]
        stance = foot_contact[foot_contact.sum(axis=1) == 1, 0]
        adjacent = foot_contact[1:] & foot_contact[:-1]
        slip_proxy = np.linalg.norm(np.diff(trace["foot_xy"], axis=0), axis=-1) * adjacent
        contact_slip = trace["contact_slip"] * true_foot_contact
        forward_m, lateral_m, _ = d.qpos[:3] - origin
        flight = trace["flight"]
        result = {
            **{k: case[k] for k in ("id", "policy", "split", "seed", "command_m_s", "initial_skill", "phase_s")},
            "terminal": terminal, "fall_reasons": reasons, "steps": n, "physics_steps": n * self.decimation,
            "duration_s": n * dt, "forward_m": float(forward_m), "lateral_m": float(lateral_m),
            "mean_forward_m_s": float(forward_m / (n * dt)),
            "mae_vx_full_m_s": (float(np.abs(np.pad(trace["root_vx"], (0, steps - n)) - command).mean())
                                 if command is not None else None),
            "foot_support_switches": int(np.count_nonzero(stance[1:] != stance[:-1])),
            "foot_slip_m": dict(zip(SIDE, slip_proxy.sum(axis=0).tolist(), strict=True)),
            "foot_slip_speed_m_s": {name: float(slip_proxy[:, i].sum() / (adjacent[:, i].sum() * dt))
                                     if adjacent[:, i].any() else None for i, name in enumerate(SIDE)},
            "native_contact_point_slip_m": dict(zip(SIDE, (contact_slip.sum(axis=0) * dt).tolist(), strict=True)),
            "flight_bouts": int((flight & ~np.r_[False, flight[:-1]]).sum()),
            "pelvis_height_p05_m": float(np.quantile(trace["qpos"][:, 2], 0.05)),
            "first_control_qpos": trace["qpos"][0].tolist(),
        }
        return result, trace

    def parameters(self):
        m = self.model
        return {
            "floor_mode": self.floor_mode,
            "simulation_hz": 1 / m.opt.timestep, "control_decimation": self.decimation,
            "gravity_m_s2": m.opt.gravity.tolist(), "robot_mass_kg": float(m.body_mass.sum()),
            "passive_damping_after_alignment": m.dof_damping[6:].tolist(),
            "key_bodies": self.config["key_bodies"],
            "free_joint_body_com_offset_m": m.body_ipos[self.pelvis].tolist(),
            "servo_max_torque_equation_error_nm": self.servo_check(),
            "joint_names": self.joint_names, "joint_axes": self.axes.tolist(),
            "joint_ranges_rad": m.jnt_range[1:].tolist(), "observation_hinge_slots": self.hinge_slots.tolist(),
            "kp": self.kp.tolist(), "kd": self.kd.tolist(), "torque_limit_nm": self.effort.tolist(),
            "armature": m.dof_armature[6:].tolist(), "friction_loss": m.dof_frictionloss[6:].tolist(),
            "floor_geometries": {m.geom(i).name: {"friction": m.geom_friction[i].tolist(),
                                  "solref": m.geom_solref[i].tolist(), "solimp": m.geom_solimp[i].tolist()}
                                  for i in sorted(self.ground_ids)},
        }


def main():
    require_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/r6/sim2sim.json"))
    parser.add_argument("--select", choices=("all", "fixed-r2"), default="all")
    parser.add_argument("--floor", choices=("single", "dual"), default="single")
    args = parser.parse_args()
    r6 = (Path(__file__).resolve().parents[1].parent / "r6").resolve()
    output = args.output.resolve()
    if not output.is_relative_to(r6) or output == r6:
        parser.error("Choose a new output directory under ../r6")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    cases = json.loads(args.cases.read_text())
    if args.select == "fixed-r2":
        cases = [case for case in cases if case["policy"] == "r2" and case["split"] == "fixed"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        parser.error("Expected nonempty and uniquely identified reset cases")
    actors = {name: load_actor(args.models / f"{name}_actor.pt") for name in {c["policy"] for c in cases}}
    sim = G1Simulation(args.xml, config, args.floor)
    parameters = sim.parameters()
    records, traces = [], {}
    since = perf_counter()
    steps = config["duration_s"] * config["control_hz"]
    for case in cases:
        result, trace = sim.run(case, actors[case["policy"]], steps)
        records.append(result)
        traces.update({f"{case['id']}__{name}": values for name, values in trace.items()})
        print(f"{case['id']}: {result['terminal']} in {result['steps']} controls", flush=True)
    require_cpu()
    result = {"mujoco": mj.__version__, "device": "cpu", "cuda_initialized": False, "parameters": parameters,
              "wall_seconds_excluding_model_construction_and_serialization": perf_counter() - since,
              "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(), "episodes": records}
    np.savez_compressed(output / "traces.npz", **traces)
    (output / "episodes.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
