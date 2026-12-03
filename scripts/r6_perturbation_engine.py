"""Single-factor and held-out perturbations for the frozen CPU G1 loop."""

from collections import deque

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from r6_actor import require_cpu
from r6_sim2sim import G1Simulation


DEFAULTS = {
    "friction": 1.0,
    "action_delay_substeps": 0,
    "action_delay_controls": 0,
    "observation_delay_controls": 0,
    "mass_scale": 1.0,
    "trunk_mass_scale": 1.0,
    "torso_com_x_m": 0.0,
    "kp_scale": 1.0,
    "kd_scale": 1.0,
    "torque_scale": 1.0,
    "height_bias_m": 0.0,
    "vx_bias_m_s": 0.0,
    "velocity_noise_std_m_s": 0.0,
    "yaw_bias_deg": 0.0,
    "noise_seed": 0,
}


class PerturbedG1(G1Simulation):
    def __init__(self, xml, config, perturbation):
        require_cpu()
        unknown = perturbation.keys() - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"Unknown perturbation keys: {sorted(unknown)}")
        self.perturbation = {**DEFAULTS, **perturbation}
        p = self.perturbation
        if not np.isfinite(list(p.values())).all():
            raise ValueError("Perturbation values must be finite")
        for key in ("action_delay_substeps", "action_delay_controls", "observation_delay_controls", "noise_seed"):
            if not isinstance(p[key], int) or p[key] < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        for key in ("friction", "mass_scale", "trunk_mass_scale", "kp_scale", "kd_scale", "torque_scale"):
            if p[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if p["velocity_noise_std_m_s"] < 0:
            raise ValueError("Velocity noise standard deviation must be nonnegative")

        super().__init__(xml, config)
        if p["action_delay_substeps"] > self.decimation:
            raise ValueError("Use the control-step queue for delays longer than one control period")
        self.action_delay = p["action_delay_substeps"] + p["action_delay_controls"] * self.decimation
        self.floor = self.model.geom("floor").id
        self.torso = self.model.body("torso_link").id
        self.contact_geoms = self._configure_friction(p["friction"])
        self._configure_body()
        self._configure_actuator()
        self.yaw = Rotation.from_euler("z", p["yaw_bias_deg"], degrees=True).as_matrix()

    def _configure_friction(self, mu):
        m = self.model
        floor = self.floor
        collision_mask = ((m.geom_contype & m.geom_conaffinity[floor])
                          | (m.geom_conaffinity & m.geom_contype[floor]))
        geoms = np.flatnonzero(collision_mask & (m.geom_bodyid != 0))
        assert len(geoms) and m.npair == 0
        # Floor priority takes precedence over max() without changing robot/robot collisions.
        for field in ("geom_condim", "geom_solref", "geom_solimp", "geom_solmix", "geom_margin", "geom_gap"):
            values = getattr(m, field)
            assert np.array_equal(values[geoms], np.broadcast_to(values[floor], values[geoms].shape)), field
        assert np.all(m.geom_priority[geoms] == m.geom_priority[floor])
        assert np.all(m.geom_friction[geoms] == m.geom_friction[floor])
        if mu != m.geom_friction[floor, 0]:
            m.geom_priority[floor] = m.geom_priority[geoms].max() + 1
            m.geom_friction[floor, 0] = mu
        return geoms

    def _configure_body(self):
        m, d, p = self.model, self.data, self.perturbation
        self.nominal_mass = m.body_mass.copy()
        self.nominal_inertia = m.body_inertia.copy()
        self.nominal_torso_com = m.body_ipos[self.torso].copy()
        factors = np.full(m.nbody, p["mass_scale"])
        factors[0] = 1.
        factors[[self.pelvis, self.torso]] *= p["trunk_mass_scale"]
        if np.any(factors != 1.) or p["torso_com_x_m"]:
            m.body_mass[:] *= factors
            m.body_inertia[:] *= factors[:, None]
            m.body_ipos[self.torso, 0] += p["torso_com_x_m"]
            mj.mj_setConst(m, d)
        np.testing.assert_allclose(m.body_mass, self.nominal_mass * factors, atol=0, rtol=1e-14)
        np.testing.assert_allclose(m.body_inertia, self.nominal_inertia * factors[:, None], atol=0, rtol=1e-14)
        np.testing.assert_allclose(m.body_ipos[self.torso] - self.nominal_torso_com,
                                   [p["torso_com_x_m"], 0., 0.], atol=1e-16, rtol=0)
        np.testing.assert_allclose(m.body_subtreemass[self.pelvis], m.body_mass.sum(), atol=1e-12)

    def _configure_actuator(self):
        m, p = self.model, self.perturbation
        self.kp *= p["kp_scale"]
        self.kd *= p["kd_scale"]
        self.effort *= p["torque_scale"]
        m.actuator_gainprm[:, 0] = self.kp
        m.actuator_biasprm[:, 1] = -self.kp
        m.actuator_biasprm[:, 2] = -self.kd
        m.actuator_forcerange[:] = np.column_stack((-self.effort, self.effort))
        m.jnt_actfrcrange[1:] = m.actuator_forcerange

    def reset(self, init):
        super().reset(init)
        self.last_action = self.data.qpos[7:].copy()
        self.last_source = -1
        self.pending = deque()
        self.ticks = 0
        n = self.perturbation["observation_delay_controls"]
        self.observation_queue = deque(maxlen=n + 1)
        self.true_observations = []
        self.sampled_observations = []
        self.applied_targets = []
        self.applied_source_steps = []
        self.live_friction = []
        self.pelvis_pitch = []

    def observation(self, command):
        p = self.perturbation
        true = super().observation(command)
        sample = true.copy()
        if p["height_bias_m"]:
            sample[0] += p["height_bias_m"]
        if p["yaw_bias_deg"]:
            sample[1:7] = (sample[1:7].reshape(2, 3) @ self.yaw.T).ravel()
            sample[7:10] = self.yaw @ sample[7:10]
            sample[10:13] = self.yaw @ sample[10:13]
            sample[222:237] = (sample[222:237].reshape(5, 3) @ self.yaw.T).ravel()
        if p["vx_bias_m_s"]:
            sample[7] += p["vx_bias_m_s"]
        if p["velocity_noise_std_m_s"]:
            sample[7:10] += self.rng.normal(0., p["velocity_noise_std_m_s"], size=3).astype(np.float32)
        self.true_observations.append(true)
        self.sampled_observations.append(sample)
        self.observation_queue.append(sample)
        return self.observation_queue[0]

    def advance(self, target):
        start = self.ticks
        stop = start + self.decimation
        source_steps = np.empty(self.decimation, dtype=np.int64)
        if not self.action_delay:
            super().advance(target)
            self.last_action = target
            source_steps.fill(start // self.decimation)
        else:
            self.pending.append((start + self.action_delay, start // self.decimation, target))
            current = start
            while current < stop:
                if self.pending[0][0] == current:
                    _, self.last_source, self.last_action = self.pending.popleft()
                next_tick = min(self.pending[0][0], stop) if self.pending else stop
                self.data.ctrl[:] = self.last_action
                mj.mj_step(self.model, self.data, nstep=next_tick - current)
                source_steps[current - start:next_tick - start] = self.last_source
                current = next_tick
        self.ticks = stop
        self.applied_targets.append(self.last_action.copy())
        self.applied_source_steps.append(source_steps)

    def live_floor_values(self, feet_only=True):
        rows = []
        m, d = self.model, self.data
        for i in range(d.ncon):
            contact = d.contact[i]
            a, b = contact.geom
            if a != self.floor and b != self.floor:
                continue
            other = b if a == self.floor else a
            if contact.efc_address < 0 or (feet_only and m.geom_bodyid[other] not in self.foot_ids):
                continue
            rows.append(contact.friction[:2].copy())
        return rows

    def ground_contacts(self):
        measured, combined, slip = super().ground_contacts()
        self.live_friction.extend(self.live_floor_values())
        # An elevated body +X axis indicates backward lean.
        self.pelvis_pitch.append(float(np.degrees(np.arcsin(np.clip(
            self.data.xmat[self.pelvis, 6], -1, 1)))))
        return measured, combined, slip

    def parameters(self):
        result = super().parameters()
        m = self.model
        probe = mj.MjData(m)
        probe.qpos[2] -= 0.08
        current = self.data
        try:
            self.data = probe
            mj.mj_forward(m, probe)
            foot_contacts = self.live_floor_values()
        finally:
            self.data = current
        if not foot_contacts:
            raise AssertionError("Canonical friction probe made no floor/foot contact")
        effective = np.asarray(foot_contacts)
        mu = self.perturbation["friction"]
        np.testing.assert_allclose(effective, mu, atol=1e-12, rtol=0)
        result.update({
            "perturbation": self.perturbation,
            "live_floor_probe_contact_count": len(foot_contacts),
            "live_floor_probe_tangent_mu_min_max": [float(effective.min()), float(effective.max())],
            "ground_collision_geom_count": int(len(self.contact_geoms)),
            "floor_contact_priority": int(m.geom_priority[self.floor]),
            "nominal_robot_mass_kg": float(self.nominal_mass.sum()),
            "robot_subtree_mass_kg": float(m.body_subtreemass[self.pelvis]),
            "pelvis_mass_kg": float(m.body_mass[self.pelvis]),
            "torso_mass_kg": float(m.body_mass[self.torso]),
            "pelvis_inertia_kg_m2": m.body_inertia[self.pelvis].tolist(),
            "torso_inertia_kg_m2": m.body_inertia[self.torso].tolist(),
            "torso_com_local_m": m.body_ipos[self.torso].tolist(),
            "action_delay_physics_substeps": self.action_delay,
        })
        return result

    def run(self, case, actor, steps):
        self.rng = np.random.default_rng(np.random.SeedSequence([self.perturbation["noise_seed"], case["seed"]]))
        result, trace = super().run(case, actor, steps)
        live = np.asarray(self.live_friction)
        mu = self.perturbation["friction"]
        if live.size:
            np.testing.assert_allclose(live, mu, atol=1e-12, rtol=0)
        source = np.asarray(self.applied_source_steps)
        absolute_ticks = np.arange(source.size).reshape(source.shape)
        expected_source = (absolute_ticks - self.action_delay) // self.decimation
        expected_source = np.maximum(expected_source, -1)
        np.testing.assert_array_equal(source, expected_source)
        real_age = absolute_ticks - source * self.decimation
        real_age[source < 0] = -1
        trace.update({
            "true_observation": np.asarray(self.true_observations),
            "sampled_observation": np.asarray(self.sampled_observations),
            "applied_target": np.asarray(self.applied_targets),
            "applied_target_source_step": source,
            "action_age_substeps": real_age,
            "pelvis_pitch_deg": np.asarray(self.pelvis_pitch),
        })
        dt = self.model.opt.timestep * self.decimation
        contact = trace["all_foot_force"] >= self.config["foot_contact_n"]
        slip = trace["contact_slip"][contact]
        command = case["command_m_s"]
        joint_v = trace["qvel"][:, 6:]
        pitch = trace["pelvis_pitch_deg"]
        result.update({
            "live_floor_friction_range": [float(live.min()), float(live.max())] if live.size else None,
            "live_floor_friction_pair_samples": int(len(live)),
            "contact_slip_rate_m_s": float(slip.mean()) if len(slip) else None,
            "contact_slip_peak_m_s": float(slip.max()) if len(slip) else None,
            "mean_pelvis_pitch_deg": float(pitch.mean()),
            "min_pelvis_pitch_deg": float(pitch.min()),
            "max_pelvis_pitch_deg": float(pitch.max()),
            "terminal_pelvis_pitch_deg": float(pitch[-1]),
            "terminal_pelvis_height_m": float(trace["qpos"][-1, 2]),
            "joint_velocity_hf_fraction": high_frequency_fraction(joint_v, dt),
            "joint_velocity_second_difference_rms_rad_s": delta_rms(joint_v, 2),
            "target_step_rms_rad": delta_rms(trace["target"], 1),
            "target_second_difference_rms_rad": delta_rms(trace["target"], 2),
            "mae_vx_alive_m_s": float(np.abs(trace["root_vx"] - command).mean()) if command is not None else None,
        })
        return result, trace


def delta_rms(values, order):
    return float(np.sqrt(np.square(np.diff(values, n=order, axis=0)).mean())) if len(values) > order else None


def high_frequency_fraction(values, dt):
    if len(values) * dt < 1.:
        return None
    centered = values - values.mean(axis=0)
    weighted = centered * np.hanning(len(centered))[:, None]
    power = np.abs(np.fft.rfft(weighted, axis=0)) ** 2
    freq = np.fft.rfftfreq(len(weighted), dt)
    non_dc = power[freq > 0.].sum()
    return float(power[freq > 6.].sum() / non_dc) if non_dc > 0. else 0.
