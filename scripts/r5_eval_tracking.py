"""Record time-aligned DeepMimic rollout errors without changing the task or checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch

SIDES = ("left", "right")
CONTACT_N = 5.0
FLIGHT_CLEARANCE_M = 0.01
ERRORS = (
    "root_position_m", "root_rotation_rad", "root_linear_velocity_m_s", "root_angular_velocity_rad_s",
    "joint_position_mae_rad", "joint_velocity_mae_rad_s", "key_body_world_position_m",
    "key_body_relative_position_m", "key_body_rotation_rad",
)


def finite(value, step):
    if not torch.isfinite(value).all().item():
        raise RuntimeError(f"Non-finite state, action, contact or reward at step {step}")


def gpu_snapshot():
    fields = "timestamp,memory.total,memory.used,memory.free,utilization.gpu"
    values = subprocess.check_output(
        ["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(", ")
    return dict(zip(("timestamp", "total_mib", "used_mib", "free_mib", "utilization_pct"),
                    [values[0], *map(int, values[1:])], strict=True))


def summarize(trace, case, dt, terminal):
    flight = trace["flight"]
    ground = trace["foot_force_n"] >= CONTACT_N
    exclusive = ground[ground.sum(axis=1) == 1, 0]
    ref_flight = (trace["reference_sole_z_m"] > FLIGHT_CLEARANCE_M).all(axis=1)
    flight_start = flight & ~np.r_[False, flight[:-1]]
    return {
        **case,
        "steps": len(flight),
        "duration_s": len(flight) * dt,
        "terminal": terminal,
        "completed": terminal == "SUCC" or (terminal == "TIME" and case["loop_mode"] == "WRAP"),
        "physical_fall": bool(trace["fallen"].any()),
        "terminal_forbidden_contact": bool(trace["forbidden_contact"][-1]),
        "flight_frames": int(flight.sum()),
        "flight_bouts": int(flight_start.sum()),
        "flight_bouts_after_0_25_s": int(flight_start[int(0.25 / dt):].sum()),
        "reference_kinematic_flight_frames": int(ref_flight.sum()),
        "reference_kinematic_flight_bouts": int((ref_flight & ~np.r_[False, ref_flight[:-1]]).sum()),
        "foot_support_switches": int(np.count_nonzero(exclusive[1:] != exclusive[:-1])),
        "foot_contact_fraction": dict(zip(SIDES, ground.mean(axis=0).tolist(), strict=True)),
        "errors": {
            name: {"mean": float(values.mean()), "p95": float(np.quantile(values, .95))}
            for name, values in zip(ERRORS, trace["errors"].T, strict=True)
        },
    }


@torch.no_grad()
def evaluate(env, agent, model, cases, max_steps, gpu_samples):
    from anim.motion import LoopMode
    from envs.base_env import DoneFlags
    from util import torch_util, util

    engine, robot = env._engine, env._get_char_id()
    kin = env._kin_char_model
    names = engine.get_obj_body_names(robot)
    assert kin.get_body_names() == list(names)
    assert kin.get_num_joints() - 1 == 30 and kin.get_dof_size() == 29
    assert kin.get_joint_dof_dim(kin.get_body_id("head_link")) == 0
    assert model.nq == 36 and model.nv == 35
    joint_names = [kin.get_joint_name(i) for i in range(kin.get_num_joints()) if kin.get_joint_dof_dim(i)]
    assert joint_names == [model.joint(i).name for i in range(1, model.njnt)]
    assert env.get_action_space().shape == (29,)
    foot_ids = [names.index(f"{side}_ankle_roll_link") for side in SIDES]
    key = env._key_body_ids
    geoms = [np.flatnonzero(
        (model.geom_bodyid == model.body(names[i]).id) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        & (model.geom_contype != 0)
    ) for i in foot_ids]
    assert len(geoms[0]) == len(geoms[1]) > 0
    centers = torch.tensor(model.geom_pos[geoms], device=env._device, dtype=torch.float32)
    radii = torch.tensor(model.geom_size[geoms, 0], device=env._device, dtype=torch.float32)
    forbidden = [i for i in range(len(names)) if i not in env._contact_body_ids.tolist()]
    dt = engine.get_timestep()

    sampler = env._sample_motion_times
    motion_ids, times = [], []
    for case in cases:
        if "phase_s" in case:
            motion_id = torch.tensor([case["motion_id"]], device=env._device, dtype=torch.long)
            if not 0 <= motion_id.item() < env._motion_lib.get_num_motions():
                raise ValueError(f"Invalid motion ID in {case}")
            phase = torch.tensor([case["phase_s"]], device=env._device, dtype=torch.float)
        else:
            util.set_rand_seed(case["seed"])
            motion_id, phase = sampler(1)
        length = env._motion_lib.get_motion_length(motion_id).item()
        if not 0 <= phase.item() < length:
            raise ValueError(f"Phase is outside [0, {length}) in {case}")
        case.update(motion_id=motion_id.item(), phase_s=phase.item(), motion_length_s=length,
                    loop_mode=LoopMode(env._motion_lib.get_motion_loop_mode(motion_id).item()).name,
                    motion=Path(env._motion_lib.get_motion_file(motion_id.item())).name)
        motion_ids.append(motion_id)
        times.append(phase)
    try:
        env._sample_motion_times = lambda n: (torch.cat(motion_ids), torch.cat(times))
        obs, info = env.reset()
    finally:
        env._sample_motion_times = sampler
    for case, start in zip(cases, obs.cpu().numpy(), strict=True):
        case["initial_observation_sha256"] = hashlib.sha256(start.tobytes()).hexdigest()
    finite(obs, 0)

    rows = []
    terminal = np.zeros(len(cases), dtype=np.int32)
    length = np.full(len(cases), max_steps)
    for step in range(1, max_steps + 1):
        action, _ = agent._decide_action(obs, info)
        finite(action, step)
        obs, reward, done, info = env.step(action)
        finite(obs, step)
        root = engine.get_root_pos(robot)
        root_rot = engine.get_root_rot(robot)
        root_vel = engine.get_root_vel(robot)
        joints = engine.get_dof_pos(robot)
        dof_vel = engine.get_dof_vel(robot)
        body = engine.get_body_pos(robot)
        body_rot = engine.get_body_rot(robot)
        force_vec = engine.get_ground_contact_forces(robot)
        foot_forces = force_vec[:, foot_ids].norm(dim=-1)
        foot_offset_z = torch_util.quat_rotate(body_rot[:, foot_ids, None], centers[None])[..., 2]
        sole_z = body[:, foot_ids, 2] + (foot_offset_z - radii).amin(dim=-1)
        ref_offset_z = torch_util.quat_rotate(env._ref_body_rot[:, foot_ids, None], centers[None])[..., 2]
        ref_sole_z = env._ref_body_pos[:, foot_ids, 2] + (ref_offset_z - radii).amin(dim=-1)
        flight = (foot_forces < CONTACT_N).all(dim=-1) & (sole_z > FLIGHT_CLEARANCE_M).all(dim=-1)
        hit = (force_vec[:, forbidden].abs() > 0.1).any(dim=(1, 2))
        pelvis_up = 1 - 2 * root_rot[:, :2].square().sum(dim=-1)
        fell = (root[:, 2] < 0.55) | (pelvis_up < 0.5)
        delta_root = root - env._ref_root_pos
        delta_key = body[:, key] - env._ref_body_pos[:, key]
        ref_joints = kin.rot_to_dof(env._ref_joint_rot)
        joint_error = (joints - ref_joints).abs()
        key_position_error = delta_key.norm(dim=-1)
        key_rotation_error = torch_util.quat_diff_angle(body_rot[:, key], env._ref_body_rot[:, key])
        errors = torch.stack((
            delta_root.norm(dim=-1),
            torch_util.quat_diff_angle(root_rot, env._ref_root_rot),
            (root_vel - env._ref_root_vel).norm(dim=-1),
            (engine.get_root_ang_vel(robot) - env._ref_root_ang_vel).norm(dim=-1),
            joint_error.mean(dim=-1),
            (dof_vel - env._ref_dof_vel).abs().mean(dim=-1),
            key_position_error.mean(dim=-1),
            (delta_key - delta_root[:, None]).norm(dim=-1).mean(dim=-1),
            key_rotation_error.mean(dim=-1),
        ), dim=-1)
        pose = torch.cat((root, root_rot, joints), dim=-1)
        ref_pose = torch.cat((env._ref_root_pos, env._ref_root_rot, ref_joints), dim=-1)
        row = torch.column_stack((pose, ref_pose, errors, foot_forces, sole_z, flight, fell, hit, reward,
                                  ref_sole_z, joint_error, key_position_error, key_rotation_error))
        assert row.shape[-1] == 120 + 2 * key.numel()
        finite(row, step)
        if ((root.abs() > 100).any() | (root_vel.abs() > 100).any() | (dof_vel.abs() > 1000).any()).item():
            raise RuntimeError(f"Physical divergence at step {step}")
        rows.append(row.cpu().numpy())
        done_cpu = done.cpu().numpy()
        finished = (terminal == 0) & (done_cpu != 0)
        terminal[finished] = done_cpu[finished]
        length[finished] = step
        if not np.any(terminal == 0):
            break
        if np.any(terminal != 0):
            # Keep already-completed replicas out of cascaded falls while active lanes finish.
            env.reset(torch.from_numpy(np.flatnonzero(terminal != 0)).to(env._device))
        if step % 30 == 0 and gpu_samples is not None:
            sample = gpu_snapshot()
            gpu_samples.append(sample)
            if sample["free_mib"] < 900:
                raise RuntimeError(f"Stopped this probe at step {step} with {sample['free_mib']} MiB free")

    trace = np.stack(rows, axis=1)
    episodes, arrays = [], {}
    for index, case in enumerate(cases):
        values = trace[index, :length[index]]
        record = {
            "pose": values[:, :36], "ref_pose": values[:, 36:72], "errors": values[:, 72:81],
            "foot_force_n": values[:, 81:83], "sole_z_m": values[:, 83:85],
            "flight": values[:, 85].astype(bool), "fallen": values[:, 86].astype(bool),
            "forbidden_contact": values[:, 87].astype(bool), "reward": values[:, 88],
            "reference_sole_z_m": values[:, 89:91], "joint_error_rad": values[:, 91:120],
            "key_body_position_error_m": values[:, 120:120 + key.numel()],
            "key_body_rotation_error_rad": values[:, 120 + key.numel():],
        }
        reason = DoneFlags(terminal[index]).name if terminal[index] else "PROBE_LIMIT"
        episode = summarize(record, {**case, "id": str(index)}, dt, reason)
        episodes.append(episode)
        arrays.update({f"{index}_{key}": val for key, val in record.items()})
    return dt, joint_names, [names[i] for i in key.tolist()], episodes, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--env-config", type=Path, default=Path("data/envs/deepmimic_g1_env.yaml"))
    parser.add_argument("--agent-config", type=Path, default=Path("data/agents/deepmimic_g1_ppo_agent.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", nargs="+", type=int)
    group.add_argument("--case-file", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != args.sha256:
        parser.error(f"Checkpoint SHA-256 mismatch: {digest}")
    cases = ([{"seed": seed, "split": "mirror_reference", "skill": "walk"} for seed in args.seeds]
             if args.seeds else json.loads(args.case_file.read_text()))
    if not cases or not 0 < args.seconds <= 10:
        parser.error("provide cases and a finite rollout duration in (0,10] seconds")
    prefix = args.output.resolve()
    r5 = (Path(__file__).resolve().parents[1].parent / "r5").resolve()
    if not prefix.is_relative_to(r5) or prefix.suffix:
        parser.error("provide an extensionless output prefix under ../r5")
    if any(prefix.with_suffix(ext).exists() for ext in (".gpu.json", ".json", ".npz")):
        parser.error(f"Output already exists: {prefix}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve(strict=True)
    env_file = args.env_config.resolve() if args.env_config.is_file() else upstream / args.env_config
    agent_file = args.agent_config.resolve() if args.agent_config.is_file() else upstream / args.agent_config

    gpu_samples = [gpu_snapshot()]
    free = gpu_samples[0]["free_mib"]
    snapshot = prefix.with_suffix(".gpu.json")
    snapshot.write_text(json.dumps(gpu_samples, indent=2) + "\n")
    if free < 1800 or (free < 5500 and len(cases) > 4):
        parser.error(f"GPU probe refused with {free} MiB free and {len(cases)} environments")
    os.chdir(upstream)
    sys.path.insert(0, str(upstream / "mimickit"))
    from envs.env_builder import build_env, load_config
    from learning.agent_builder import build_agent
    from learning.base_agent import AgentMode
    from util import mp_util, util

    try:
        device = "cuda:0"
        mp_util.init(0, 1, device, None)
        util.set_rand_seed(42)
        cfg = load_config(env_file)
        env = build_env(env_file, "data/engines/newton_engine.yaml", len(cases), device, visualize=False)
        agent = build_agent(agent_file, env, device)
        agent.load(str(checkpoint))
        agent.eval()
        agent.set_mode(AgentMode.TEST)
        model = mujoco.MjModel.from_xml_path(cfg["char_file"])
        steps = max(1, round(args.seconds / env._engine.get_timestep()))
        dt, joints, keys, episodes, arrays = evaluate(env, agent, model, cases, steps, gpu_samples)
        result = {
            "dt": dt, "checkpoint_sha256": digest, "env_config": env_file.name,
            "future_target_steps": cfg["tar_obs_steps"] if cfg["enable_tar_obs"] else [],
            "global_root_tracking": cfg["enable_tar_obs"] and cfg["global_obs"],
            "joint_names": joints, "key_body_names": keys, "step_error_columns": ERRORS,
            "contact_n": CONTACT_N, "flight_clearance_m": FLIGHT_CLEARANCE_M,
            "episodes": episodes,
        }
        np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
        prefix.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    finally:
        gpu_samples.append(gpu_snapshot())
        snapshot.write_text(json.dumps(gpu_samples, indent=2) + "\n")


if __name__ == "__main__":
    main()
