"""Reconstruct historical G1 reference resets and paired Newton metrics on CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch


R2_SHA = "81e0d7de6f62fd38eba67cf94357a2744bf42b2197e04ef8adce756dae973bc1"
R3_SHA = "7e5e4deedf99116b752604c27522dbfde4c7cdee26bfb052ab347b4520a03314"
KEY_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link", "head_link",
             "left_wrist_yaw_link", "right_wrist_yaw_link")
MASK32 = (1 << 32) - 1


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scalar_cuda_rand(seed, offset):
    """Evaluate the float32 scalar ATen CUDA Philox draw using CPU integer arithmetic."""
    assert 0 <= seed < 1 << 64 and 0 <= offset < 1 << 64 and offset % 4 == 0
    counter = offset // 4
    c0, c1, c2, c3 = counter & MASK32, counter >> 32, 0, 0
    k0, k1 = seed & MASK32, seed >> 32
    for _ in range(10):
        first, second = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = (second >> 32) ^ c1 ^ k0, second & MASK32, (first >> 32) ^ c3 ^ k1, first & MASK32
        k0, k1 = (k0 + 0x9E3779B9) & MASK32, (k1 + 0xBB67AE85) & MASK32
    value = np.float32(c0) * np.float32(2 ** -32) + np.float32(2 ** -33)
    return np.float32(0) if value == 1 else value


def reconstruct(library, kin, motion_id, phase):
    from envs.char_env import compute_char_obs

    ids = torch.tensor([motion_id], dtype=torch.long)
    time = torch.tensor([phase], dtype=torch.float32) * library.get_motion_length(ids)
    root, rotation, linear, angular, joint_rotation, velocity = library.calc_motion_frame(ids, time)
    position = kin.rot_to_dof(joint_rotation)
    reset_rotation = kin.dof_to_rot(position)
    links, _ = kin.forward_kinematics(root, rotation, reset_rotation)
    key_positions = links[:, [kin.get_body_id(name) for name in KEY_LINKS]]
    observation = compute_char_obs(root, rotation, linear, angular, reset_rotation, velocity,
                                   key_positions, global_obs=True, root_height_obs=True)
    tensors = (root, rotation, linear, angular, position, velocity, observation)
    assert [t.shape[-1] for t in tensors] == [3, 4, 3, 3, 29, 29, 237]
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in tensors)
    names = ("root_pos", "root_quat_xyzw", "root_vel_world", "root_ang_vel_world", "joint_pos", "joint_vel")
    return time.item(), dict(zip(names, (t[0].tolist() for t in tensors[:-1]), strict=True)), observation


def archived_episode(evaluation_path, digest):
    evaluation = json.loads(evaluation_path.read_text())
    assert evaluation["checkpoint_sha256"] == digest
    return evaluation, evaluation["episodes"]


def r2_cases(repo, library, kin):
    run = repo.parent / "r2/runs/amp_walk_seed42_env128_to4m"
    baselines = {
        "fixed": (run / "eval_0000001023.json", range(43000, 43005)),
        "held_out": (run / "eval_heldout_100.json", range(43100, 43130)),
    }
    drift_path = repo / "reports/r3_walk_jog/r2_frozen_drift.json"
    _, drift_rows = archived_episode(drift_path, R2_SHA)
    drift_by_seed = {row["seed"]: row for row in drift_rows}
    mirror_path = repo / "reports/r5_motion_tracking/summary.json"
    mirrors = json.loads(mirror_path.read_text())["evaluation"]["mirror_walk_retry"]["episodes"]
    mirror_phases = {case["seed"]: case["phase_s"] for case in mirrors}
    cases, comparison = [], []
    for split, (report, seeds) in baselines.items():
        _, rows = archived_episode(report, R2_SHA)
        selected = [row for row in rows if row["seed"] in seeds]
        assert [row["seed"] for row in selected] == list(seeds)
        for row in selected:
            seed = row["seed"]
            # One scalar draw selects the motion and advances ATen's CUDA generator by 4.
            phase = float(scalar_cuda_rand(seed, offset=4))
            time, init, obs = reconstruct(library, kin, 0, phase)
            check = {}
            if seed in mirror_phases:
                check["independent_r5_same_rng_phase_s"] = mirror_phases[seed]
                assert time == mirror_phases[seed]
            if seed in drift_by_seed:
                prior = drift_by_seed[seed]
                assert prior["initial_observation_sha256"] == row["initial_observation_sha256"]
                qx, qy, qz, qw = init["root_quat_xyzw"]
                yaw = np.degrees(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2)))
                dyaw = abs(yaw - prior["drift"]["initial_yaw_deg"])
                assert dyaw < 1e-4, f"R2 reset yaw mismatch at seed {seed}: {dyaw} degrees"
                check["archived_initial_yaw_abs_error_deg"] = float(dyaw)
            case_id = f"r2_{seed}"
            cases.append(case_record(case_id, "r2", split, seed, "walk", None, 0, phase, time, init, obs, row, check))
            comparison.append({
                "id": case_id, "policy": "r2", "split": split, "seed": seed,
                "command_m_s": None, "source": str(report.relative_to(repo.parent)),
                "steps": row["steps"], "duration_s": row["duration_s"], "terminal": row["terminal"],
                "forward_m": row["forward_m"], "lateral_m": row["lateral_m"],
                "mean_forward_m_s": row["forward_m_per_s"], "mae_vx_full_m_s": None,
                "foot_support_switches": row["foot_support_switches"], "foot_slip_m": None,
                "fall_reasons": [] if row["terminal"] == "TIME" else ["upstream_nonallowed_contact"],
            })
    return cases, comparison


def case_record(case_id, policy, split, seed, skill, command, motion_id, phase, time, init, obs, row, check):
    expected = row["initial_observation_sha256"]
    actual = hashlib.sha256(obs[0].contiguous().numpy().tobytes()).hexdigest()
    return {
        "id": case_id, "policy": policy, "split": split, "seed": seed, "initial_skill": skill,
        "command_m_s": command, "motion_id": motion_id, "phase": phase, "phase_s": time, "init": init,
        "phase_source": "cpu_philox_eager_cuda_offset4" if policy == "r2" else "archived_explicit_phase",
        "reset_check": {**check, "historical_physical_obs_sha256": expected,
                        "cpu_reconstructed_physical_obs_sha256": actual, "byte_exact_cpu_obs": actual == expected},
    }


def stance_slip(feet_xy, support, dt):
    """Use each ankle-roll origin during adjacent samples supported by the same foot."""
    stance_pairs = support[:-1] & support[1:]
    increments = np.linalg.norm(np.diff(feet_xy, axis=0), axis=-1)
    distance = np.where(stance_pairs, increments, 0).sum(axis=0)
    samples = stance_pairs.sum(axis=0)
    return {
        side: {"distance_m": float(distance[i]), "stance_pairs": int(samples[i]),
               "mean_speed_m_s": float(distance[i] / (dt * samples[i])) if samples[i] else None}
        for i, side in enumerate(("left", "right"))
    }


def r3_cases(repo, library, kin, xml):
    run = repo.parent / "r3/runs/r3_2_speed_seed42_pelvis_4m"
    report = run / "eval_fixed_0000001023.json"
    evaluation, rows = archived_episode(report, R3_SHA)
    selected = [row for row in rows if row["schedule"] in {"walk", "jog"}]
    assert len(selected) == 24
    cases, comparison = [], []
    columns = evaluation["columns"]
    force_cols = [columns.index(f"{side}_sole_force_n") for side in ("left", "right")]
    height_cols = [columns.index(f"{side}_sole_z_m") for side in ("left", "right")]
    threshold = evaluation["gait"]["contact_force_n"]
    clearance = evaluation["protocol"]["evaluation"]["sole_clearance_m"]
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    ankles = [model.body(name).id for name in KEY_LINKS[:2]]
    position_cols = [columns.index(name) for name in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    position_cols += [columns.index(model.joint(i).name) for i in range(1, model.njnt)]
    assert len(position_cols) == model.nq == 36
    with np.load(report.with_suffix(".npz"), allow_pickle=False) as traces:
        for row in selected:
            seed, motion_id, phase = (row[key] for key in ("seed", "motion_id", "phase"))
            assert phase == float(np.random.default_rng(seed).uniform())
            time, init, obs = reconstruct(library, kin, motion_id, phase)
            trace = traces[row["id"]]
            assert trace.shape == (row["steps"], len(columns))
            terminal_xy = trace[-1, :2]
            displacement = [row["world_forward_m"], row["world_lateral_m"]]
            root_xy_error = float(np.max(np.abs(terminal_xy - displacement - init["root_pos"][:2])))
            assert root_xy_error < 3e-6, (row["id"], root_xy_error)
            command = row["initial_command_m_s"]
            assert command == row["final_command_m_s"]
            cases.append(case_record(row["id"], "r3", "fixed", seed, row["initial_skill"], command,
                                     motion_id, phase, time, init, obs, row,
                                     {"archived_origin_xy_abs_error_m": root_xy_error}))
            support = trace[:, force_cols] >= threshold
            single = support[support.sum(axis=1) == 1, 0]
            flight = ~support.any(axis=1) & (trace[:, height_cols] > clearance).all(axis=1)
            feet_xy = np.empty((len(trace), 2, 2))
            for i, qpos in enumerate(trace[:, position_cols]):
                data.qpos[:] = qpos
                mujoco.mj_kinematics(model, data)
                feet_xy[i] = data.xpos[ankles, :2]
            slip = stance_slip(feet_xy, support, evaluation["dt"])
            comparison.append({
                "id": row["id"], "policy": "r3", "split": "fixed", "seed": seed,
                "initial_skill": row["initial_skill"], "command_m_s": command,
                "source": str(report.relative_to(repo.parent)),
                "steps": row["steps"], "duration_s": row["duration_s"], "terminal": row["terminal"],
                "forward_m": row["world_forward_m"], "lateral_m": row["world_lateral_m"],
                "mean_forward_m_s": float(trace[:, columns.index("vx_world")].mean()),
                "mae_vx_full_m_s": row["mae_vx_full_m_s"], "mae_vx_alive_m_s": row["mae_vx_alive_m_s"],
                "foot_support_switches": int(np.count_nonzero(single[1:] != single[:-1])),
                "flight_bouts": int(np.count_nonzero(flight & ~np.r_[False, flight[:-1]])),
                "foot_slip_m": sum(side["distance_m"] for side in slip.values()),
                "foot_slip_by_side": slip, "fall_reasons": row["fall_reasons"],
            })
    return cases, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_initialized():
        parser.error('Run with CUDA_VISIBLE_DEVICES=""')
    repo = Path(__file__).resolve().parents[1]
    r6 = (repo.parent / "r6").resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(r6):
        parser.error("Write outputs under ../r6")
    upstream = repo.parent / "r2/upstream/MimicKit"
    sys.path.insert(0, str(upstream / "mimickit"))
    from anim.mjcf_char_model import MJCFCharModel
    from anim.motion_lib import MotionLib

    frozen = repo / "artifacts"
    ordinary = frozen / "r3_speed_amp/frozen_seed42_4194304/ordinary"
    walk = upstream / "data/motions/g1/g1_walk.pkl"
    xml = upstream / "data/assets/g1/g1.xml"
    r2_checkpoint = frozen / "r2_g1_single_skill/frozen_walk_seed42_4194304/model_0000001023.pt"
    r3_checkpoint = ordinary / "model_0000001023.pt"
    assert sha256(r2_checkpoint) == R2_SHA and sha256(r3_checkpoint) == R3_SHA
    assert sha256(walk) == "0030f5ba1db9497e7c9b511c674aefb820b946416e52ba26faf4813b0e998286"
    assert sha256(xml) == "adab92061ba6d5a7f6739bc1a86090ed6139955d63ecca3e5cba95c7988ef8e0"
    kin = MJCFCharModel("cpu")
    kin.load(str(xml))
    assert (kin.get_num_joints() - 1, kin.get_dof_size()) == (30, 29)
    assert kin.get_joint_dof_dim(kin.get_body_id("head_link")) == 0
    walk_library = MotionLib(str(walk), kin, "cpu")
    r2, prior_r2 = r2_cases(repo, walk_library, kin)
    audit = json.loads((ordinary / "audit.json").read_text())
    dataset = repo.parent / "r3/assets/walk_jog"
    mixed_library = MotionLib(str(dataset / "motions.yaml"), kin, "cpu")
    assert mixed_library.get_num_motions() == len(audit["clips"]) == 4
    for i, clip in enumerate(audit["clips"]):
        motion = Path(mixed_library.get_motion_file(i)).resolve(strict=True)
        assert motion == dataset / clip["motion_file"] and sha256(motion) == clip["motion_sha256"]
    r3, prior_r3 = r3_cases(repo, mixed_library, kin, xml)
    assert not torch.cuda.is_initialized()
    output.mkdir(parents=True, exist_ok=True)
    for filename, content in (("cases.json", r2 + r3), ("newton_comparison.json", prior_r2 + prior_r3)):
        with (output / filename).open("x", encoding="utf-8") as stream:
            json.dump(content, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Prepared {len(r2)} R2 and {len(r3)} R3 cases under {output}.")


if __name__ == "__main__":
    main()
