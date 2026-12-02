"""Audit full HOLD trials and their selected G1 tracking bouts on CPU."""

import argparse
import json
import os
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from r3_prepare_hold import get_foot_geoms, sha256


def intervals(mask, dt):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return (edges.reshape(-1, 2) * dt).tolist()


def audit(model, time, root, quaternion, joints, velocity, geom_ids, data):
    dt = float(np.median(np.diff(time)))
    q_norm = np.linalg.norm(quaternion, axis=1)
    assert dt > 0 and np.allclose(np.diff(time), dt, rtol=1e-5, atol=1e-9)
    assert np.isfinite(np.column_stack((root, quaternion, joints, velocity))).all()
    assert np.max(np.abs(q_norm - 1)) <= 1e-4 and joints.shape[1] == model.nu
    rotations = Rotation.from_quat(quaternion, scalar_first=True)
    poses = np.column_stack((root, rotations.as_quat(scalar_first=True), joints))
    centers = np.empty((len(poses), *geom_ids.shape, 3))
    for index, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        centers[index] = data.geom_xpos[geom_ids]
    min_q, max_q = model.jnt_range[1:].T
    middle = (max_q + min_q) / 2
    soft_half_range = (max_q - min_q) * .45
    z = centers[..., 2] - model.geom_size[geom_ids, 0]
    height = z.min(axis=-1)
    support = height <= .02
    exclusive = support[support.sum(axis=1) == 1, 0]
    feet = {}
    for side, foot in zip(("left", "right"), range(2), strict=True):
        # Follow the lowest sphere shared across adjacent low frames to avoid a heel-to-toe index jump.
        pair_height = np.maximum(z[:-1, foot], z[1:, foot])
        step = np.arange(len(pair_height))
        sphere = pair_height.argmin(axis=1)
        valid = pair_height[step, sphere] <= .02
        delta = np.diff(centers[:, foot, :, :2], axis=0)
        distance = np.linalg.norm(delta[step[valid], sphere[valid]], axis=-1)
        feet[side] = {
            "support_fraction": float(support[:, foot].mean()),
            "support_intervals_s": intervals(support[:, foot], dt),
            "slip_intervals_observed": int(valid.sum()),
            "slip_distance_m": float(distance.sum()),
            "slip_speed_m_s": float(distance.mean() / dt) if len(distance) else None,
            "slip_speed_p95_m_s": float(np.quantile(distance, .95) / dt) if len(distance) else None,
        }
    finite_velocity = np.gradient(root, dt, axis=0)
    d_rot = (rotations[1:] * rotations[:-1].inv()).magnitude()
    return {
        "frames": len(time), "seconds": float(time[-1] - time[0]), "fps": 1 / dt,
        "joint_hard_violation_fraction": float(((joints < min_q - 1e-4) | (joints > max_q + 1e-4)).mean()),
        "joint_soft_violation_fraction": float((np.abs(joints - middle) > soft_half_range).mean()),
        "maximum_quaternion_norm_error": float(np.max(np.abs(q_norm - 1))),
        "maximum_root_position_step_m": float(np.linalg.norm(np.diff(root, axis=0), axis=1).max()),
        "maximum_root_rotation_step_rad": float(d_rot.max()),
        "maximum_root_velocity_jump_m_s": float(np.linalg.norm(np.diff(finite_velocity, axis=0), axis=1).max()),
        "root_velocity_source_median_error_m_s": float(np.median(np.linalg.norm(finite_velocity - velocity, axis=1))),
        "minimum_sole_m": float(height.min()),
        "double_air_geometry_fraction": float((~support.any(axis=1)).mean()),
        "alternating_support_events": int(np.count_nonzero(exclusive[1:] != exclusive[:-1])),
        "feet": feet,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Set CUDA_VISIBLE_DEVICES=""')
    repo = Path(__file__).resolve().parents[1]
    r5 = repo.parent / "r5"
    output = args.output.resolve()
    if not output.is_relative_to(r5.resolve()) or output.exists():
        parser.error("Use a fresh JSON path under ../r5")
    selection = json.loads((repo / "configs/r5/hold_tracking.json").read_text())
    xml = repo.parent / "r2/upstream/MimicKit/data/assets/g1/g1.xml"
    hold = repo.parent / "r3/assets/hold"
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert (model.nq, model.nv, model.nu, model.nbody - 2) == (36, 35, 29, 30)
    assert model.body("head_link").jntnum.item() == 0
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))
    assert np.allclose(np.linalg.norm(model.jnt_axis[1:], axis=1), 1)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    ids = np.asarray([get_foot_geoms(model, side) for side in ("left", "right")])
    data = mujoco.MjData(model)
    clips = []
    for clip in selection["clips"]:
        source = hold / clip["path"]
        if sha256(source.read_bytes()) != clip["sha256"]:
            raise ValueError(f"Unexpected HOLD hash for {source}")
        with h5py.File(source) as f:
            traj = f["robot_data/trajectory_data"]
            labels = traj["joints/labels"].asstr()[:].tolist()
            assert len(labels) == 29 and set(labels) == set(names)
            assert f["robot_data/meta_data/quat_order"].asstr()[:].tolist() == list("wxyz")
            values = (traj["time"][:], traj["bodies/pos_w"][:, 0], traj["bodies/quat_w"][:, 0],
                      traj["joints/pos"][:, [labels.index(name) for name in names]], traj["bodies/lin_vel_w"][:, 0])
        results = {tag: audit(model, *(x[indices] for x in values), ids, data)
                   for tag, indices in (("full_trial", slice(None)), ("tracking_bout", slice(*clip["frames"])))}
        clips.append({**clip, **results})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**selection, "clips": clips, "mjcf_sha256": sha256(xml.read_bytes()),
                                  "joint_names": names, "contact_height_m": .02, "soft_range_fraction": .9},
                                 indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
