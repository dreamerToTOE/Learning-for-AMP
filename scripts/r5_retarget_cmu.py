"""Retarget CMU subject 35 ASF/AMC locomotion to the project's G1 MJCF on CPU."""

import argparse
import json
import os
from pathlib import Path
import pickle
import re

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from r3_prepare_hold import get_foot_geoms, sha256, sole_heights
from r5_audit_hold import audit


# Right-handed CMU (+Z forward, +X left, +Y up) to G1 (+X, +Y, +Z).
CMU_TO_G1 = Rotation.from_matrix(np.eye(3)[[2, 0, 1]])
FPS = 120


def read_asf(path):
    text = path.read_text()
    assert re.search(r"order\s+TX TY TZ RX RY RZ", text) and re.search(r"angle\s+deg", text)
    assert re.search(r":root.*?axis XYZ", text, re.S)
    length_unit = 0.0254 / float(re.search(r"^\s*length\s+(\S+)", text, re.M)[1])
    hierarchy = text.split(":hierarchy", 1)[1].split("begin", 1)[1].split("end", 1)[0]
    parents = [(word[0], word[1:]) for line in hierarchy.splitlines() if (word := line.split())]
    bones = {}
    for block in re.findall(r"\bbegin\b(.*?)\bend\b", text.split(":bonedata", 1)[1].split(":hierarchy", 1)[0], re.S):
        fields = {words[0]: words[1:] for line in block.splitlines() if (words := line.split())}
        name = fields["name"][0]
        axis = fields["axis"]
        assert axis[-1] == "XYZ"
        bones[name] = {
            "axis": Rotation.from_euler("xyz", list(map(float, axis[:3])), degrees=True),
            "vector": np.array(fields["direction"], dtype=float),
            "length_m": float(fields["length"][0]) * length_unit,
            "dof": "".join(ang[1] for ang in fields.get("dof", [])),
        }
    return bones, parents, length_unit


def read_amc(path, bones, parents, length_unit):
    frames = []
    for raw in path.read_text().splitlines():
        row = raw.strip()
        if row.isdigit():
            assert int(row) == len(frames) + 1
            frames.append({})
        elif row and row[0] not in "#:":
            name, *values = row.split()
            frames[-1][name] = list(map(float, values))
    assert len(frames) >= 3
    root = np.array([f["root"] for f in frames])
    assert root.shape[1] == 6
    direction = CMU_TO_G1.apply((root[-1, :3] - root[0, :3]) * length_unit)
    assert np.linalg.norm(direction[:2]) > 1.0, "Expected the straight subject 35 locomotion trial"
    align = Rotation.from_euler("z", -np.arctan2(direction[1], direction[0])) * CMU_TO_G1
    # Local rest axes use the fixed basis. Apply the trial heading only to world outputs.
    root_rot = Rotation.from_euler("xyz", root[:, 3:], degrees=True)
    rotations = {"root": root_rot}
    pending = [(p, c) for p, children in parents for c in children]
    while pending:
        ready = [(p, c) for p, c in pending if p in rotations]
        assert ready, "Disconnected ASF hierarchy"
        for parent, child in ready:
            bone = bones[child]
            if bone["dof"]:
                angles = np.array([f[child] for f in frames])
                assert angles.shape == (len(frames), len(bone["dof"]))
                local = Rotation.from_euler(bone["dof"], angles, degrees=True)
                rotations[child] = rotations[parent] * bone["axis"] * local * bone["axis"].inv()
            else:
                rotations[child] = rotations[parent]
            pending.remove((parent, child))
    body_vectors = {name: align.apply(rot.apply(bones[name]["vector"]))
                    for name, rot in rotations.items() if name != "root"}
    return align.apply(root[:, :3] * length_unit), align * root_rot * CMU_TO_G1.inv(), body_vectors


def fit_g1(model, root, root_rot, vectors, bones):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    # Bone direction fitting preserves G1 link lengths and follows the G1 local hinge axes.
    pairs, source, target_length, weights = [], [], [], []
    bones_by_side = (
        ("hip_yaw", "knee", "femur", 1.8),
        ("knee", "ankle_roll", "tibia", 1.8),
        ("shoulder_yaw", "elbow", "humerus", 0.7),
        ("elbow", "wrist_yaw", "radius", 0.7),
    )
    for side in ("left", "right"):
        for start, stop, bone, weight in bones_by_side:
            a, b = (model.body(f"{side}_{link}_link").id for link in (start, stop))
            pairs.append((a, b))
            source.append(vectors[side[0] + bone])
            target_length.append(float(np.linalg.norm(data.xpos[b] - data.xpos[a])))
            weights.append(weight)
    torso = model.body("torso_link").id
    head = model.body("head_link").id
    pairs.append((torso, head))
    source.append(vectors["thorax"])
    target_length.append(float(np.linalg.norm(data.xpos[head] - data.xpos[torso])))
    weights.append(0.8)
    weights = np.asarray(weights)
    goals = np.stack(source, axis=1)
    goals = goals / np.linalg.norm(goals, axis=-1, keepdims=True) * np.asarray(target_length)[None, :, None]
    # Four leg segments make the scale independent of the source actor's stature.
    leg_scale = sum(target_length[i] for i in (0, 1, 4, 5)) / sum(
        bones[side + bone]["length_m"] for side in "lr" for bone in ("femur", "tibia")
    )
    root = (root - root[0]) * leg_scale
    rest = model.qpos0[7:].copy()
    for side in ("left", "right"):
        rest[model.joint(f"{side}_knee_joint").qposadr.item() - 7] = .15
    lo, hi = model.jnt_range[1:].T
    foot_ids = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    foot_goals = np.stack((vectors["lfoot"], vectors["rfoot"]), axis=1)
    foot_goals /= np.linalg.norm(foot_goals, axis=-1, keepdims=True)
    joint_count = model.nu
    pos_jacobians = {i: np.zeros((3, model.nv)) for i in sorted({b for pair in pairs for b in pair})}
    rot_jac = np.zeros((3, model.nv))
    cached_q = None
    q = rest.copy()
    solution = []
    costs = []

    def update(qpos):
        nonlocal cached_q
        if cached_q is None or not np.array_equal(cached_q, qpos):
            data.qpos[7:] = qpos
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            cached_q = qpos.copy()

    def residual(qpos):
        update(qpos)
        error = [weight * (data.xpos[b] - data.xpos[a] - goal)
                 for (a, b), goal, weight in zip(pairs, goals[index], weights, strict=True)]
        error += [.12 * (data.xmat[foot].reshape(3, 3)[:, 0] - direction)
                  for foot, direction in zip(foot_ids, foot_goals[index], strict=True)]
        return np.concatenate((*error, .014 * (qpos - rest), .024 * (qpos - previous)))

    def jacobian(qpos):
        update(qpos)
        for body, jac in pos_jacobians.items():
            mujoco.mj_jacBody(model, data, jac, None, body)
        rows = [w * (pos_jacobians[b] - pos_jacobians[a])[:, 6:] for (a, b), w in zip(pairs, weights, strict=True)]
        for foot in foot_ids:
            mujoco.mj_jacBody(model, data, None, rot_jac, foot)
            forward = data.xmat[foot].reshape(3, 3)[:, 0]
            rows.append(.12 * np.cross(rot_jac[:, 6:].T, forward).T)
        return np.vstack((*rows, .014 * np.eye(joint_count), .024 * np.eye(joint_count)))

    quats = root_rot.as_quat(scalar_first=True)
    for index in range(len(root)):
        data.qpos[:7] = np.r_[root[index], quats[index]]
        cached_q = None
        previous = q
        fitted = least_squares(residual, q, jac=jacobian, bounds=(lo, hi), max_nfev=20, ftol=1e-4)
        q = fitted.x
        assert np.isfinite(q).all()
        solution.append(q)
        costs.append(float(np.linalg.norm(fitted.fun)))
    joints = np.asarray(solution)
    feet_z = sole_heights(model, root, quats, joints)
    floor_shift = -float(np.quantile(feet_z.min(axis=1), .05))
    root[:, 2] += floor_shift
    frames = np.column_stack((root, root_rot.as_rotvec(), joints)).astype(np.float32)
    stats = {"leg_scale": leg_scale, "constant_root_height_offset_m": floor_shift,
             "weighted_ik_residual_median": float(np.median(costs)), "weighted_ik_residual_max": max(costs)}
    return frames, quats, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asf", type=Path, required=True)
    parser.add_argument("--amc", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Set CUDA_VISIBLE_DEVICES=""')
    repo = Path(__file__).resolve().parents[1]
    r5 = (repo.parent / "r5").resolve()
    output = args.output.resolve()
    if output == r5 or not output.is_relative_to(r5):
        parser.error("Use a new directory under ../r5")
    xml = repo.parent / "r2/upstream/MimicKit/data/assets/g1/g1.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert (model.nq, model.nv, model.nu, model.nbody - 2) == (36, 35, 29, 30)
    assert model.body("head_link").jntnum.item() == 0
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))
    assert np.allclose(np.linalg.norm(model.jnt_axis[1:], axis=1), 1)
    geom_ids = np.asarray([get_foot_geoms(model, side) for side in ("left", "right")])
    bones, parents, length_unit = read_asf(args.asf)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"source": "CMU Graphics Lab Motion Capture Database, subject 35",
               "catalog": "https://mocap.cs.cmu.edu/search.php?subjectnumber=35",
               "license": "https://mocap.cs.cmu.edu/faqs.php", "asf_sha256": sha256(args.asf.read_bytes()),
               "metres_per_asf_length_unit": length_unit, "fps": FPS, "clips": []}
    for path in args.amc:
        root, rotation, vectors = read_amc(path, bones, parents, length_unit)
        frames, quats, stats = fit_g1(model, root, rotation, vectors, bones)
        motion_path = output / f"cmu_{path.stem}.pkl"
        payload = pickle.dumps({"fps": FPS, "loop_mode": 0, "frames": frames.tolist()}, protocol=4)
        motion_path.write_bytes(payload)
        position = frames[:, :3].astype(float)
        time = np.arange(len(frames)) / FPS
        velocity = np.gradient(position, 1 / FPS, axis=0)
        quality = audit(model, time, position, quats, frames[:, 6:], velocity, geom_ids, mujoco.MjData(model))
        del quality["root_velocity_source_median_error_m_s"]  # AMC has no independent velocity observations.
        summary["clips"].append({"source_trial": path.stem, "amc_sha256": sha256(path.read_bytes()),
                                 "motion_file": motion_path.name, "motion_sha256": sha256(payload),
                                 "mean_forward_velocity_m_s": float(velocity[:, 0].mean()), **stats, **quality})
        print(f"{path.stem}: {len(frames)} frames, {quality['seconds']:.2f} s", flush=True)
    (output / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
