"""Prepare legal HOLD G1 DeepMimic training and independent evaluation datasets."""

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import yaml

from r3_prepare_hold import convert, sha256


def save_yaml(path, content):
    path.write_text(yaml.safe_dump(content, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Run this preparation with CUDA_VISIBLE_DEVICES=""')

    repo = Path(__file__).resolve().parents[1]
    r5 = (repo.parent / "r5").resolve()
    upstream = repo.parent / "r2/upstream/MimicKit"
    hold = (repo.parent / "r3/assets/hold").resolve(strict=True)
    output = args.output.resolve()
    if output == r5 or not output.is_relative_to(r5):
        parser.error("Create a new dataset directory under ../r5")
    selection = json.loads(args.selection.read_text())
    expected = {(skill, split) for skill in ("walk", "jog") for split in ("train_source", "held_out_source")}
    clips = selection["clips"]
    if len(clips) != 4 or {(c["skill"], c["split"]) for c in clips} != expected:
        parser.error("Select one train and one held-out trial per skill")
    if len({c["path"] for c in clips}) != 4:
        parser.error("Train and held-out sources must come from separate trials")

    xml = upstream / "data/assets/g1/g1.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    assert (model.nq, model.nv, model.nu) == (36, 35, 29)
    assert model.nbody - 2 == 30 and model.body("head_link").jntnum.item() == 0
    joint_names = [model.joint(index).name for index in range(1, model.njnt)]
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30))

    sources = []
    for clip in clips:
        source = (hold / clip["path"]).resolve(strict=True)
        if not source.is_relative_to(hold) or sha256(source.read_bytes()) != clip["sha256"]:
            raise ValueError(f"HOLD source SHA-256 mismatch: {source}")
        sources.append(source)
    output.mkdir(parents=True, exist_ok=False)
    records = [convert(path, clip, model, joint_names, output) for path, clip in zip(sources, clips, strict=True)]
    (output / "audit.json").write_text(json.dumps({
        **selection, "robot_xml_sha256": sha256(xml.read_bytes()),
        "joint_names": joint_names, "clips": records,
    }, indent=2, allow_nan=False) + "\n")

    env = yaml.safe_load((upstream / "data/envs/deepmimic_g1_env.yaml").read_text())
    for mode, skills in (("single", ("walk",)), ("multi", ("walk", "jog"))):
        mode_records = [clip for clip in records if clip["skill"] in skills]
        for split in ("train", "eval"):
            active = [clip for clip in mode_records if split == "eval" or clip["split"] == "train_source"]
            dataset = output / f"{mode}_{split}_motions.yaml"
            save_yaml(dataset, {"motions": [
                {"file": str(output / clip["motion_file"]), "weight": 1.0} for clip in active
            ]})
            save_yaml(output / f"{mode}_{split}_env.yaml", {**env, "motion_file": str(dataset)})
            if split == "eval":
                cases = [
                    {"motion_id": i, "phase_s": round(fraction * clip["seconds"], 6),
                     "split": clip["split"], "skill": clip["skill"]}
                    for i, clip in enumerate(active) for fraction in (0.0, 0.1, 0.2, 0.3)
                ]
                (output / f"{mode}_cases.json").write_text(json.dumps(cases, indent=2) + "\n")
                if mode == "multi":
                    probes = cases[1::4]  # Same 10% offset for one case of each trial.
                    for suffix, rows in (
                        ("", probes),
                        ("_train", [case for case in probes if case["split"] == "train_source"]),
                        ("_held_out", [case for case in probes if case["split"] == "held_out_source"]),
                    ):
                        (output / f"probe{suffix}_cases.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
