"""Measure fixed-observation sensitivity of the frozen G1 Actors on nominal CPU rollouts."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch

from r6_actor import load_actor, require_cpu


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def audit(observations, actor):
    nominal = actor(observations)
    rows = {}
    for name, index, offsets in (("pelvis_z_m", 0, (-.03, -.015, .015, .03)),
                                 ("world_vx_m_s", 7, (-.20, -.10, .10, .20))):
        sigma = actor.observation_std[index].item()
        rows[name] = {"observation_index": index, "normalizer_std": sigma, "offsets": []}
        for offset in offsets:
            sample = observations.clone()
            sample[:, index] += offset
            actual = actor(sample)
            error = (actual - nominal).square().mean(dim=1).sqrt().numpy()
            z_normalized = (sample[:, index] - actor.observation_mean[index]) / sigma
            rows[name]["offsets"].append({
                "offset": offset, "offset_over_std": offset / sigma,
                "target_rms_per_observation_median_rad": float(np.median(error)),
                "target_rms_per_observation_p95_rad": float(np.quantile(error, .95)),
                "target_element_max_abs_rad": (actual - nominal).abs().max().item(),
                "affected_feature_clip_fraction": (z_normalized.abs() > 10).float().mean().item(),
            })
    return rows


def main():
    require_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r6 = Path(__file__).resolve().parents[2] / "r6"
    if not args.output.resolve().is_relative_to((r6 / "perturbations").resolve()):
        parser.error("Keep results under ../r6/perturbations")
    torch.set_num_threads(1)
    run = r6 / "runs/single_all"
    original = json.loads((run / "episodes.json").read_text())
    trace_file = run / "traces.npz"
    manifest = json.loads((r6 / "models/export.json").read_text())
    summary = {"device": "cpu", "sample": "All 300 control observations of every nominal 10 s finisher",
               "source_trace_sha256": sha256(trace_file), "policies": {}}
    with np.load(trace_file, allow_pickle=False) as traces:
        for variant in ("r2", "r3"):
            path = r6 / "models" / f"{variant}_actor.pt"
            digest = sha256(path)
            if digest != manifest[variant]["export_sha256"]:
                raise ValueError(f"Unexpected frozen Actor hash for {variant}")
            cases = [row for row in original["episodes"] if row["policy"] == variant and row["terminal"] == "TIME"]
            observations = torch.from_numpy(np.concatenate([traces[f"{row['id']}__observation"] for row in cases]))
            if len(observations) != 300 * len(cases):
                raise ValueError("Nominal finisher must have 300 control observations")
            summary["policies"][variant] = {"cases": len(cases), "observations": len(observations),
                                           "actor_sha256": digest, "features": audit(observations, load_actor(path))}
    require_cpu()
    summary["cuda_initialized"] = False
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
