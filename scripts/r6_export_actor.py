"""Verify frozen weights and write only the deterministic G1 Actor tensors."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from r6_actor import load_actor, require_cpu


def export(variant, spec, root, output_dir):
    checkpoint = root / spec["checkpoint"]
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"{variant} checkpoint SHA-256 mismatch: {digest}")
    full_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    key_map = {
        "observation_mean": "_obs_norm._mean",
        "observation_std": "_obs_norm._std",
        "action_mean": "_a_norm._mean",
        "action_std": "_a_norm._std",
    }
    layers = ("_actor_layers.0", "_actor_layers.2", "_action_dist._mean_net")
    for index, layer in zip((0, 2, 4), layers, strict=True):
        for param in ("weight", "bias"):
            key_map[f"network.{index}.{param}"] = f"_model.{layer}.{param}"
    state = {dest: full_state[key].detach().clone() for dest, key in key_map.items()}
    if any(tensor.dtype != torch.float32 for tensor in state.values()):
        raise ValueError("Expected float32 checkpoint tensors")

    path = output_dir / f"{variant}_actor.pt"
    with path.open("xb") as stream:
        torch.save({"format": "g1_actor_v1", "observation_size": spec["observation_size"],
                    "source_sha256": digest, "state_dict": state}, stream)
    load_actor(path)
    return {"checkpoint_sha256": digest, "export_sha256": sha256(path.read_bytes()).hexdigest(),
            "file": path.name, "bytes": path.stat().st_size, "observation_size": spec["observation_size"]}


def main():
    require_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    if not output.is_relative_to((root.parent / "r6").resolve()):
        parser.error("Export models into ../r6/")
    manifest = json.loads(args.manifest.read_text())
    output.mkdir(parents=True, exist_ok=True)
    summary = {variant: export(variant, manifest[variant], root, output) for variant in ("r2", "r3")}
    (output / "export.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert not torch.cuda.is_initialized()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
