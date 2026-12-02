"""Compare exported outputs with the original AMPAgent on recorded CPU observations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from gymnasium.spaces import Box
import mujoco
import numpy as np
import torch

from r6_actor import load_actor, require_cpu


class Spaces:
    """Expose the original agent's Box inputs without building a simulation."""

    def __init__(self, ranges, observation_size):
        scale = 1.4 * np.abs(ranges.astype(np.float32)).max(axis=1)
        self.actions = Box(-scale, scale, dtype=np.float32)
        self.observations = Box(-np.inf, np.inf, shape=(observation_size,), dtype=np.float32)
        self.discriminator_observations = Box(-np.inf, np.inf, shape=(2390,), dtype=np.float32)

    def get_num_envs(self):
        return 1

    def get_obs_space(self):
        return self.observations

    def get_action_space(self):
        return self.actions

    def get_disc_obs_space(self):
        return self.discriminator_observations

    def set_mode(self, mode):
        self.mode = mode


@torch.inference_mode()
def check(variant, spec, observations, root, upstream, models):
    from learning.amp_agent import AMPAgent
    from learning.base_agent import AgentMode
    from learning.agent_builder import load_agent_file

    checkpoint = root / spec["checkpoint"]
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {checkpoint}")
    dims = spec["observation_size"]
    model = mujoco.MjModel.from_xml_path(str(upstream / "data/assets/g1/g1.xml"))
    assert model.njnt == 30 and model.nu == 29
    spaces = Spaces(model.jnt_range[1:], dims)
    agent = AMPAgent(load_agent_file(checkpoint.with_name("agent_config.yaml")), spaces, "cpu")
    agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    agent.eval()
    agent.set_mode(AgentMode.TEST)
    actor = load_actor(models / f"{variant}_actor.pt")
    low = torch.from_numpy(spaces.actions.low)
    high = torch.from_numpy(spaces.actions.high)
    torch.testing.assert_close(actor.target_low, low, rtol=0, atol=0)
    torch.testing.assert_close(actor.target_high, high, rtol=0, atol=0)
    with np.load(observations, allow_pickle=False) as trace:
        inputs = []
        for key in trace.files:
            if not key.endswith("__observation"):
                continue
            values = trace[key]
            if values.ndim != 2 or values.shape[1] not in (237, 238):
                raise ValueError(f"Unexpected recorded observation shape {values.shape} in {key}")
            if values.shape[1] == dims:
                inputs.append(values)
    if not inputs:
        raise ValueError(f"No {dims}-feature observation arrays in {observations}")
    recorded = torch.from_numpy(np.concatenate(inputs, axis=0).astype(np.float32))
    if recorded.ndim != 2 or not len(recorded) or recorded.shape[1] != dims:
        raise ValueError(f"Unexpected recorded observation shape {recorded.shape}")

    expected, _ = agent._decide_action(recorded, {})
    actual = actor.unclipped_action(recorded)
    raw_error = (expected - actual).abs().max().item()
    clip_error = (expected.clamp(low, high) - actor(recorded)).abs().max().item()
    if max(raw_error, clip_error) >= 1e-6:
        raise AssertionError(f"Batch action divergence: {raw_error}, {clip_error} rad")
    one_at_a_time = 0.0
    for row in recorded.split(1):
        reference, _ = agent._decide_action(row, {})
        error = (reference[0].clamp(low, high) - actor(row[0])).abs().max().item()
        one_at_a_time = max(one_at_a_time, error)
    if one_at_a_time >= 1e-6:
        raise AssertionError(f"Single-row clipped action divergence: {one_at_a_time} rad")

    rows = list(recorded.unbind())
    warmup, samples = 100, 2000
    for i in range(warmup):
        actor(rows[i % len(rows)])
    times_ms = []
    for i in range(samples):
        row = rows[i % len(rows)]
        start = perf_counter_ns()
        actor(row)
        times_ms.append((perf_counter_ns() - start) / 1e6)
    median, p95, p99 = [float(value) for value in np.percentile(times_ms, [50, 95, 99])]
    if p99 >= 1000 / 30:
        raise AssertionError(f"CPU latency p99={p99} ms exceeds the 30 Hz control interval")
    return {"checkpoint_sha256": digest, "observation_file": observations.name,
            "observation_file_sha256": sha256(observations.read_bytes()).hexdigest(),
            "observation_count": len(recorded), "recorded_episodes": len(inputs),
            "observation_size": dims, "batch_raw_max_abs_error_rad": raw_error,
            "batch_clipped_max_abs_error_rad": clip_error, "single_row_max_abs_error_rad": one_at_a_time,
            "controlled_joints": 29, "cpu_threads": torch.get_num_threads(), "timed_calls": samples,
            "latency_ms": {"p50": median, "p95": p95, "p99": p99},
            "obs_norm": {"training_count": agent._obs_norm.get_count().item(), "clip": 10.0,
                         "mean_min": actor.observation_mean.min().item(), "mean_max": actor.observation_mean.max().item(),
                         "variance_min": actor.observation_std.square().min().item(),
                         "variance_max": actor.observation_std.square().max().item()}}


def main():
    require_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--r2-observations", type=Path, required=True)
    parser.add_argument("--r3-observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    r6 = (root.parent / "r6").resolve()
    output = args.output.resolve()
    if not output.is_relative_to(r6):
        parser.error("Keep generated results in ../r6/")
    sys.path.insert(0, str(args.upstream.resolve(strict=True) / "mimickit"))
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    results = {variant: check(variant, manifest[variant], observations, root, args.upstream, args.models)
               for variant, observations in (("r2", args.r2_observations), ("r3", args.r3_observations))}
    assert not torch.cuda.is_initialized()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
