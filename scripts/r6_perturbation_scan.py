"""Run the frozen G1 R6-2a CPU perturbation protocol and aggregate paired scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean
from time import perf_counter

import mujoco
import numpy as np
import torch

from r6_actor import load_actor, require_cpu
from r6_perturbation_engine import PerturbedG1


REPO = Path(__file__).resolve().parents[1]
R6 = REPO.parent / "r6"
OUTPUT_ROOT = R6 / "perturbations"
TRACE_KEYS = (
    "qpos", "root_vx", "foot_force", "contact_slip", "pelvis_pitch_deg",
    "action_age_substeps",
)
METRICS = (
    "duration_s", "forward_m", "lateral_m", "abs_lateral_m", "mean_forward_m_s",
    "mae_vx_full_m_s", "mae_vx_alive_m_s", "forward_speed_bias_m_s",
    "foot_support_switches", "contact_slip_rate_m_s", "contact_slip_peak_m_s",
    "native_contact_point_slip_total_m", "joint_velocity_hf_fraction",
    "joint_velocity_second_difference_rms_rad_s", "target_step_rms_rad",
    "target_second_difference_rms_rad", "terminal_pelvis_pitch_deg",
    "pelvis_pitch_p95_abs_deg", "terminal_pelvis_height_m",
)
ARCHIVED_SCALARS = (
    "duration_s", "forward_m", "lateral_m", "mean_forward_m_s", "mae_vx_full_m_s",
    "pelvis_height_p05_m", "first_control_qpos",
)
ARCHIVED_EXACT = ("terminal", "fall_reasons", "steps", "physics_steps", "foot_support_switches", "flight_bouts")
ARCHIVED_SIDES = ("foot_slip_m", "foot_slip_speed_m_s", "native_contact_point_slip_m")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(expected):
    for relative, digest in expected.items():
        actual = sha256(R6 / relative)
        if actual != digest:
            raise ValueError(f"Frozen input SHA-256 mismatch for {relative}: {actual}")


def conditions_from_protocol(protocol):
    conditions = [{"id": "nominal", "factor": None, "value": None, "perturbation": {}}]
    for factor, grid in protocol["factors"].items():
        values = grid["values"]
        if len(set(values)) != len(values) or grid["nominal"] not in values:
            raise ValueError(f"Invalid grid {factor}")
        for value in values:
            if value == grid["nominal"]:
                continue
            parameters = {factor: value}
            if factor == "velocity_noise_std_m_s":
                parameters["noise_seed"] = protocol["noise_seed"]
            conditions.append({"id": f"{factor}__{value:g}", "factor": factor,
                               "value": value, "perturbation": parameters})
    conditions.extend({"id": key, "factor": "held_out", "value": None, "perturbation": params}
                      for key, params in protocol["held_out"].items())
    if len({condition["id"] for condition in conditions}) != len(conditions):
        raise ValueError("Duplicate perturbation condition ID")
    return conditions


def metrics(row, trace):
    command = row["command_m_s"]
    pitch = trace["pelvis_pitch_deg"]
    return {
        "abs_lateral_m": abs(row["lateral_m"]),
        "native_contact_point_slip_total_m": sum(row["native_contact_point_slip_m"].values()),
        "mae_vx_alive_m_s": None if command is None else float(np.abs(trace["root_vx"] - command).mean()),
        "forward_speed_bias_m_s": None if command is None else float(trace["root_vx"].mean() - command),
        "pelvis_pitch_p95_abs_deg": float(np.quantile(np.abs(pitch), .95)),
    }


def initialize_worker():
    global ACTORS
    require_cpu()
    torch.set_num_threads(1)
    ACTORS = {variant: load_actor(R6 / "models" / f"{variant}_actor.pt") for variant in ("r2", "r3")}


def run_condition(condition, folder, config, xml, cases):
    started = perf_counter()
    sim = PerturbedG1(xml, config, condition["perturbation"])
    parameters = sim.parameters()
    folder.mkdir()
    rows, raw = [], {}
    steps = config["duration_s"] * config["control_hz"]
    for case in cases:
        row, trace = sim.run(case, ACTORS[case["policy"]], steps)
        row.update(metrics(row, trace))
        rows.append(row)
        for name in TRACE_KEYS:
            raw[f"{case['id']}__{name}"] = trace[name]
    np.savez_compressed(folder / "traces.npz", **raw)
    require_cpu()
    write_json(folder / "episodes.json", {
        "mujoco": mujoco.__version__, "device": "cpu", "cuda_initialized": False,
        "wall_seconds_including_serialization": perf_counter() - started,
        **condition, "parameters": parameters, "episodes": rows,
    })
    return rows


def baseline_check(rows, references, raw_path, historical_path):
    diffs = {}
    with np.load(raw_path, allow_pickle=False) as actual, np.load(historical_path, allow_pickle=False) as nominal:
        for row in rows:
            case = row["id"]
            expected = references[case]
            for key in ARCHIVED_EXACT:
                if row[key] != expected[key]:
                    raise RuntimeError(f"Nominal regression in {case}.{key}: {row[key]} != {expected[key]}")
            for key in (*ARCHIVED_SCALARS, *ARCHIVED_SIDES):
                a, b = row[key], expected[key]
                if key in ARCHIVED_SIDES:
                    if a.keys() != b.keys():
                        raise RuntimeError(f"Nominal regression in side keys {case}.{key}")
                    values = list(zip(a.values(), b.values(), strict=True))
                else:
                    values = [(a, b)]
                for x, y in values:
                    update_nominal_diff(diffs, key, case, x, y)
            for key in ("qpos", "root_vx", "foot_force", "contact_slip"):
                field = f"{case}__{key}"
                update_nominal_diff(diffs, key, case, actual[field], nominal[field])
    return {"cases": len(rows), "absolute_tolerance": 1e-8, "max_absolute_difference": diffs}


def update_nominal_diff(diffs, key, case, actual, expected):
    if actual is None or expected is None:
        if actual is not expected:
            raise RuntimeError(f"Nominal null mismatch in {case}.{key}")
        return
    x, y = np.asarray(actual), np.asarray(expected)
    if x.shape != y.shape or not np.allclose(x, y, atol=1e-8, rtol=0):
        raise RuntimeError(f"Nominal physics regression in {case}.{key}")
    diffs[key] = max(diffs.get(key, 0), float(np.max(np.abs(x - y))))


def group_stats(rows, references):
    complete = [r for r in rows if r["terminal"] == "TIME"]
    nominal_complete = [r for r in rows if references[r["id"]]["terminal"] == "TIME"]
    both_complete = [r for r in nominal_complete if r["terminal"] == "TIME"]
    new_falls = [r["id"] for r in nominal_complete if r["terminal"] == "FAIL"]
    rescues = [r["id"] for r in complete if references[r["id"]]["terminal"] == "FAIL"]
    if any(r["terminal"] not in {"TIME", "FAIL"} for r in rows):
        raise ValueError("Unexpected episode terminal")
    return {
        "episodes": len(rows), "completions": len(complete), "falls": len(rows) - len(complete),
        "completion_rate": len(complete) / len(rows), "nominal_completions": len(nominal_complete),
        "new_falls": len(new_falls), "rescues": len(rescues),
        "new_fall_ids": new_falls, "rescued_ids": rescues,
        "fall_reasons": dict(Counter(reason for row in rows for reason in row["fall_reasons"])),
        "mean": average_metrics(rows),
        "matched_nominal_completers_mean": average_metrics(nominal_complete),
        "matched_both_completers_mean": average_metrics(both_complete),
    }


def average_metrics(rows):
    fields = {}
    for key in METRICS:
        values = [row[key] for row in rows if row.get(key) is not None]
        fields[key] = round(mean(values), 7) if values else None
    return fields


def condition_summary(condition, rows, references):
    groups = {"all": rows}
    for row in rows:
        if row["policy"] == "r2":
            names = ("r2", f"r2_{row['split']}")
        else:
            command = f"r3_{row['command_m_s']:.1f}"
            names = ("r3", command, f"{command}_{row['initial_skill']}")
        for name in names:
            groups.setdefault(name, []).append(row)
    ranges = [row["live_floor_friction_range"] for row in rows if row["live_floor_friction_range"] is not None]
    if not ranges:
        raise RuntimeError(f"No measured foot-floor friction: {condition['id']}")
    expected_mu = condition["perturbation"].get("friction", 1.)
    if not np.allclose(ranges, expected_mu, atol=1e-9, rtol=0):
        raise RuntimeError(f"Actual foot-floor friction differs from requested {expected_mu} in {condition['id']}")
    measured = {"minimum": min(a for a, _ in ranges), "maximum": max(b for _, b in ranges),
                "episodes_with_observation": len(ranges),
                "contact_pair_samples": sum(row["live_floor_friction_pair_samples"] for row in rows)}
    return {**condition, "effective_foot_floor_mu": measured,
            "groups": {name: group_stats(group, references) for name, group in groups.items()}}


def main():
    require_cpu()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=REPO / "configs/r6/perturbations.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--condition", action="append", help="Run only selected condition IDs")
    parser.add_argument("--case", action="append", help="Run only selected R6-1 case IDs")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT_ROOT.resolve()) or output == OUTPUT_ROOT.resolve():
        parser.error("Output must be a new subdirectory under ../r6/perturbations/")
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    verify_inputs(protocol["frozen_inputs_sha256"])
    cases = read_json(R6 / "cases.json")
    if len(cases) != 59 or len({row["id"] for row in cases}) != 59:
        raise ValueError("Expected 59 frozen paired cases")
    if args.case:
        if not set(args.case) <= {row["id"] for row in cases}:
            parser.error("Unknown case ID")
        cases = [row for row in cases if row["id"] in args.case]
    conditions = conditions_from_protocol(protocol)
    if args.condition:
        if not set(args.condition) <= {row["id"] for row in conditions}:
            parser.error("Unknown condition ID")
        conditions = [row for row in conditions if row["id"] in args.condition]
    config = read_json(REPO / "configs/r6/sim2sim.json")
    xml = REPO.parent / "r2/upstream/MimicKit/data/assets/g1/g1.xml"
    references = {row["id"]: row for row in read_json(R6 / "runs/single_all/episodes.json")["episodes"]}
    output.mkdir(parents=True, exist_ok=False)
    (output / "conditions").mkdir()
    protocol_digest = hashlib.sha256(protocol_bytes).hexdigest()
    (output / "protocol.json").write_bytes(protocol_bytes)
    write_json(output / "inputs.json", {"protocol_sha256": protocol_digest, **protocol["frozen_inputs_sha256"]})
    print(f"{len(conditions)} conditions × {len(cases)} cases | protocol SHA-256 {protocol_digest}", flush=True)

    summaries = []
    nominal = None
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn"),
                             initializer=initialize_worker) as pool:
        jobs = []
        for condition in conditions:
            folder = output / "conditions" / condition["id"]
            jobs.append((condition, folder, pool.submit(run_condition, condition, folder, config, xml, cases)))
        for condition, folder, job in jobs:
            rows = job.result()
            entry = condition_summary(condition, rows, references)
            if condition["id"] == "nominal":
                nominal = baseline_check(rows, references, folder / "traces.npz", R6 / "runs/single_all/traces.npz")
                print(f"Nominal crosscheck passed for {nominal['cases']} cases", flush=True)
            summaries.append(entry)
            mu = entry["effective_foot_floor_mu"]
            groups = entry["groups"]
            outcomes = [f"{key}={groups[key]['completions']}/{groups[key]['episodes']}"
                        for key in ("r2", "r3_1.0", "r3_1.9") if key in groups]
            print(f"{condition['id']}: {' '.join(outcomes)} | actual foot-floor μ "
                  f"[{mu['minimum']:g},{mu['maximum']:g}], {mu['contact_pair_samples']} samples", flush=True)

    verify_inputs(protocol["frozen_inputs_sha256"])
    require_cpu()
    write_json(output / "summary.json", {
        "protocol_sha256": protocol_digest, "reference_project_commit": protocol["reference_project_commit"],
        "device": "cpu", "cuda_initialized": False, "mujoco": mujoco.__version__,
        "cases_per_condition": len(cases), "conditions_total": len(conditions),
        "total_rollouts": len(conditions) * len(cases), "wall_seconds": perf_counter() - started,
        "frozen_inputs_sha256": protocol["frozen_inputs_sha256"], "nominal_crosscheck": nominal,
        "factors": protocol["factors"], "held_out": list(protocol["held_out"]),
        "conditions": summaries,
    })


if __name__ == "__main__":
    main()
