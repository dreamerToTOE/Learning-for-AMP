#!/usr/bin/env python3
"""Summarize paired archived Newton and native MuJoCo R6 rollouts without exporting poses."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np


SIDES = ("left", "right")
TICKS = 300
CONTACT_FORCE_N = 5
METRICS = (
    "duration_s", "forward_m", "lateral_m", "abs_lateral_m", "mean_forward_m_s",
    "mae_vx_full_m_s", "mae_vx_alive_m_s", "foot_support_switches", "foot_slip_m",
    "native_contact_point_slip_m", "flight_bouts", "flight_bouts_after_first_second",
)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def by_id(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate case ID")
    return indexed


def clean_metrics(row):
    metrics = {key: row.get(key) for key in METRICS}
    metrics["abs_lateral_m"] = abs(row["lateral_m"])
    metrics["mean_forward_m_s"] = row["forward_m"] / row["duration_s"]
    for key in ("foot_slip_m", "native_contact_point_slip_m"):
        if isinstance(metrics[key], dict):
            metrics[key] = sum(metrics[key].values())
    return {
        "terminal": row["terminal"], "fall_reasons": row["fall_reasons"],
        "steps": row["steps"], **metrics,
    }


def native_metrics(row, traces):
    metrics = clean_metrics(row)
    case_id = row["id"]
    n = row["steps"]
    if not 0 < n <= TICKS or (row["terminal"] == "TIME") != (n == TICKS):
        raise ValueError(f"Invalid control length or terminal state for {case_id}")
    if row["physics_steps"] != n * 8:
        raise ValueError(f"Invalid physics-step count for {case_id}")
    vx = traces[f"{case_id}__root_vx"]
    flight = traces[f"{case_id}__flight"]
    force = traces[f"{case_id}__foot_force"]
    if vx.shape != (n,) or flight.shape != (n,) or force.shape != (n, 2):
        raise ValueError(f"Invalid trace dimensions for {case_id}")
    command = row["command_m_s"]
    if command is not None:
        metrics["mae_vx_alive_m_s"] = float(np.abs(vx - command).mean())
    starts = flight & ~np.r_[False, flight[:-1]]
    metrics["flight_bouts_after_first_second"] = int(starts[30:].sum())
    support = force >= CONTACT_FORCE_N
    pairs = (support[1:] & support[:-1]).sum(axis=0)
    metrics.update({
        "physics_steps": row["physics_steps"], "pelvis_height_p05_m": row["pelvis_height_p05_m"],
        "stance_slip": {
            side: {"distance_m": row["foot_slip_m"][side], "stance_pairs": int(pairs[i]),
                   "mean_speed_m_s": row["foot_slip_speed_m_s"][side]}
            for i, side in enumerate(SIDES)
        },
    })
    return metrics


def optional_mean(values):
    defined = [value for value in values if value is not None]
    return mean(defined) if defined else None


def summarize(rows):
    count = len(rows)
    complete = sum(row["terminal"] == "TIME" for row in rows)
    falls = sum(row["terminal"] == "FAIL" for row in rows)
    if count == 0 or complete + falls != count:
        raise ValueError("Empty aggregate or unknown terminal state")
    distances = sum(side["distance_m"] for row in rows for side in row.get("stance_slip", {}).values())
    stance_intervals = sum(side["stance_pairs"] for row in rows for side in row.get("stance_slip", {}).values())
    return {
        "episodes": count, "completions": complete, "completion_rate": complete / count,
        "falls": falls, "fall_rate": falls / count,
        "fall_reasons": dict(Counter(reason for row in rows for reason in row["fall_reasons"])),
        "mean": {key: optional_mean(row[key] for row in rows) for key in METRICS},
        "pooled_stance_slip_speed_m_s": distances * 30 / stance_intervals if stance_intervals else None,
    }


def floor_comparison(single, dual):
    a, b = by_id(single["episodes"]), by_id(dual["episodes"])
    if set(a) != set(b) or len(a) != 5 or single["cases_sha256"] != dual["cases_sha256"]:
        raise ValueError("Floor sensitivity runs must use the same five cases")
    rows = []
    for case_id, x in a.items():
        y = b[case_id]
        qpos_difference = np.asarray(y["first_control_qpos"]) - x["first_control_qpos"]
        metrics = ("duration_s", "forward_m", "lateral_m", "foot_support_switches")
        rows.append({
            "id": case_id, "single_terminal": x["terminal"], "dual_terminal": y["terminal"],
            "first_control_root_xyz_difference_m": float(np.linalg.norm(qpos_difference[:3])),
            "first_control_joint_max_abs_difference_rad": float(np.abs(qpos_difference[7:]).max()),
            "dual_minus_single": {key: y[key] - x[key] for key in metrics},
        })
    return {
        "single_floor": single["parameters"]["floor_geometries"],
        "dual_floor": dual["parameters"]["floor_geometries"], "paired_cases": rows,
    }


def reset_summary(cases):
    checks = [row["reset_check"] for row in cases]
    return {
        "phase_sources": dict(Counter(row["phase_source"] for row in cases)),
        "r2_independently_archived_matching_phases": sum("independent_r5_same_rng_phase_s" in c for c in checks),
        "r2_yaw_checks": sum("archived_initial_yaw_abs_error_deg" in c for c in checks),
        "r2_archived_initial_yaw_max_abs_error_deg": max(c.get("archived_initial_yaw_abs_error_deg", 0) for c in checks),
        "r3_origin_xy_checks": sum("archived_origin_xy_abs_error_m" in c for c in checks),
        "r3_archived_origin_xy_max_abs_error_m": max(c.get("archived_origin_xy_abs_error_m", 0) for c in checks),
        "byte_exact_matches_to_archived_cuda_observations": sum(c["byte_exact_cpu_obs"] for c in checks),
    }


def build_summary(root):
    files = {
        "case_definitions": "cases.json", "newton_episodes": "newton_comparison.json",
        "native_episodes": "runs/single_all/episodes.json", "native_traces": "runs/single_all/traces.npz",
        "floor_single_episodes": "runs/single_fixed/episodes.json",
        "floor_dual_episodes": "runs/dual_fixed/episodes.json",
        "actor_equivalence": "runs/actor_check.json", "actor_export": "models/export.json",
    }
    paths = {key: root / filename for key, filename in files.items()}
    case_hash = digest(paths["case_definitions"])
    cases = read_json(paths["case_definitions"])
    newton = by_id(read_json(paths["newton_episodes"]))
    primary = read_json(paths["native_episodes"])
    native = by_id(primary["episodes"])
    fixed_single = read_json(paths["floor_single_episodes"])
    fixed_dual = read_json(paths["floor_dual_episodes"])
    if set(by_id(cases)) != set(newton) or set(newton) != set(native) or len(cases) != 59:
        raise ValueError("Expected identical case IDs in the 59 paired runs")
    for run, floor in ((primary, "single"), (fixed_single, "single"), (fixed_dual, "dual")):
        if run["device"] != "cpu" or run["cuda_initialized"] or run["cases_sha256"] != case_hash:
            raise ValueError("Run device or case provenance mismatch")
        if run["parameters"]["floor_mode"] != floor or run["parameters"]["control_decimation"] != 8:
            raise ValueError("Unexpected native configuration")

    paired = []
    with np.load(paths["native_traces"], allow_pickle=False) as traces:
        for case in cases:
            case_id = case["id"]
            historical = newton[case_id]
            metrics = clean_metrics(historical)
            metrics["stance_slip"] = historical.get("foot_slip_by_side", {})
            paired.append({
                **{key: case[key] for key in ("id", "policy", "split", "seed", "initial_skill", "command_m_s", "phase_s")},
                "newton": metrics, "native_mujoco": native_metrics(native[case_id], traces),
            })

    groups = {}
    for name, policy, split, command, skill in [
        ("r2_fixed", "r2", "fixed", None, None),
        ("r2_held_out", "r2", "held_out", None, None),
        ("r3_1.0", "r3", "fixed", 1.0, None), ("r3_1.9", "r3", "fixed", 1.9, None),
        *[(f"r3_{command}_{skill}_init", "r3", "fixed", command, skill)
          for command in (1.0, 1.9) for skill in ("walk", "jog")],
    ]:
        rows = [row for row in paired if (row["policy"], row["split"], row["command_m_s"]) == (policy, split, command)
                and (skill is None or row["initial_skill"] == skill)]
        groups[name] = {engine: summarize([row[engine] for row in rows]) for engine in ("newton", "native_mujoco")}

    return {
        "schema_version": 1, "base_commit": "137dbd9",
        "provenance": {key: {"path_under_r6": files[key], "sha256": digest(path)} for key, path in paths.items()},
        "historical_newton_sources_under_workspace_parent": sorted({row["source"] for row in newton.values()}),
        "actor_export": read_json(paths["actor_export"]), "actor_equivalence": read_json(paths["actor_equivalence"]),
        "reset_audit": reset_summary(cases), "native_device": primary["device"],
        "native_cuda_initialized": primary["cuda_initialized"], "native_mujoco_version": primary["mujoco"],
        "native_wall_seconds_excluding_model_construction_and_serialization":
            primary["wall_seconds_excluding_model_construction_and_serialization"],
        "native_parameters": primary["parameters"], "groups": groups, "paired_episodes": paired,
        "floor_sensitivity": floor_comparison(fixed_single, fixed_dual),
        "metric_notes": {
            "forward_and_lateral": "World X and Y displacement from the case reset, computed through termination.",
            "velocity_mae": "World X tracking error. Full-horizon MAE pads post-termination velocity with zero.",
            "support_switches": "Changes of supporting side among single-support samples; threshold 5 N.",
            "foot_slip": "Total world XY distance of the two ankle-roll origins during consecutive samples with the "
                         "same foot supported (at least 5 N). This proxy also includes rolling and pivoting. "
                         "Historical R2 poses with forces were unavailable.",
            "native_contact_point_slip": "Separate native-only, normal-force-weighted horizontal contact-point "
                                         "speed integrated for each foot at the control rate.",
            "flight_bouts": "Contiguous samples with both feet below the contact-force threshold and soles above "
                            "1 cm. A brief bout at reset or near a fall is not a running gait.",
            "falls": "Evaluation termination conditions in the corresponding engine and historical experiment.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r6-dir", type=Path, default=Path("../r6"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Run with CUDA_VISIBLE_DEVICES=""')
    summary = build_summary(args.r6_dir)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
