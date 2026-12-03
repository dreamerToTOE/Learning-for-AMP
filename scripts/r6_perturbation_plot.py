"""Plot per-factor CPU perturbation curves and held-out stress-set results."""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


GROUPS = (
    ("r2", "R2 no command (35)", "#2069af", "o"),
    ("r3_1.0", "R3 1.0 m/s (12)", "#9d410b", "s"),
    ("r3_1.9", "R3 1.9 m/s (12)", "#1c725d", "^"),
)
METRICS = (
    ("completion_rate", "Completed 10 s (%)"),
    ("mae_vx_full_m_s", "10 s speed MAE (m/s)"),
    ("abs_lateral_m", "Absolute lateral drift (m)"),
    ("contact_slip_rate_m_s", "Supported contact slip (m/s)"),
)
FIGURES = {
    "friction": ("Ground contact", (("friction", "Effective sliding friction", 1),)),
    "latency": ("Latency", (
        ("action_delay_substeps", "Substep action delay (ms)", 1000 / 240),
        ("action_delay_controls", "Whole-control action delay (ms)", 1000 / 30),
        ("observation_delay_controls", "Whole-control observation delay (ms)", 1000 / 30),
    )),
    "actuation_mass": ("Model and actuator mismatch", (
        ("mass_scale", "Total mass / nominal", 1),
        ("trunk_mass_scale", "Pelvis and torso mass / nominal", 1),
        ("torso_com_x_m", "Torso local-X COM shift (cm)", 100),
        ("kp_scale", "Position gain / nominal", 1),
        ("kd_scale", "Velocity gain / nominal", 1),
        ("torque_scale", "Torque limit / nominal", 1),
    )),
    "observation": ("State-estimation errors", (
        ("height_bias_m", "Pelvis height bias (cm)", 100),
        ("vx_bias_m_s", "World +X velocity bias (m/s)", 1),
        ("velocity_noise_std_m_s", "World XYZ velocity noise SD (m/s)", 1),
        ("yaw_bias_deg", "World frame heading bias (deg)", 1),
    )),
}


def metric(group, field):
    if field == "completion_rate":
        return 100 * group[field]
    found = group["mean"][field]
    return np.nan if found is None else found


def axis_style(axis, field, label):
    axis.grid(True, alpha=0.25, linewidth=0.6)
    axis.set_title(label, fontsize=10, loc="left")
    axis.spines[["right", "top"]].set_visible(False)
    if field == "completion_rate":
        axis.set_ylim(0, 103)
    elif field == "joint_velocity_hf_fraction":
        axis.set_ylim(0, min(1, max(.1, axis.get_ylim()[1])))
    else:
        axis.set_ylim(bottom=0)


def save_figure(fig, title, file, show_nominal_marker=True):
    handles = [Line2D([0], [0], label=label, color=color, marker=symbol)
               for _, label, color, symbol in GROUPS]
    h = fig.get_figheight()
    fig.suptitle(title, x=.012, y=1-.09/h, ha="left", fontsize=16, fontweight="bold")
    fig.legend(handles=handles, ncols=3, loc="upper left", bbox_to_anchor=(.006, 1-.34/h),
               frameon=False, fontsize=9)
    live_segment = "Drift and contact slip describe the live segment, which can be shorter after a fall."
    note = "Dotted lines mark nominal settings. " + live_segment if show_nominal_marker else live_segment
    fig.text(.014, .05/h, note, fontsize=8, color="#4b5460")
    fig.tight_layout(rect=(0, .18/h, 1, 1-.66/h))
    fig.savefig(file, dpi=122, bbox_inches="tight", metadata={"Software": "Learning-for-AMP"})
    plt.close(fig)


def curves(summary, by_factor, nominal, axes, dimensions, metrics):
    for row, (factor, label, scale) in enumerate(dimensions):
        spec = summary["factors"][factor]
        values = spec["values"]
        xs = np.asarray(values) * scale
        conditions = [nominal if value == spec["nominal"] else by_factor[factor, value] for value in values]
        for axis, (field, title) in zip(axes[row], metrics, strict=True):
            for group, group_label, color, symbol in GROUPS:
                ys = [metric(condition["groups"][group], field) for condition in conditions]
                if np.isfinite(ys).any():
                    axis.plot(xs, ys, marker=symbol, label=group_label, color=color,
                              markersize=4, linewidth=1.5, alpha=.9)
            axis.axvline(spec["nominal"] * scale, color="#747d86", linestyle=":", linewidth=1)
            axis.set_xlabel(label, fontsize=8.5)
            axis.set_xticks(xs)
            labels = [f"{x:.3g}" for x in xs]
            if factor == "mass_scale":
                axis.set_xticklabels(labels, fontsize=7.5, rotation=40, ha="right")
            else:
                axis.set_xticklabels(labels, fontsize=7.5)
            axis_style(axis, field, title)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "r6/perturbations"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not args.output.resolve().is_relative_to(root.resolve()):
        parser.error("Hide CUDA and write to a fresh directory under ../r6/perturbations")
    summary = json.loads(args.summary.read_text())
    if summary["cases_per_condition"] != 59 or summary["device"] != "cpu" or summary["cuda_initialized"]:
        parser.error("Use the full CPU-only 59-case summary")
    by_id = {row["id"]: row for row in summary["conditions"]}
    by_factor = {(row["factor"], row["value"]): row for row in by_id.values() if row["factor"] is not None}
    nominal = by_id["nominal"]
    args.output.mkdir(parents=True, exist_ok=False)
    for name, (title, dimensions) in FIGURES.items():
        metrics = METRICS
        if name == "latency":
            metrics += (("joint_velocity_hf_fraction", "Joint-speed power >6 Hz (fraction)"),)
        fig, axes = plt.subplots(len(dimensions), len(metrics),
                                 figsize=(len(metrics) * 3.25, 2.2 * len(dimensions) + .8), squeeze=False)
        curves(summary, by_factor, nominal, axes, dimensions, metrics)
        save_figure(fig, title, args.output / f"{name}.png")

    conditions = [nominal, *(by_id[name] for name in summary["held_out"])]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(len(METRICS) * 3.25, 3.4), squeeze=False)
    xs = np.arange(len(conditions))
    for axis, (field, title) in zip(axes[0], METRICS, strict=True):
        for offset, (group, label, color, _) in enumerate(GROUPS, start=-1):
            ys = [metric(condition["groups"][group], field) for condition in conditions]
            axis.bar(xs + .22 * offset, ys, width=.21, label=label, color=color)
        axis.set_xticks(xs, [row["id"].replace("combined_", "Mix ").title() for row in conditions], fontsize=8)
        axis_style(axis, field, title)
    save_figure(fig, "Frozen held-out stress cases", args.output / "heldout.png", show_nominal_marker=False)


if __name__ == "__main__":
    main()
