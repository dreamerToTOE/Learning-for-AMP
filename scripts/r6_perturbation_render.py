"""Render paired nominal and perturbed R3 physics traces using Mesa llvmpipe."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from OpenGL import GL

from r6_render import FPS, HEIGHT, WIDTH, paired_frame


HOLD_CREDIT = "HOLD: RAI Institute and Boston Dynamics (CC BY 4.0)"
G1_CREDIT = "G1 asset: Unitree Robotics (BSD-3-Clause)"


def read_episode(path, case):
    run = json.loads((path / "episodes.json").read_text())
    if run["device"] != "cpu" or run["cuda_initialized"]:
        raise ValueError(f"Expected CPU simulation archive at {path}")
    episode = next(e for e in run["episodes"] if e["id"] == case)
    with np.load(path / "traces.npz", allow_pickle=False) as traces:
        qpos, vx, force, slip = [traces[f"{case}__{key}"]
                                 for key in ("qpos", "root_vx", "foot_force", "contact_slip")]
    if qpos.shape != (episode["steps"], 36) or any(len(term) != len(qpos) for term in (vx, force, slip)):
        raise ValueError(f"Trace length mismatch for {case} in {path}")
    if episode["policy"] != "r3":
        raise ValueError("Publish only R3 HOLD-based cases with documented data rights")
    return episode, (qpos, vx, force), np.max(np.where(force >= 5, slip, 0), axis=1)


def clip_bounds(args, nominal, perturbation):
    first = args.start_step - 1
    if args.profile == "fall":
        if nominal["terminal"] != "TIME" or perturbation["terminal"] != "FAIL":
            raise ValueError("The fall case must pair nominal completion with a perturbation fall")
        end = min(nominal["steps"], perturbation["steps"] + FPS)
    else:
        if nominal["terminal"] != "TIME" or perturbation["terminal"] != "TIME":
            raise ValueError("The recovery case must pair two completed episodes")
        end = perturbation["steps"]
    end = min(end, args.end_step) if args.end_step is not None else end
    if not (0 <= first < end):
        raise ValueError("Empty or invalid clip window")
    if args.profile == "fall" and not first < perturbation["steps"] <= end:
        raise ValueError("The clip must contain the perturbation termination")
    return first, end


def render(args, model, nominal, perturbation, frames, slip, first, end):
    video = args.output / f"perturbation_{args.profile}.mp4"
    if video.exists():
        raise FileExistsError(video)
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 110, -14, 2.5
    font = ImageFont.load_default(size=14)
    size = (2 * WIDTH, HEIGHT + 64)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        ogl_name = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in ogl_name.lower():
            raise RuntimeError(f"Expected software Mesa llvmpipe, got {ogl_name}")
        print(ogl_name, flush=True)
        writer = imageio_ffmpeg.write_frames(str(video), size, fps=FPS, codec="libx264",
                                            macro_block_size=1,
                                            output_params=["-crf", "25", "-movflags", "+faststart"])
        writer.send(None)
        try:
            for step in range(first, end):
                image = Image.new("RGB", size, "#111c29")
                image.paste(paired_frame(model, data, camera, renderer, nominal, frames, step, font), (0, 0))
                draw = ImageDraw.Draw(image)
                nom = slip[0][step]
                alt = f"{slip[1][step]:.2f} m/s" if step < len(slip[1]) else "episode ended"
                draw.text((9, HEIGHT + 3), f"Peak supported-foot point speed | nominal {nom:.2f} m/s"
                          f"  |  perturbed {alt}", fill="white", font=font)
                draw.text((9, HEIGHT + 22), f"Perturbation: {args.parameters}", fill="white", font=font)
                draw.text((9, HEIGHT + 41), f"{HOLD_CREDIT}     |     {G1_CREDIT}", fill="#b9c9d8", font=font)
                writer.send(np.asarray(image))
        finally:
            writer.close()
    frames_written, seconds = imageio_ffmpeg.count_frames_and_secs(str(video))
    if frames_written != end - first:
        raise RuntimeError(f"Expected {end-first} frames, read {frames_written}")
    return {
        "video": video.name,
        "bytes": video.stat().st_size,
        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "renderer": ogl_name,
        "case": args.case,
        "initial_skill": nominal["initial_skill"],
        "command_m_s": nominal["command_m_s"],
        "condition": args.perturbed.name,
        "parameters": args.parameters,
        "first_time_s": (first + 1) / FPS,
        "final_time_s": end / FPS,
        "nominal_terminal": nominal["terminal"],
        "nominal_seconds": nominal["steps"] / FPS,
        "perturbed_terminal": perturbation["terminal"],
        "perturbed_seconds": perturbation["steps"] / FPS,
        "frames": frames_written,
        "video_seconds": seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--nominal", type=Path, required=True, help="Directory with nominal episodes.json and traces.npz")
    parser.add_argument("--perturbed", type=Path, required=True, help="Directory with perturbed episodes.json and traces.npz")
    parser.add_argument("--case", required=True)
    parser.add_argument("--profile", choices=("fall", "recovery"), required=True)
    parser.add_argument("--start-step", default=1, type=int, help="First 1-based control step")
    parser.add_argument("--end-step", type=int, help="Last 1-based control step")
    parser.add_argument("--parameters", required=True, help="Verified condition settings rendered below the frame")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pert_root = Path(__file__).resolve().parents[2] / "r6/perturbations"
    if not args.output.resolve().is_relative_to(pert_root.resolve()):
        parser.error("Keep render outputs under ../r6/perturbations/")
    required_env = {"CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1",
                    "GALLIUM_DRIVER": "llvmpipe", "__EGL_VENDOR_LIBRARY_FILENAMES":
                    "/usr/share/glvnd/egl_vendor.d/50_mesa.json"}
    if any(os.environ.get(key) != value for key, value in required_env.items()):
        parser.error("Set the documented CPU Mesa EGL environment")
    nominal, nominal_frames, nom_slip = read_episode(args.nominal, args.case)
    perturbed, perturbed_frames, pert_slip = read_episode(args.perturbed, args.case)
    for key in ("command_m_s", "initial_skill", "phase_s"):
        if nominal[key] != perturbed[key]:
            raise ValueError(f"Paired traces have different {key}")
    first, end = clip_bounds(args, nominal, perturbed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = mj.MjModel.from_xml_path(str(args.xml.resolve(strict=True)))
    streams = [("Nominal", nominal, nominal_frames), ("Perturbed", perturbed, perturbed_frames)]
    record = render(args, model, nominal, perturbed, streams, (nom_slip, pert_slip), first, end)
    manifest = args.output / f"perturbation_{args.profile}.json"
    with manifest.open("x") as dest:
        json.dump(record, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
