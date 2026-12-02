"""Render recorded R6 physics states with native MuJoCo and software Mesa."""

import argparse
import json
import os
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 480, 270, 30


def paired_frame(model, data, camera, renderer, episode, streams, step, font):
    image = Image.new("RGB", (WIDTH * len(streams), HEIGHT))
    for column, (engine, meta, (qpos, vx, force)) in enumerate(streams):
        index = min(step, len(qpos) - 1)
        data.qpos[:] = qpos[index]
        mj.mj_kinematics(model, data)
        camera.lookat[:] = (*qpos[index, :2], 0.70)
        renderer.update_scene(data, camera=camera)
        panel = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(panel)
        command = episode["command_m_s"]
        task = "R2 walk" if command is None else f"R3 cmd {command:.1f} m/s"
        support = "".join(side if contacted >= 5 else "-" for side, contacted in
                          zip("LR", force[index], strict=True))
        stopped = " (held)" if step > index else ""
        suffix = ""
        if index == len(qpos) - 1:
            suffix = "  |  FALL" if meta["terminal"] == "FAIL" else "  |  COMPLETE"
        draw.rectangle((0, 0, WIDTH, 40), fill="#111c29")
        draw.text((9, 3), f"{engine}  |  {task}  |  {episode['id']}", font=font, fill="white")
        draw.text((9, 21), f"t={(index+1)/FPS:.2f}s{stopped}  |  vx {vx[index]:+.2f} m/s  |  "
                  f"feet {support}{suffix}", font=font, fill="white")
        image.paste(panel, (column * WIDTH, 0))
    return image


def write_clip(model, renderer, episode, streams, output):
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 110, -14, 2.5
    font = ImageFont.load_default(size=14)
    ticks = max(meta["steps"] for _, meta, _ in streams)
    indexes = sorted({0, ticks // 2, ticks - 1})
    size = (WIDTH * len(streams), HEIGHT)
    sheet = Image.new("RGB", (size[0], len(indexes) * HEIGHT))
    stem = output / episode["id"]
    writer = imageio_ffmpeg.write_frames(str(stem.with_suffix(".mp4")), size, fps=FPS,
                                        codec="libx264", macro_block_size=1,
                                        output_params=["-crf", "25", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for step in range(ticks):
            image = paired_frame(model, data, camera, renderer, episode, streams, step, font)
            pixels = np.asarray(image)
            writer.send(pixels)
            if step in indexes:
                sheet.paste(image, (0, indexes.index(step) * HEIGHT))
        if any(meta["terminal"] == "FAIL" for _, meta, _ in streams):
            for _ in range(45):
                writer.send(pixels)
    finally:
        writer.close()
    sheet.save(output / f"{episode['id']}_frames.png", optimize=True)
    print(f"{episode['id']}: {ticks} simulated controls", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True, help="Native episodes.json")
    parser.add_argument("--newton", type=Path, help="Historical R3 evaluation JSON for paired views")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    r6 = (Path(__file__).resolve().parents[1].parent / "r6").resolve()
    if not args.output.resolve().is_relative_to(r6):
        parser.error("Write media under ../r6")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("MUJOCO_GL") != "egl"
            or os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1" or os.environ.get("GALLIUM_DRIVER") != "llvmpipe"
            or Path(os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES", "")).name != "50_mesa.json"):
        parser.error("Use the documented CPU Mesa EGL environment")
    native = json.loads(args.native.read_text())
    if native["device"] != "cpu" or native["cuda_initialized"]:
        parser.error("Expected a CPU simulation archive")
    cases = {episode["id"]: episode for episode in native["episodes"]}
    queued = [cases[case] for case in args.cases]
    history = json.loads(args.newton.read_text()) if args.newton else None
    if history:
        archived = {episode["id"]: episode for episode in history["episodes"]}
        columns = history["columns"]
        qpos_cols = [columns.index(k) for k in ("x", "y", "z", "qw", "qx", "qy", "qz",
                                                  *native["parameters"]["joint_names"])]
        velocity_col = columns.index("vx_world")
        force_cols = [columns.index(f"{side}_sole_force_n") for side in ("left", "right")]
    model = mj.MjModel.from_xml_path(str(args.xml.resolve(strict=True)))
    args.output.mkdir(parents=True, exist_ok=False)
    with (np.load(args.native.with_name("traces.npz"), allow_pickle=False) as traces,
          mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer):
        device = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in device.lower():
            raise RuntimeError(f"Expected CPU llvmpipe, got {device}")
        print(device, flush=True)
        for case in queued:
            key = case["id"]
            seq = tuple(traces[f"{key}__{name}"] for name in ("qpos", "root_vx", "foot_force"))
            streams = [("MuJoCo native CPU", case, seq)]
            if history:
                with np.load(args.newton.with_suffix(".npz"), allow_pickle=False) as recorded:
                    rows = recorded[key]
                    streams.insert(0, ("Newton historical", archived[key],
                                       (rows[:, qpos_cols], rows[:, velocity_col], rows[:, force_cols])))
            if any(meta["steps"] != len(stream[0]) for _, meta, stream in streams):
                raise ValueError(f"Unexpected frame count for {key}")
            write_clip(model, renderer, case, streams, args.output)


if __name__ == "__main__":
    main()
