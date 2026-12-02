"""Render recorded Newton poses with tracking statistics in software MuJoCo."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import pickle
import tempfile

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from r3_preview_hold import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Use CUDA_VISIBLE_DEVICES='' and the Mesa software EGL renderer")
    from OpenGL import GL

    results = json.loads(args.evaluation.read_text())
    dt = results["dt"]
    spec = mujoco.MjSpec.from_file(str(args.xml.resolve(strict=True)))
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 360
    model = spec.compile()
    with mujoco.Renderer(model, width=64, height=64):
        gl = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(driver in gl.lower() for driver in ("llvmpipe", "softpipe")):
            raise RuntimeError(f"Expected software rendering, got {gl}")
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.evaluation.with_suffix(".npz")) as traces, tempfile.TemporaryDirectory(dir=args.output) as tmp:
        motion = Path(tmp) / "poses.pkl"
        for episode in results["episodes"]:
            i = episode["id"]
            pose = traces[f"{i}_pose"]
            joints = np.column_stack((pose[:, :3], Rotation.from_quat(pose[:, 3:7]).as_rotvec(), pose[:, 7:]))
            forces = traces[f"{i}_foot_force_n"]
            flight = traces[f"{i}_flight"]
            root_error = traces[f"{i}_errors"][:, 0]
            annotations = []
            for step, (force, in_flight, error) in enumerate(zip(forces, flight, root_error, strict=True), 1):
                feet = "".join(side if f >= results["contact_n"] else "-" for f, side in zip(force, "LR", strict=True))
                last = f" | {episode['terminal']}" if step == len(pose) else ""
                annotations.append(f"{episode['skill']} reference | {step * dt:.2f}s | root error {error:.2f} m"
                                   f" | {'air' if in_flight else feet}{last}")
            with motion.open("wb") as stream:
                pickle.dump({"fps": 1 / dt, "frames": np.vstack((joints, joints[-1])),
                             "annotations": [*annotations, annotations[-1]]}, stream)
            stem = f"{args.evaluation.stem}_{episode['skill']}_{i}"
            video = args.output / f"{stem}.mp4"
            render(motion, model, video)
            with closing(imageio_ffmpeg.read_frames(str(video))) as frames:
                width, height = next(frames)["size"]
                wanted = sorted({0, len(pose) // 2, len(pose) - 1})
                strip = Image.new("RGB", (len(wanted) * width, height))
                found = []
                for index, frame in enumerate(frames):
                    if index in wanted:
                        strip.paste(Image.frombytes("RGB", (width, height), frame), (len(found) * width, 0))
                        found.append(index)
                assert found == wanted
                strip.save(args.output / f"{stem}_frames.jpg", quality=84)


if __name__ == "__main__":
    main()
