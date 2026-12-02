"""Preview native G1 motion keyframes on the CPU software renderer."""

import argparse
import os
from pathlib import Path
import pickle

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("motions", type=Path, nargs="+")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Use CUDA_VISIBLE_DEVICES='' and Mesa software EGL")
    from OpenGL import GL

    spec = mujoco.MjSpec.from_file(str(args.xml.resolve(strict=True)))
    width, height = 480, 272
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    model = spec.compile()
    assert (model.nq, model.nv, model.nu, model.nbody - 2) == (36, 35, 29, 30)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 105, -10, 2.55
    args.output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=15)
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        driver = GL.glGetString(GL.GL_RENDERER).decode().lower()
        if not any(name in driver for name in ("llvmpipe", "softpipe")):
            raise RuntimeError(f"Expected Mesa software rendering, got {driver}")
        for motion in args.motions:
            with motion.open("rb") as stream:
                reference = pickle.load(stream)
            poses = np.asarray(reference["frames"])
            assert poses.shape[1] == 35 and np.isfinite(poses).all() and reference["fps"] > 0
            strip = Image.new("RGB", (3 * width, height))
            for col, i in enumerate(np.rint((len(poses) - 1) * np.array((.25, .50, .75))).astype(int)):
                pose = poses[i]
                data.qpos[:] = np.r_[pose[:3], Rotation.from_rotvec(pose[3:6]).as_quat(scalar_first=True), pose[6:]]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = (*pose[:2], .68)
                renderer.update_scene(data, camera=camera)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, width - 1, 30), fill="#142339")
                draw.text((8, 5), f"{motion.stem} | {i / reference['fps']:.2f} s | kinematic",
                          font=font, fill="white")
                strip.paste(frame, (width * col, 0))
            strip.save(args.output / f"{motion.stem}_preview.jpg", quality=85)


if __name__ == "__main__":
    main()
