"""Run MimicKit DeepMimic PPO with finite-state guards on the isolated R5 track."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from envs.env_builder import build_env
from learning.agent_builder import load_agent_file
from learning.ppo_agent import PPOAgent
from util import mp_util, util


def require_finite(context, *tensors):
    if not torch.stack([torch.isfinite(value).all() for value in tensors]).all().item():
        raise FloatingPointError(f"{context} contains non-finite values")


class GuardedPPOAgent(PPOAgent):
    def _step_env(self, action):
        require_finite("action", action)
        obs, reward, done, info = super()._step_env(action)
        engine = self._env._engine
        robot = self._env._get_char_id()
        root = engine.get_root_pos(robot)
        root_velocity = engine.get_root_vel(robot)
        joints = engine.get_dof_pos(robot)
        contact = engine.get_ground_contact_forces(robot)
        require_finite("observation, reward or robot state", obs, reward, root, root_velocity, joints, contact)
        # These broad bounds catch explosions, leaving ordinary falls to DeepMimic's done logic.
        if ((root[:, 2].abs() > 10).any() | (root_velocity.abs() > 100).any()
                | (joints.abs() > 12.57).any()).item():
            raise RuntimeError("Physics state exceeded the divergence bounds")
        return obs, reward, done, info

    def _compute_actor_loss(self, batch):
        result = super()._compute_actor_loss(batch)
        require_finite("actor loss", result["actor_loss"])
        return result

    def _compute_critic_loss(self, batch):
        result = super()._compute_critic_loss(batch)
        require_finite("critic loss", result["critic_loss"])
        return result

    def save(self, out_file):
        require_finite("policy or normalizer", *(p for p in self.state_dict().values() if p.is_floating_point()))
        super().save(out_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mode", choices=("single", "multi"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    r5 = (repo.parent / "r5").resolve()
    dataset, output = args.dataset.resolve(strict=True), args.output.resolve(strict=True)
    if not dataset.is_relative_to(r5) or not output.is_relative_to(r5):
        parser.error("Use a prepared dataset and output under ../r5")
    agent_file = Path("data/agents/deepmimic_g1_ppo_agent.yaml")
    engine_file = Path("data/engines/newton_engine.yaml")
    env_file = dataset / f"{args.mode}_train_env.yaml"
    agent_config = load_agent_file(agent_file)
    if args.envs < 1 or args.steps < 1 or args.steps % (args.envs * agent_config["steps_per_iter"]):
        parser.error("Use an integer number of rollouts: steps = updates × environments × 32")

    prepared = json.loads((dataset / "audit.json").read_text())
    skills = ("walk",) if args.mode == "single" else ("walk", "jog")
    clips = [clip for clip in prepared["clips"] if clip["split"] == "train_source" and clip["skill"] in skills]
    for clip in clips:
        digest = hashlib.sha256((dataset / clip["motion_file"]).read_bytes()).hexdigest()
        if digest != clip["motion_sha256"]:
            raise ValueError(f"Prepared motion changed: {clip['motion_file']}")
    for src, name in ((env_file, "env_config.yaml"), (agent_file, "agent_config.yaml"),
                      (engine_file, "engine_config.yaml"), (dataset / "audit.json", "audit.json")):
        shutil.copyfile(src, output / name)
    shutil.copyfile(dataset / f"{args.mode}_train_motions.yaml", output / "motions.yaml")

    device = "cuda:0"
    mp_util.init(0, 1, device, None)
    util.set_rand_seed(42)
    env = build_env(str(env_file), str(engine_file), args.envs, device, visualize=False)
    model = env._kin_char_model
    assert (model.get_num_joints() - 1, model.get_dof_size()) == (30, 29)
    assert model.get_joint_dof_dim(model.get_body_id("head_link")) == 0
    actual_paths = [Path(env._motion_lib.get_motion_file(i)).resolve() for i in range(env._motion_lib.get_num_motions())]
    assert actual_paths == [dataset / clip["motion_file"] for clip in clips], "Unexpected training motions"
    assert env._ref_joint_rot.shape[1:] == (30, 4) and env._ref_dof_vel.shape[1:] == (29,)
    agent = GuardedPPOAgent(agent_config, env, device)
    assert agent.get_action_size() == 29
    agent.train_model(max_samples=args.steps, out_dir=str(output), save_int_models=True, logger_type="txt")


if __name__ == "__main__":
    main()
