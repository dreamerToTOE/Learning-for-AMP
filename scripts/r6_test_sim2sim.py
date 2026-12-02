"""CPU tests for the independent G1 observation and control contracts."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from r6_actor import require_cpu
from r6_sim2sim import G1Simulation


REPO = Path(__file__).resolve().parents[1]
UPSTREAM = REPO.parent / "r2/upstream/MimicKit"
XML = UPSTREAM / "data/assets/g1/g1.xml"


class TestNativeG1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_cpu()
        torch.set_num_threads(1)
        cls.cfg = json.loads((REPO / "configs/r6/sim2sim.json").read_text())
        cls.sim = G1Simulation(XML, cls.cfg)
        cls.init = {
            "root_pos": [0.1, -0.2, .84],
            "root_quat_xyzw": Rotation.from_euler("xyz", [0.1, -0.08, .35]).as_quat().tolist(),
            "root_vel_world": [0.9, .12, -.04],
            "root_ang_vel_world": [.3, -.4, .23],
            "joint_pos": np.linspace(-.08, .18, 29).tolist(),
            "joint_vel": np.linspace(.1, -.3, 29).tolist(),
        }

    def test_observations_match_original_encoder(self):
        sys.path.insert(0, str(UPSTREAM / "mimickit"))
        from anim.mjcf_char_model import MJCFCharModel
        from envs.char_env import compute_char_obs

        kin = MJCFCharModel("cpu")
        kin.load(str(XML))
        self.assertEqual((kin.get_num_joints() - 1, kin.get_dof_size()), (30, 29))
        self.assertEqual(kin.get_joint_dof_dim(kin.get_body_id("head_link")), 0)
        keys = [kin.get_body_id(name) for name in self.cfg["key_bodies"]]
        self.sim.reset(self.init)
        def tensor(name):
            return torch.tensor([self.init[name]], dtype=torch.float32)
        root = tensor("root_pos")
        quat = tensor("root_quat_xyzw")
        joints = kin.dof_to_rot(tensor("joint_pos"))
        positions, _ = kin.forward_kinematics(root, quat, joints)
        original = compute_char_obs(root, quat, tensor("root_vel_world"), tensor("root_ang_vel_world"),
                                    joints, tensor("joint_vel"), positions[:, keys], True, True)
        np.testing.assert_allclose(self.sim.observation(None), original[0].numpy(), atol=6e-7, rtol=0)
        np.testing.assert_allclose(self.sim.observation(1.9), np.r_[original[0].numpy(), np.float32(1.9)],
                                   atol=6e-7, rtol=0)

    def test_servo_and_closed_loop_clock(self):
        self.assertLess(self.sim.servo_check(), 1e-8)
        calls = []
        def actor(obs):
            calls.append(obs.clone())
            return torch.zeros(29)
        case = {"id": "unit", "policy": "r2", "split": "synthetic", "seed": 0,
                "command_m_s": None, "initial_skill": "walk", "phase_s": 0., "init": self.init}
        result, trace = self.sim.run(case, actor, 2)
        self.assertEqual(result["physics_steps"], 16)
        self.assertEqual(len(calls), 2)
        self.assertEqual(trace["target"].shape, (2, 29))
        self.assertFalse(torch.equal(calls[0], calls[1]))
        self.assertAlmostEqual(self.sim.data.time, 16 / 240)
        require_cpu()


if __name__ == "__main__":
    unittest.main()
