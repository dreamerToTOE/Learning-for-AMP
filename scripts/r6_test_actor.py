"""CPU unit tests for input checks, normalization, and the final action bound."""

import unittest

import torch

from r6_actor import Actor, require_cpu


class ActorTests(unittest.TestCase):
    def setUp(self):
        require_cpu()
        self.actor = Actor(237).requires_grad_(False)

    def test_rejects_nonfinite_wrong_shape_and_wrong_dtype(self):
        for invalid in (torch.full((237,), float("nan")), torch.full((237,), float("inf")),
                        torch.zeros(238), torch.zeros(237, dtype=torch.float64)):
            with self.subTest(observation=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    self.actor(invalid)

    def test_applies_checkpoint_normalizers_and_clips_targets(self):
        for param in self.actor.parameters():
            param.zero_()
        self.actor.observation_mean[0] = 2
        self.actor.observation_std[0] = 0.5
        self.actor.action_mean.fill_(0.1)
        self.actor.action_std.fill_(2)
        self.actor.network[0].weight[0, 0] = 1
        self.actor.network[2].weight[0, 0] = 1
        self.actor.network[4].weight[:, 0] = 0.5
        obs = torch.zeros((2, 237))
        obs[:, 0] = torch.tensor([2.25, 102.0])
        torch.testing.assert_close(self.actor.unclipped_action(obs)[:, 0], torch.tensor([0.6, 10.1]))
        torch.testing.assert_close(self.actor(obs)[:, 0], torch.tensor([0.6, 2.1]))
        torch.testing.assert_close(self.actor(obs[0]), self.actor(obs)[0])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
