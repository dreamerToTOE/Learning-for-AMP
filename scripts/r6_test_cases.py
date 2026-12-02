"""Unit tests for CPU historical-reset reconstruction and archived slip measurement."""

import unittest

import numpy as np

from r6_prepare_cases import scalar_cuda_rand, stance_slip


class CaseTests(unittest.TestCase):
    def test_philox_matches_archived_reset_times(self):
        length = np.float32(1.033333420753479)
        times = [float(scalar_cuda_rand(seed, 4) * length) for seed in (43000, 43001)]
        self.assertEqual(times, [0.07290019094944, 0.749801516532898])
        self.assertNotEqual(scalar_cuda_rand(43000, 0), scalar_cuda_rand(43000, 4))

    def test_slip_counts_only_contiguous_support_from_same_foot(self):
        xy = np.array([[[0.0, 0.0], [0.0, 0.0]],
                       [[0.1, 0.0], [1.0, 0.0]],
                       [[0.2, 0.0], [2.0, 0.0]]])
        support = np.array([[True, True], [True, False], [False, True]])
        result = stance_slip(xy, support, dt=0.1)
        self.assertEqual(result["left"], {"distance_m": 0.1, "stance_pairs": 1, "mean_speed_m_s": 1.0})
        self.assertEqual(result["right"], {"distance_m": 0.0, "stance_pairs": 0, "mean_speed_m_s": None})


if __name__ == "__main__":
    unittest.main()
