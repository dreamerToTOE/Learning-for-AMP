"""CPU regressions for the physical and estimator perturbation interfaces."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch

from r6_actor import require_cpu
from r6_perturbation_engine import PerturbedG1, high_frequency_fraction
from r6_sim2sim import G1Simulation


ROOT = Path(__file__).resolve().parents[1]
XML = ROOT.parent / "r2/upstream/MimicKit/data/assets/g1/g1.xml"


class PerturbationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_cpu()
        torch.set_num_threads(1)
        cls.config = json.loads((ROOT / "configs/r6/sim2sim.json").read_text())
        cls.case = {
            "id": "test", "policy": "r2", "split": "synthetic", "seed": 123,
            "command_m_s": None, "initial_skill": "walk", "phase_s": 0.,
            "init": {"root_pos": [0., 0., .84], "root_quat_xyzw": [0., 0., 0., 1.],
                     "root_vel_world": [.25, 0., 0.], "root_ang_vel_world": [0., 0., 0.],
                     "joint_pos": np.linspace(-.08, .08, 29).tolist(),
                     "joint_vel": np.zeros(29).tolist()},
        }

    def sim(self, **kwargs):
        return PerturbedG1(XML, self.config, kwargs)

    @staticmethod
    def actor(_obs):
        return torch.full((29,), 0.2, dtype=torch.float32)

    def test_no_change_when_nominal(self):
        baseline = G1Simulation(XML, self.config)
        untouched, traces = baseline.run(self.case, self.actor, 4)
        treatment, observed = self.sim().run(self.case, self.actor, 4)
        for key in untouched:
            self.assertEqual(untouched[key], treatment[key], key)
        for key in traces:
            if key != "inference_ms":
                np.testing.assert_array_equal(traces[key], observed[key], err_msg=key)

    def test_friction_takes_effect_in_solved_contacts(self):
        for value in (.2, 1., 1.3):
            with self.subTest(mu=value):
                sim = self.sim(friction=value)
                diag = sim.parameters()
                self.assertGreater(diag["live_floor_probe_contact_count"], 0)
                self.assertEqual(diag["live_floor_probe_tangent_mu_min_max"], [value, value])
                self.assertEqual(diag["floor_contact_priority"], int(value != 1.))
                np.testing.assert_array_equal(sim.model.geom_friction[sim.contact_geoms, 0],
                                              np.ones(len(sim.contact_geoms)))
                self.assertEqual(sim.model.geom_friction[sim.floor, 0], value)

    def test_mass_and_com_change_model_inertia_in_live_state(self):
        base = self.sim()
        mass = self.sim(mass_scale=.92)
        trunk = self.sim(trunk_mass_scale=1.25)
        com = self.sim(torso_com_x_m=-.04)
        for sim in (base, mass, trunk, com):
            sim.reset(self.case["init"])
        self.assertAlmostEqual(mass.data.M[0], .92 * base.data.M[0], places=11)
        self.assertAlmostEqual(trunk.data.M[0] - base.data.M[0],
                               .25 * sum(base.model.body_mass[[base.pelvis, base.torso]]), places=11)
        np.testing.assert_allclose(trunk.model.body_inertia[trunk.torso],
                                   1.25 * base.model.body_inertia[base.torso])
        rot = com.data.xmat[com.torso].reshape(3, 3)
        np.testing.assert_allclose(com.data.xipos[com.torso] - base.data.xipos[base.torso],
                                   rot @ [-.04, 0., 0.], atol=1e-13)
        self.assertAlmostEqual(com.data.M[0], base.data.M[0], places=11)
        self.assertGreater(np.max(np.abs(com.data.M - base.data.M)), 1e-4)

    def test_actuator_gains_and_clips_affect_delivered_torque(self):
        sim = self.sim(kp_scale=.7, kd_scale=1.3, torque_scale=.85)
        original = self.sim()
        self.assertLess(sim.servo_check(), 1e-8)
        np.testing.assert_allclose(sim.model.actuator_gainprm[:, 0], .7 * original.kp)
        np.testing.assert_allclose(sim.model.actuator_biasprm[:, 2], -1.3 * original.kd)
        np.testing.assert_allclose(sim.model.jnt_actfrcrange[1:, 1], .85 * original.effort)
        np.testing.assert_allclose(sim.model.actuator_forcerange[:, 1], .85 * original.effort)
        self.assertTrue(np.any(np.isclose(abs(sim.data.qfrc_actuator[6:]), .85 * original.effort)))

    def test_delay_holds_first_two_physics_steps_and_records_controls(self):
        sim = self.sim(action_delay_substeps=2)
        actual_step = mj.mj_step
        inputs = []

        def capture(model, data, *, nstep):
            inputs.append((nstep, data.ctrl.copy()))
            actual_step(model, data, nstep=nstep)

        commands = iter((.2, .3))
        with patch.object(mj, "mj_step", side_effect=capture):
            episode, trace = sim.run(self.case, lambda _: torch.full((29,), next(commands)), 2)
        self.assertEqual(episode["physics_steps"], 16)
        self.assertEqual([n for n, _ in inputs], [2, 6, 2, 6])
        np.testing.assert_array_equal(inputs[0][1], self.case["init"]["joint_pos"])
        np.testing.assert_array_equal(inputs[1][1], inputs[2][1])
        self.assertAlmostEqual(inputs[-1][1][0], .3)
        np.testing.assert_array_equal(trace["applied_target_source_step"],
                                      [[-1] * 2 + [0] * 6, [0] * 2 + [1] * 6])

    def test_related_delays_match_only_on_action_side(self):
        _, substep = self.sim(action_delay_substeps=8).run(self.case, self.actor, 4)
        _, whole_action = self.sim(action_delay_controls=1).run(self.case, self.actor, 4)
        _, whole_observation = self.sim(observation_delay_controls=1).run(self.case, self.actor, 4)
        np.testing.assert_array_equal(substep["qpos"], whole_action["qpos"])
        np.testing.assert_array_equal(whole_observation["observation"][1:],
                                      whole_observation["sampled_observation"][:-1])
        self.assertFalse(np.array_equal(whole_observation["qpos"], whole_action["qpos"]))

    def test_noise_and_bias_are_seeded_actor_inputs(self):
        sim = self.sim(height_bias_m=.03, vx_bias_m_s=-.15, velocity_noise_std_m_s=.05, noise_seed=42)
        _, first = sim.run(self.case, self.actor, 5)
        _, repeat = sim.run(self.case, self.actor, 5)
        _, nominal = self.sim().run(self.case, self.actor, 5)
        for key in first:
            if key != "inference_ms":
                np.testing.assert_array_equal(first[key], repeat[key], err_msg=key)
        np.testing.assert_array_equal(first["qpos"], nominal["qpos"])
        np.testing.assert_allclose(first["observation"][:, 0] - first["true_observation"][:, 0],
                                   .03, atol=6e-8)
        np.testing.assert_array_equal(first["observation"][:, 10:], first["true_observation"][:, 10:])
        self.assertGreater(first["observation"][:, 7:10].std(axis=0).min(), 0.)

        case = {**self.case, "command_m_s": 1.9}
        _, yaw = self.sim(yaw_bias_deg=90.).run(case, self.actor, 2)
        clean = yaw["true_observation"][0]
        injected = yaw["observation"][0]
        np.testing.assert_allclose(injected[1:4], [0., 1., 0.], atol=1e-7)
        np.testing.assert_allclose(injected[7:10], [0., .25, 0.], atol=1e-7)
        np.testing.assert_array_equal(injected[13:222], clean[13:222])
        self.assertEqual(injected[-1], clean[-1])

    def test_hf_metric_discriminates_frequencies_and_short_traces(self):
        dt = 1 / 30
        t = np.arange(180) * dt
        self.assertLess(high_frequency_fraction(np.sin(2 * np.pi * 2 * t)[:, None], dt), .001)
        self.assertGreater(high_frequency_fraction(np.sin(2 * np.pi * 9 * t)[:, None], dt), .99)
        self.assertIsNone(high_frequency_fraction(np.ones((29, 2)), dt))


if __name__ == "__main__":
    unittest.main()
