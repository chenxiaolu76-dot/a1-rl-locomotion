import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1_env import A1Env
from rewards import compute_reward, stage_weights
from terrain import create_ground, measure_slope, set_ground_slope


class EnvironmentTest(unittest.TestCase):
    def test_slope_measurement(self):
        client = p.connect(p.DIRECT)
        try:
            ground = create_ground(client)
            for angle in (0, 3, 5, 8):
                set_ground_slope(client, ground, angle)
                self.assertAlmostEqual(measure_slope(client), angle, places=2)
        finally:
            p.disconnect(physicsClientId=client)

    def test_reset_and_step(self):
        env = A1Env(slope_deg=5)
        try:
            obs, _ = env.reset(seed=7)
            again, _ = env.reset(seed=7)
            np.testing.assert_allclose(obs, again, atol=1e-5)
            self.assertEqual(obs.shape, (45,))
            obs, reward, terminated, truncated, info = env.step(np.zeros(12, dtype=np.float32))
            self.assertTrue(np.isfinite(obs).all() and math.isfinite(reward))
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            self.assertEqual(info["slope_deg"], 5)
            self.assertFalse(terminated or truncated)
            with self.assertRaises(ValueError):
                env.step(np.zeros(11))
        finally:
            env.close()

    def test_reward_schedule(self):
        self.assertEqual(stage_weights(0)["energy"], 0)
        self.assertAlmostEqual(stage_weights(850_000)["orientation"], 0.15)
        self.assertAlmostEqual(stage_weights(2_600_000)["energy"], 1e-4)

    def test_reward_ablation_options(self):
        hard = stage_weights(850_000, hard_switch=True)
        self.assertAlmostEqual(hard["orientation"], 0.3)
        self.assertEqual(stage_weights(799_999, hard_switch=True)["orientation"], 0)
        disabled = stage_weights(2_600_000, disabled=("smooth", "energy"))
        self.assertEqual(disabled["smooth"], 0)
        self.assertEqual(disabled["energy"], 0)
        self.assertEqual(disabled["orientation"], 0.3)
        with self.assertRaises(ValueError):
            stage_weights(0, disabled=("unknown",))

    def test_env_reward_ablation(self):
        env = A1Env(slope_deg=0, disabled_rewards=("smooth",), hard_switch=True)
        try:
            env.set_training_step(0)
            self.assertEqual(env.weights["smooth"], 0)
            self.assertEqual(env.weights["orientation"], 0)
            _, _, _, _, info = env.step(np.zeros(12, dtype=np.float32))
            self.assertEqual(info["reward_terms"]["smooth"], 0)
        finally:
            env.close()

    def test_velocity_reward_is_nonnegative_tracking(self):
        weights = stage_weights(0)

        def velocity_term(v):
            _, terms = compute_reward(
                v, 0.5, np.array([0.0, 0.0, -1.0]), 0.30152, 0.30152,
                np.zeros(4), np.zeros(12), np.zeros(12), 0.0, False, weights,
            )
            return terms["velocity"]

        self.assertAlmostEqual(velocity_term(0.0), 0.0)
        self.assertAlmostEqual(velocity_term(0.25), 0.5)
        self.assertAlmostEqual(velocity_term(0.5), 1.0)
        self.assertAlmostEqual(velocity_term(-0.1), 0.0)
        self.assertAlmostEqual(velocity_term(1.0), 0.0)

    def test_cpg_residual_zero_action_walks(self):
        env = A1Env(slope_deg=0, cpg_residual=True, cpg_candidate="tracking")
        try:
            env.reset(seed=1)
            for _ in range(100):
                _, _, terminated, truncated, info = env.step(np.zeros(12))
                self.assertFalse(terminated or truncated)
            self.assertGreater(info["progress"], 0.05)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
