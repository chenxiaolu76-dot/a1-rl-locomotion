import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1_env import A1Env
from rewards import stage_weights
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


if __name__ == "__main__":
    unittest.main()
