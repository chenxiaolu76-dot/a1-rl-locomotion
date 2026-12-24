import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines.cpg import CANDIDATES, CPGPolicy, cpg_targets


class CPGTest(unittest.TestCase):
    def test_target_shapes_and_action_bounds(self):
        q = cpg_targets(0.0, CANDIDATES["tracking"])
        self.assertEqual(q.shape, (12,))
        self.assertTrue(np.isfinite(q).all())

    def test_policy_reset_and_episode_phase(self):
        policy = CPGPolicy(CANDIDATES["tracking"])
        first, _ = policy.predict(np.zeros(45, dtype=np.float32))
        policy.predict(np.zeros(45, dtype=np.float32))
        policy.reset()
        again, _ = policy.predict(np.zeros(45, dtype=np.float32))
        self.assertEqual(first.shape, (12,))
        self.assertTrue(np.all(np.abs(first) <= 1))
        np.testing.assert_allclose(first, again)


if __name__ == "__main__":
    unittest.main()
