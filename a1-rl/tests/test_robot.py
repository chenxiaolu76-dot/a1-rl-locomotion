import sys
import unittest
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1_robot import A1Robot, DT, JOINT_NAMES, Q_STAND, TORQUE_LIMIT, create_world


class RobotTest(unittest.TestCase):
    def setUp(self):
        self.client, self.ground = create_world()
        self.robot = A1Robot(self.client)

    def tearDown(self):
        p.disconnect(physicsClientId=self.client)

    def test_model_and_limits(self):
        self.assertEqual(len(self.robot.joints), 12)
        self.assertEqual(len(self.robot.foot_links), 4)
        names = [p.getJointInfo(self.robot.body, i, physicsClientId=self.client)[1].decode()
                 for i in self.robot.joints]
        self.assertEqual(tuple(names), JOINT_NAMES)
        self.assertTrue(np.all(Q_STAND >= self.robot.lower))
        self.assertTrue(np.all(Q_STAND <= self.robot.upper))
        mass = sum(p.getDynamicsInfo(self.robot.body, i, physicsClientId=self.client)[0]
                   for i in range(-1, p.getNumJoints(self.robot.body, physicsClientId=self.client)))
        self.assertAlmostEqual(mass, 13.741, places=3)

    def test_torque_clipping(self):
        torque, _ = self.robot.apply_pd(Q_STAND + 10)
        self.assertTrue(np.all(np.abs(torque) <= TORQUE_LIMIT))

    def test_standing(self):
        for _ in range(round(3 / DT)):
            self.robot.apply_pd(Q_STAND)
            p.stepSimulation(physicsClientId=self.client)
        pos, orn = p.getBasePositionAndOrientation(self.robot.body, physicsClientId=self.client)
        roll, pitch, _ = p.getEulerFromQuaternion(orn)
        self.assertGreater(pos[2], 0.25)
        self.assertLess(abs(roll), 0.1)
        self.assertLess(abs(pitch), 0.1)


if __name__ == "__main__":
    unittest.main()
