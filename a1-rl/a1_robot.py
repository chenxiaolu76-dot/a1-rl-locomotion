"""Unitree A1 model loading and torque PD control for PyBullet."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parent
URDF = ROOT / "assets" / "a1.urdf"
LEGS = ("FR", "FL", "RR", "RL")
JOINT_TYPES = ("hip", "thigh", "calf")
JOINT_NAMES = tuple(f"{leg}_{kind}_joint" for leg in LEGS for kind in JOINT_TYPES)
DT = 1 / 250
POLICY_SUBSTEPS = 5
TORQUE_LIMIT = 33.5
Q_STAND = np.tile([0.0, 0.8, -1.5], 4)


@dataclass
class Gains:
    kp: tuple = (40.0, 50.0, 60.0)
    kd: tuple = (0.8, 1.0, 1.2)

    def vectors(self):
        return np.tile(self.kp, 4), np.tile(self.kd, 4)


@contextmanager
def bullet_urdf_path():
    """Stage the self-contained URDF if Bullet cannot read a Unicode path."""
    if str(URDF).isascii():
        yield str(URDF)
        return
    with tempfile.TemporaryDirectory(prefix="a1-bullet-") as directory:
        path = Path(directory) / "a1.urdf"
        if not str(path).isascii():
            raise RuntimeError("Set TEMP and TMP to an ASCII-only directory.")
        shutil.copyfile(URDF, path)
        yield str(path)


class A1Robot:
    def __init__(self, client: int, height: float = 0.35, gains=None):
        self.client = client
        self.gains = gains or Gains()
        self.kp, self.kd = self.gains.vectors()
        with bullet_urdf_path() as path:
            self.body = p.loadURDF(
                path, [0, 0, height], useFixedBase=False,
                flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=client,
            )
        by_name = {}
        self.foot_links = []
        self.link_names = {-1: "trunk"}
        for index in range(p.getNumJoints(self.body, physicsClientId=client)):
            info = p.getJointInfo(self.body, index, physicsClientId=client)
            self.link_names[index] = info[12].decode()
            if info[2] == p.JOINT_REVOLUTE:
                by_name[info[1].decode()] = index
            if info[12].decode() in {f"{leg}_foot" for leg in LEGS}:
                self.foot_links.append(index)
        if set(by_name) != set(JOINT_NAMES):
            raise ValueError(f"Unexpected revolute joints: {sorted(by_name)}")
        self.joints = [by_name[name] for name in JOINT_NAMES]
        self.lower, self.upper = np.array([
            p.getJointInfo(self.body, j, physicsClientId=client)[8:10]
            for j in self.joints
        ]).T
        p.setJointMotorControlArray(
            self.body, self.joints, p.VELOCITY_CONTROL,
            forces=[0.0] * 12, physicsClientId=client,
        )
        for link in self.foot_links:
            p.changeDynamics(self.body, link, lateralFriction=0.7,
                             restitution=0, physicsClientId=client)
        self.reset_joints()

    def reset_joints(self, q=None):
        q = Q_STAND if q is None else np.asarray(q, dtype=float)
        for index, position in zip(self.joints, np.clip(q, self.lower, self.upper)):
            p.resetJointState(self.body, index, float(position), targetVelocity=0,
                              physicsClientId=self.client)

    def joint_state(self):
        states = p.getJointStates(self.body, self.joints, physicsClientId=self.client)
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

    def apply_pd(self, target):
        target = np.clip(np.asarray(target, dtype=float), self.lower, self.upper)
        self.last_target = target
        q, qd = self.joint_state()
        # Callers that need the velocity used for this torque can reuse it
        # instead of querying PyBullet again.
        self.last_qd = qd
        raw = self.kp * (target - q) - self.kd * qd
        torque = np.clip(raw, -TORQUE_LIMIT, TORQUE_LIMIT)
        p.setJointMotorControlArray(
            self.body, self.joints, p.TORQUE_CONTROL,
            forces=torque.tolist(), physicsClientId=self.client,
        )
        return torque, raw


def create_world(gui=False):
    client = p.connect(p.GUI if gui else p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not connect to PyBullet")
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(DT, physicsClientId=client)
    p.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=client)
    from terrain import create_ground
    ground = create_ground(client)
    if gui:
        p.resetDebugVisualizerCamera(1.4, 45, -25, [0, 0, 0.25], physicsClientId=client)
    return client, ground
