"""Gymnasium environment for A1 locomotion on flat and sloped terrain."""
import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p

from a1_robot import A1Robot, DT, POLICY_SUBSTEPS, Q_STAND, TORQUE_LIMIT, create_world
from rewards import compute_reward, stage_weights
from terrain import set_ground_slope

CONTROL_DT = DT * POLICY_SUBSTEPS
ACTION_SCALE = np.tile([0.5, 0.8, 1.0], 4)
SOFT_LIMITS = np.tile([20.0, 20.0, 25.0], 4)
STAND_HEIGHT = 0.30152


class A1Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, slope_deg=0.0, flat_probability=0.0, target_speed=0.5,
                 render_mode=None, randomize=True, schedule=(800_000, 2_500_000, 100_000)):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or human")
        if not 0 <= flat_probability <= 1 or not -20 <= slope_deg <= 20:
            raise ValueError("Invalid terrain settings")
        self.requested_slope = float(slope_deg)
        self.flat_probability = float(flat_probability)
        self.target_speed = float(target_speed)
        self.render_mode = render_mode
        self.randomize = randomize
        self.schedule = tuple(schedule)
        self.training_step = 10**12  # evaluation uses all reward terms by default
        self.weights = stage_weights(self.training_step, self.schedule)
        self.client, self.ground = create_world(gui=render_mode == "human")
        try:
            self.robot = A1Robot(self.client)
        except Exception:
            p.disconnect(physicsClientId=self.client)
            raise
        self.action_space = spaces.Box(-1, 1, shape=(12,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(45,), dtype=np.float32)
        self.previous_action = np.zeros(12)
        self.steps = 0
        self.slope = 0.0
        self.start_x = 0.0
        self.start_y = 0.0

    def set_training_step(self, step):
        step = int(step)
        if step != self.training_step:
            self.training_step = step
            self.weights = stage_weights(step, self.schedule)

    def _state(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot.body, physicsClientId=self.client)
        linear, angular = p.getBaseVelocity(self.robot.body, physicsClientId=self.client)
        rotation = np.asarray(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        gravity_body = rotation.T @ np.array([0., 0., -1.])
        q, qd = self.robot.joint_state()
        obs = np.concatenate((rotation.T @ linear * 2, rotation.T @ angular * 0.25,
                              gravity_body, q - Q_STAND, np.clip(qd, -21, 21) * 0.05,
                              self.previous_action))
        return obs.astype(np.float32), pos, orn, linear, gravity_body

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.slope = self.requested_slope
        if self.slope and self.np_random.random() < self.flat_probability:
            self.slope = 0.0
        theta = math.radians(self.slope)
        set_ground_slope(self.client, self.ground, self.slope)
        x = float(self.np_random.uniform(-0.05, 0.05)) if self.randomize else 0.0
        y = float(self.np_random.uniform(-0.05, 0.05)) if self.randomize else 0.0
        yaw = float(self.np_random.uniform(-0.03, 0.03)) if self.randomize else 0.0
        z = x * math.tan(theta) + 0.35 / math.cos(theta)
        orn = p.getQuaternionFromEuler([0, -theta, yaw])
        p.resetBasePositionAndOrientation(self.robot.body, [x, y, z], orn, physicsClientId=self.client)
        p.resetBaseVelocity(self.robot.body, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
        q = Q_STAND.copy()
        if self.randomize:
            q += self.np_random.uniform(-0.03, 0.03, size=12)
        self.robot.reset_joints(q)
        self.previous_action = np.zeros(12)
        self.steps = 0
        self.start_x = x
        self.start_y = y
        obs, *_ = self._state()
        return obs, {"slope_deg": self.slope}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Action must be a finite vector of length 12")
        action = np.clip(action, -1, 1)
        previous = self.previous_action.copy()
        target = Q_STAND + ACTION_SCALE * action
        power_sum = 0.0
        hard_count = 0
        soft_count = np.zeros(3)
        for _ in range(POLICY_SUBSTEPS):
            torque, raw = self.robot.apply_pd(target)
            # apply_pd already queried qd for this substep; reuse it.
            power_sum += float(np.dot(np.abs(torque), np.abs(self.robot.last_qd)))
            hard_count += int(np.count_nonzero(np.abs(raw) >= TORQUE_LIMIT))
            soft_count += (np.abs(torque) >= SOFT_LIMITS).reshape(4, 3).sum(axis=0)
            p.stepSimulation(physicsClientId=self.client)
        self.steps += 1
        self.previous_action = action.copy()
        obs, pos, orn, linear, gravity = self._state()
        theta = math.radians(self.slope)
        height = pos[2] * math.cos(theta) - pos[0] * math.sin(theta)
        forward_speed = linear[0] * math.cos(theta) + linear[2] * math.sin(theta)
        progress = (pos[0] - self.start_x) / math.cos(theta)
        contacts = p.getContactPoints(bodyA=self.robot.body, bodyB=self.ground,
                                      physicsClientId=self.client)
        nonfoot = any(c[3] not in self.robot.foot_links for c in contacts)
        fell = bool(height < 0.16 or gravity[2] > -0.5 or nonfoot)
        foot_states = p.getLinkStates(self.robot.body, self.robot.foot_links,
                                      computeForwardKinematics=1, physicsClientId=self.client)
        clearance = np.array([s[0][2] * math.cos(theta) - s[0][0] * math.sin(theta) - 0.02
                              for s in foot_states])
        power = power_sum / POLICY_SUBSTEPS
        reward, terms = compute_reward(forward_speed, self.target_speed, gravity, height,
                                       STAND_HEIGHT, clearance, action, previous, power, fell,
                                       self.weights)
        slope_success = self.slope != 0 and progress >= 8 and not fell
        limit = 1200 if self.slope else 1000
        terminated = bool(fell or slope_success)
        truncated = bool(self.steps >= limit and not terminated)
        success = bool(slope_success or (truncated and not self.slope))
        roll, pitch, _ = p.getEulerFromQuaternion(orn)
        info = {"slope_deg": self.slope, "fell": fell, "is_success": success,
                "reward_terms": terms, "forward_speed": float(forward_speed),
                "height": float(height), "roll": float(roll), "pitch": float(pitch),
                "lateral_y": float(pos[1] - self.start_y), "progress": float(progress),
                "power_w": power, "hard_limit_fraction": hard_count / (12 * POLICY_SUBSTEPS),
                "soft_limit_fraction_by_type": (soft_count / (4 * POLICY_SUBSTEPS)).tolist()}
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.client >= 0:
            if p.isConnected(physicsClientId=self.client):
                p.disconnect(physicsClientId=self.client)
            self.client = -1
