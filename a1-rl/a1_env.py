"""Gymnasium environment for A1 locomotion on flat and sloped terrain."""
import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p

from a1_robot import A1Robot, DT, POLICY_SUBSTEPS, Q_STAND, TORQUE_LIMIT, create_world
from cpg_core import CANDIDATES, cpg_targets
from rewards import compute_reward, resolve_schedule, weights_at
from terrain import set_ground_slope

CONTROL_DT = DT * POLICY_SUBSTEPS
ACTION_SCALE = np.tile([0.5, 0.8, 1.0], 4)
SOFT_LIMITS = np.tile([20.0, 20.0, 25.0], 4)
STAND_HEIGHT = 0.30152


class A1Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(self, slope_deg=0.0, flat_probability=0.0, target_speed=0.5,
                 render_mode=None, randomize=True, schedule=None, reward_schedule=None,
                 hard_switch=False, disabled_rewards=(), cpg_residual=False,
                 cpg_candidate="tracking", cpg_residual_scale=0.25, diagnostics=False):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or human")
        if not 0 <= flat_probability <= 1 or not -20 <= slope_deg <= 20:
            raise ValueError("Invalid terrain settings")
        if cpg_residual and cpg_candidate not in CANDIDATES:
            raise ValueError(f"Unknown CPG candidate: {cpg_candidate}")
        if not math.isfinite(cpg_residual_scale) or cpg_residual_scale < 0:
            raise ValueError("cpg_residual_scale must be non-negative")
        self.requested_slope = float(slope_deg)
        self.flat_probability = float(flat_probability)
        self.target_speed = float(target_speed)
        self.render_mode = render_mode
        self.randomize = randomize
        self.diagnostics = diagnostics
        if schedule is not None:  # Existing checkpoints store a three-element list.
            if reward_schedule is not None:
                raise ValueError("Specify only one of schedule and reward_schedule")
            b, c, ramp = schedule
            reward_schedule = dict(stage_b=b, stage_c=c, ramp=ramp)
        self.schedule = resolve_schedule(reward_schedule, hard_switch=hard_switch,
                                         disabled=disabled_rewards)
        self.hard_switch = bool(hard_switch)
        self.disabled_rewards = tuple(disabled_rewards)
        self.cpg_residual = bool(cpg_residual)
        self.cpg_residual_scale = float(cpg_residual_scale)
        self.cpg_params = CANDIDATES[cpg_candidate] if self.cpg_residual else None
        self.training_step = None
        self.set_training_step(10**12)  # evaluation defaults to final weights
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
        self.min_height = 0.35
        self.start_x = 0.0
        self.start_y = 0.0

    def set_training_step(self, step):
        step = int(step)
        if step != self.training_step:
            self.training_step = step
            self.weights = weights_at(self.schedule, step, self.hard_switch, self.disabled_rewards)
        return self.weights.copy()

    def _clearance(self, theta):
        states = p.getLinkStates(self.robot.body, self.robot.foot_links,
                                 computeForwardKinematics=1, physicsClientId=self.client)
        return np.array([s[0][2] * math.cos(theta) - s[0][0] * math.sin(theta) - 0.02
                         for s in states])

    def _trace(self, contacts, clearance, target, height, roll, pitch):
        return dict(step=self.steps, height_m=height, roll_rad=roll, pitch_rad=pitch,
                    foot_clearance_m=clearance.tolist(), target_rad=target.tolist(),
                    contact_links=sorted({self.robot.link_names[c[3]] for c in contacts}))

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
        self.min_height = 0.35
        obs, *_ = self._state()
        info = {"slope_deg": self.slope}
        if self.diagnostics:
            contacts = p.getClosestPoints(self.robot.body, self.ground, 0,
                                          physicsClientId=self.client)
            info["trace"] = self._trace(contacts, self._clearance(theta),
                                        np.clip(q, self.robot.lower, self.robot.upper),
                                        self.min_height, 0., -theta)
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all():
            raise ValueError("Action must be a finite vector of length 12")
        action = np.clip(action, -1, 1)
        previous = self.previous_action.copy()
        if self.cpg_params is None:
            applied = action
        else:
            # CPG prior plus a learned residual.  A zero policy therefore
            # reproduces the open-loop E0 gait instead of standing still.
            phase = 2 * math.pi * self.cpg_params.frequency_hz * self.steps * CONTROL_DT
            base_q = cpg_targets(phase, self.cpg_params)
            base = np.clip((base_q - Q_STAND) / ACTION_SCALE, -1, 1)
            applied = np.clip(base + self.cpg_residual_scale * action, -1, 1)
        target = Q_STAND + ACTION_SCALE * applied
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
        nonfoot = {c[3] for c in contacts if c[3] not in self.robot.foot_links}
        low, tilt = bool(height < 0.16), bool(gravity[2] > -0.5)
        fell = low or tilt or bool(nonfoot)
        self.min_height = min(self.min_height, height)
        clearance = self._clearance(theta)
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
                "low_height": low, "excessive_tilt": tilt, "nonfoot_contact": bool(nonfoot),
                "contact_links": sorted(self.robot.link_names[i] for i in nonfoot),
                "min_height": self.min_height,
                "reward_terms": terms, "forward_speed": float(forward_speed),
                "height": float(height), "roll": float(roll), "pitch": float(pitch),
                "lateral_y": float(pos[1] - self.start_y), "progress": float(progress),
                "power_w": power, "hard_limit_fraction": hard_count / (12 * POLICY_SUBSTEPS),
                "soft_limit_fraction_by_type": (soft_count / (4 * POLICY_SUBSTEPS)).tolist()}
        if self.diagnostics:
            info["target"] = self.robot.last_target
            info["residual"] = action if self.cpg_residual else None
            if self.steps <= 5:
                info["trace"] = self._trace(contacts, clearance, self.robot.last_target,
                                            height, roll, pitch)
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.client >= 0:
            if p.isConnected(physicsClientId=self.client):
                p.disconnect(physicsClientId=self.client)
            self.client = -1
