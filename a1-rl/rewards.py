"""Reward terms and the three-stage weight schedule."""
import numpy as np


def stage_weights(step, schedule=(800_000, 2_500_000, 100_000)):
    start_b, start_c, ramp = schedule
    if not (0 < start_b < start_c and ramp > 0):
        raise ValueError("Invalid reward schedule")
    b = float(np.clip((step - start_b) / ramp, 0, 1))
    c = float(np.clip((step - start_c) / ramp, 0, 1))
    return {"velocity": 1.0, "alive": 0.5, "fall": 1.0,
            "orientation": 0.3 * b, "height": 0.1 * b,
            "feet": 0.1 * b, "smooth": 0.01 * b, "energy": 1e-4 * c}


def compute_reward(v_forward, target_speed, gravity_body, height, stand_height,
                   foot_clearance, action, previous_action, power, fell, weights):
    terms = {
        "velocity": -abs(v_forward - target_speed),
        "alive": 1.0,
        "orientation": -float(gravity_body[0] ** 2 + gravity_body[1] ** 2),
        "height": -abs(height - stand_height),
        "feet": float(np.mean(np.clip(foot_clearance / 0.06, 0, 1))),
        "smooth": -float(np.sum((action - previous_action) ** 2)),
        "energy": -float(power),
        "fall": -100.0 if fell else 0.0,
    }
    weighted = {key: value * weights[key] for key, value in terms.items()}
    return float(sum(weighted.values())), weighted
