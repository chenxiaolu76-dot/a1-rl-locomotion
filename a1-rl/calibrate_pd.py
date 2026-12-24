"""Compare three PD gain sets using a standing and a 0.1 rad step test."""
import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p

from a1_robot import A1Robot, DT, Gains, Q_STAND, TORQUE_LIMIT, create_world

CANDIDATES = {
    "soft": Gains((30, 40, 50), (0.8, 1.0, 1.2)),
    "nominal": Gains((40, 50, 60), (0.8, 1.0, 1.2)),
    "stiff": Gains((60, 70, 80), (1.2, 1.4, 1.6)),
}


def measure(gains):
    client, _ = create_world()
    try:
        robot = A1Robot(client, gains=gains)
        heights, errors, saturation = [], [], []
        for step in range(round(3 / DT)):
            _, raw = robot.apply_pd(Q_STAND)
            p.stepSimulation(physicsClientId=client)
            if step >= round(2 / DT):
                heights.append(p.getBasePositionAndOrientation(robot.body, physicsClientId=client)[0][2])
                errors.append(robot.joint_state()[0] - Q_STAND)
                saturation.append(np.mean(np.abs(raw) >= TORQUE_LIMIT))
        target = Q_STAND + 0.1
        initial_q, _ = robot.joint_state()
        step_positions, step_saturation = [], []
        for _ in range(round(2 / DT)):
            _, raw = robot.apply_pd(target)
            p.stepSimulation(physicsClientId=client)
            step_positions.append(robot.joint_state()[0])
            step_saturation.append(np.mean(np.abs(raw) >= TORQUE_LIMIT))
        errors = np.asarray(errors)
        step_positions = np.asarray(step_positions)
        final_q = step_positions[-round(0.5 / DT):].mean(axis=0)
        # Measure settling around the observed final position. Gravity causes
        # a steady tracking offset with a pure PD controller.
        outside = np.flatnonzero(np.max(np.abs(step_positions - final_q), axis=1) > 0.01)
        settling = (int(outside[-1]) + 2) * DT if len(outside) else 0.0
        settled = settling <= 1.8  # at least 0.2 s inside the band
        direction = np.sign(final_q - initial_q)
        overshoot = np.maximum((step_positions - final_q) * direction, 0)
        return {
            "kp": gains.kp, "kd": gains.kd,
            "standing_height_mean_m": float(np.mean(heights)),
            "standing_height_range_m": float(np.ptp(heights)),
            "standing_error_rms_rad": float(np.sqrt(np.mean(errors ** 2))),
            "standing_hard_limit_fraction": float(np.mean(saturation)),
            "step_final_error_rms_rad": float(np.sqrt(np.mean((final_q - target) ** 2))),
            "step_max_overshoot_vs_final_rad": float(overshoot.max()),
            "step_settled_within_0_01_rad_of_final": bool(settled),
            "step_settling_time_s": float(settling) if settled else None,
            "step_hard_limit_fraction": float(np.mean(step_saturation)),
        }
    finally:
        p.disconnect(physicsClientId=client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "reports" / "pd_calibration.json")
    args = parser.parse_args()
    results = {name: measure(gains) for name, gains in CANDIDATES.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
