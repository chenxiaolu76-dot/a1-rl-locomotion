"""Run a reproducible static-standing test and save its measured data."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pybullet as p

from a1_robot import A1Robot, DT, JOINT_NAMES, Q_STAND, TORQUE_LIMIT, create_world


def run(seconds, gui, output):
    client, ground = create_world(gui)
    rows = []
    try:
        robot = A1Robot(client)
        for step in range(round(seconds / DT)):
            torque, raw = robot.apply_pd(Q_STAND)
            p.stepSimulation(physicsClientId=client)
            pos, orn = p.getBasePositionAndOrientation(robot.body, physicsClientId=client)
            roll, pitch, yaw = p.getEulerFromQuaternion(orn)
            q, _ = robot.joint_state()
            contacts = p.getContactPoints(bodyA=robot.body, bodyB=ground, physicsClientId=client)
            feet = len({c[3] for c in contacts if c[3] in robot.foot_links})
            rows.append([((step + 1) * DT), pos[2], roll, pitch, yaw,
                         float(np.sqrt(np.mean((Q_STAND - q) ** 2))),
                         float(np.mean(np.abs(raw) >= TORQUE_LIMIT)), feet])
            if gui:
                time.sleep(DT)
        output.mkdir(parents=True, exist_ok=True)
        header = ["time_s", "base_z_m", "roll_rad", "pitch_rad", "yaw_rad",
                  "joint_error_rms_rad", "hard_limit_fraction", "feet_in_contact"]
        with (output / "stand.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        data = np.asarray(rows)
        steady = data[data[:, 0] >= min(3.0, seconds / 2)]
        summary = {
            "duration_s": seconds, "joint_order": JOINT_NAMES,
            "q_stand_rad": Q_STAND.tolist(),
            "steady_base_z_mean_m": float(steady[:, 1].mean()),
            "steady_base_z_range_m": float(np.ptp(steady[:, 1])),
            "max_abs_roll_rad": float(np.abs(steady[:, 2]).max()),
            "max_abs_pitch_rad": float(np.abs(steady[:, 3]).max()),
            "steady_joint_error_rms_rad": float(np.sqrt(np.mean(steady[:, 5] ** 2))),
            "hard_limit_fraction": float(data[:, 6].mean()),
            "mean_feet_in_contact": float(steady[:, 7].mean()),
            "minimum_base_z_m": float(data[:, 1].min()),
        }
        (output / "stand_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        p.disconnect(physicsClientId=client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "reports" / "stand")
    args = parser.parse_args()
    if args.seconds < DT:
        parser.error(f"--seconds must be at least {DT}")
    run(args.seconds, args.gui, args.output)
