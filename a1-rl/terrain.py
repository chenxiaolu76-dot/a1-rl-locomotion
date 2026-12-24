"""Flat and constant-slope terrain with its surface passing through the origin."""
import argparse
import math

import numpy as np
import pybullet as p


def ground_pose(slope_deg):
    if not -20 <= slope_deg <= 20:
        raise ValueError("Slope must be between -20 and 20 degrees")
    theta = math.radians(slope_deg)
    half_thickness = 0.05
    orientation = p.getQuaternionFromEuler([0, -theta, 0])
    # Top-face normal is (-sin(theta), 0, cos(theta)).
    center = [half_thickness * math.sin(theta), 0, -half_thickness * math.cos(theta)]
    return center, orientation


def create_ground(client, slope_deg=0.0):
    center, orientation = ground_pose(slope_deg)
    half_thickness = 0.05
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[20, 10, half_thickness],
                                   physicsClientId=client)
    visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[20, 10, half_thickness],
                                 rgbaColor=[0.75, 0.77, 0.78, 1], physicsClientId=client)
    ground = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
                               baseVisualShapeIndex=visual, basePosition=center,
                               baseOrientation=orientation, physicsClientId=client)
    p.changeDynamics(ground, -1, lateralFriction=0.7, restitution=0,
                     physicsClientId=client)
    return ground


def set_ground_slope(client, ground, slope_deg):
    center, orientation = ground_pose(slope_deg)
    p.resetBasePositionAndOrientation(ground, center, orientation, physicsClientId=client)


def measure_slope(client):
    xs = np.linspace(-4, 4, 10)
    hits = p.rayTestBatch([[float(x), 3, 10] for x in xs],
                          [[float(x), 3, -10] for x in xs], physicsClientId=client)
    if any(hit[0] < 0 for hit in hits):
        raise RuntimeError("Slope measurement ray missed the ground")
    zs = np.array([hit[3][2] for hit in hits])
    # Closed-form least-squares slope. This is equivalent to polyfit(xs, zs, 1)
    # but avoids LAPACK (np.polyfit / np.linalg.lstsq), which crashes on some
    # NumPy builds used with PyBullet.
    x_centered = xs - xs.mean()
    gradient = float(np.dot(x_centered, zs - zs.mean()) / np.dot(x_centered, x_centered))
    return math.degrees(math.atan(gradient))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--angle", type=float, default=5)
    args = parser.parse_args()
    client = p.connect(p.DIRECT)
    try:
        create_ground(client, args.angle)
        print(f"Nominal: {args.angle:.3f} deg, measured: {measure_slope(client):.3f} deg")
    finally:
        p.disconnect(physicsClientId=client)
