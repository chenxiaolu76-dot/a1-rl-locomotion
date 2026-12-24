"""Render a saved policy to MP4 using PyBullet's CPU renderer."""
import argparse
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pybullet as p
import torch
from stable_baselines3 import PPO

from a1_env import A1Env, CONTROL_DT
from evaluate import load_settings


def record_policy(policy, settings, seconds, seed, out):
    """Render any object with ``predict(obs, deterministic=True)`` to MP4."""
    env = A1Env(**settings)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset()
        obs, _ = env.reset(seed=seed)
        with imageio.get_writer(str(out), fps=25, codec="libx264", macro_block_size=1) as writer:
            for i in range(math.ceil(seconds / CONTROL_DT)):
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                if i % 2 == 0:
                    pos, _ = p.getBasePositionAndOrientation(env.robot.body, physicsClientId=env.client)
                    view = p.computeViewMatrixFromYawPitchRoll(pos, 1.5, 45, -20, 0, 2)
                    projection = p.computeProjectionMatrixFOV(60, 640 / 480, 0.05, 50)
                    image = p.getCameraImage(640, 480, viewMatrix=view, projectionMatrix=projection,
                                             renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)
                    rgb = np.asarray(image[2], dtype=np.uint8).reshape(480, 640, 4)[:, :, :3]
                    writer.append_data(rgb)
                if terminated or truncated:
                    break
    finally:
        env.close()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--slope", type=float)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    torch.set_num_threads(1)
    model = PPO.load(args.model, device="cpu")
    out = record_policy(model, load_settings(args.model, args.slope), args.seconds, args.seed, args.out)
    print(f"Saved video to {out.resolve()}")


if __name__ == "__main__":
    main()
