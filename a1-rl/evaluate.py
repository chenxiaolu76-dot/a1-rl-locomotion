"""Evaluate a saved PPO policy and write per-episode and aggregate metrics."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from a1_env import A1Env, CONTROL_DT


def load_settings(model_path, slope=None):
    config = json.loads((Path(model_path).parent / "config.json").read_text(encoding="utf-8"))
    settings = dict(config["env"])
    settings["flat_probability"] = 0.0  # evaluate the requested terrain only
    settings["randomize"] = True
    if slope is not None:
        settings["slope_deg"] = slope
    return settings


def evaluate_policy(model, settings, episodes, seed):
    env = A1Env(**settings)
    results = []
    try:
        for episode in range(episodes):
            # Stateful policies (for example the E0 CPG) restart their phase
            # at the beginning of every episode. PPO has no reset method.
            reset = getattr(model, "reset", None)
            if callable(reset):
                reset()
            obs, _ = env.reset(seed=seed + episode)
            samples = []
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                samples.append(info)
                if terminated or truncated:
                    break
            steady = samples[round(3 / CONTROL_DT):]
            pose = steady or samples
            speeds = [s["forward_speed"] for s in steady]
            mae = float(np.mean(np.abs(np.array(speeds) - env.target_speed))) if speeds else None
            distance = samples[-1]["progress"]
            energy = sum(s["power_w"] * CONTROL_DT for s in samples)
            mass = 13.741  # sum of masses in the vendored URDF
            slope_rad = math.radians(samples[-1]["slope_deg"])
            results.append({
                "episode": episode, "seed": seed + episode,
                "slope_deg": samples[-1]["slope_deg"], "success": int(info["is_success"]),
                "fell": int(info["fell"]), "duration_s": len(samples) * CONTROL_DT,
                "distance_m": distance, "steady_samples": len(steady),
                "speed_mae_m_s": mae,
                "speed_accuracy": 1 - mae / env.target_speed if mae is not None and env.target_speed > 0 else None,
                "max_abs_roll_rad": float(max(abs(s["roll"]) for s in pose)),
                "roll_rms_rad": float(np.sqrt(np.mean([s["roll"] ** 2 for s in pose]))),
                "max_abs_pitch_rad": float(max(abs(s["pitch"]) for s in pose)),
                "pitch_rms_rad": float(np.sqrt(np.mean([s["pitch"] ** 2 for s in pose]))),
                "pitch_relative_to_slope_rms_rad": float(np.sqrt(np.mean([(s["pitch"] + slope_rad) ** 2 for s in pose]))),
                "specific_energy_j_kg_m": energy / (mass * distance) if distance > 0.01 else None,
                "max_abs_lateral_m": float(max(abs(s["lateral_y"]) for s in pose)),
                "lateral_rms_m": float(np.sqrt(np.mean([s["lateral_y"] ** 2 for s in pose]))),
                "hard_limit_fraction": float(np.mean([s["hard_limit_fraction"] for s in samples])),
                **{f"soft_limit_{kind}_fraction": float(np.mean(
                    [s["soft_limit_fraction_by_type"][i] for s in samples]))
                   for i, kind in enumerate(("hip", "thigh", "calf"))},
            })
    finally:
        env.close()
    return results


def summarize(rows):
    keys = [k for k in rows[0] if k not in ("episode", "seed", "slope_deg")]
    summary = {}
    for key in keys:
        values = [r[key] for r in rows if r[key] is not None]
        summary[key] = {"mean": float(np.mean(values)) if values else None,
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
                        "n": len(values)}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--slope", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    settings = load_settings(args.model, args.slope)
    model = PPO.load(args.model, device="cpu")
    rows = evaluate_policy(model, settings, args.episodes, args.seed)
    summary = summarize(rows)
    out = args.out or args.model.parent / f"eval-slope{settings['slope_deg']:g}-seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved evaluation to {out.resolve()}")


if __name__ == "__main__":
    main()
