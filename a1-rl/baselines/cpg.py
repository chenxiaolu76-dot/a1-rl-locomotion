"""E0: sinusoidal trot CPG baseline with the same low-level PD and metrics.

The CPG is open-loop: each diagonal leg pair follows a sine trajectory around
``Q_STAND`` at a fixed frequency.  The resulting joint targets are converted
into the same normalized action space used by the PPO environment, so the
baseline shares the PD controller, termination rules and evaluation metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from a1_env import ACTION_SCALE, CONTROL_DT  # noqa: E402
from a1_robot import Q_STAND  # noqa: E402
from cpg_core import CANDIDATES, DEFAULT_CANDIDATE, LEG_PHASES, cpg_targets  # noqa: E402
from evaluate import evaluate_policy, summarize  # noqa: E402


class CPGPolicy:
    """Policy adapter compatible with ``evaluate.evaluate_policy``."""

    def __init__(self, params):
        self.params = params
        self.step_count = 0

    def reset(self):
        self.step_count = 0

    def predict(self, observation, deterministic=True, **kwargs):
        del observation, deterministic, kwargs
        time_s = self.step_count * CONTROL_DT
        phase = 2 * math.pi * self.params.frequency_hz * time_s
        q = cpg_targets(phase, self.params)
        action = np.clip((q - Q_STAND) / ACTION_SCALE, -1, 1).astype(np.float32)
        self.step_count += 1
        return action, None


def evaluate_cpg(params, episodes, seed, slope=0.0, traces=None):
    settings = {"slope_deg": float(slope), "flat_probability": 0.0, "randomize": True}
    policy = CPGPolicy(params)
    rows = evaluate_policy(policy, settings, episodes, seed, traces)
    return rows, summarize(rows)


def _mean(summary, key):
    value = summary.get(key)
    return value.get("mean") if isinstance(value, dict) else None


def tune_candidates(episodes, seed, slope=0.0):
    """Evaluate every candidate and return (rows, best_candidate_name)."""
    rows = []
    for name, params in CANDIDATES.items():
        _, summary = evaluate_cpg(params, episodes, seed, slope)
        rows.append({
            "candidate": name,
            **params.to_dict(),
            "episodes": episodes,
            "seed": seed,
            "slope_deg": slope,
            "speed_accuracy_mean": _mean(summary, "speed_accuracy"),
            "success_rate_mean": _mean(summary, "success"),
            "speed_mae_mean": _mean(summary, "speed_mae_m_s"),
            "distance_mean_m": _mean(summary, "distance_m"),
            "specific_energy_mean": _mean(summary, "specific_energy_j_kg_m"),
        })

    def score(row):
        accuracy = row["speed_accuracy_mean"]
        success = row["success_rate_mean"] or 0.0
        return (success, accuracy if accuracy is not None else -math.inf)

    best = max(rows, key=score)["candidate"]
    return rows, best


def write_candidates(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_evaluation(rows, summary, out, summary_path, candidate, params,
                     episodes, seed, slope):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "candidate": candidate,
        "params": params.to_dict(),
        "episodes": episodes,
        "seed": seed,
        "slope_deg": slope,
        "metrics": summary,
    }
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="E0 CPG trot baseline")
    parser.add_argument("--eval", action="store_true", help="Evaluate the selected candidate (default)")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "E0-eval.csv")
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--candidate", choices=(*CANDIDATES, "auto"), default=DEFAULT_CANDIDATE)
    parser.add_argument("--tune", action="store_true",
                        help="Compare all candidates and evaluate the best one")
    parser.add_argument("--tune-episodes", type=int, default=3)
    parser.add_argument("--tune-seed", type=int, default=9000)
    parser.add_argument("--candidates-out", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--slope", type=float, default=0.0)
    parser.add_argument("--video-out", type=Path, default=None)
    parser.add_argument("--video-seconds", type=float, default=10.0)
    parser.add_argument("--video-seed", type=int, default=100)
    args = parser.parse_args()
    if args.episodes < 1 or args.tune_episodes < 1 or args.video_seconds <= 0:
        parser.error("Episode counts and video duration must be positive")

    candidate = args.candidate
    summary_path = args.summary or args.out.with_name(args.out.stem + "-summary.json")
    trace_path = args.out.with_name(args.out.stem + "-startup.json")
    candidates_out = args.candidates_out or args.out.with_name("E0-candidates.csv")
    outputs = [args.out, summary_path, trace_path, args.video_out]
    if args.tune or candidate == "auto":
        outputs.append(candidates_out)
    for path in outputs:
        if path and path.exists():
            parser.error(f"Output already exists: {path}. Choose a new path.")
    if args.tune or candidate == "auto":
        candidate_rows, best = tune_candidates(args.tune_episodes, args.tune_seed, args.slope)
        write_candidates(candidate_rows, candidates_out)
        candidate = best
        print(f"Best CPG candidate: {candidate} (saved comparison to {candidates_out.resolve()})")

    params = CANDIDATES[candidate]
    traces = []
    rows, summary = evaluate_cpg(params, args.episodes, args.seed, args.slope, traces)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(json.dumps(traces, indent=2), encoding="utf-8")
    write_evaluation(rows, summary, args.out, summary_path, candidate, params,
                     args.episodes, args.seed, args.slope)
    print(json.dumps({"candidate": candidate, **params.to_dict(), "metrics": summary}, indent=2))
    print(f"Saved E0 evaluation to {args.out.resolve()}")
    print(f"Saved E0 summary to {summary_path.resolve()}")

    if args.video_out:
        # Import lazily so the normal evaluation does not import torch.
        from record import record_policy
        settings = {"slope_deg": float(args.slope), "flat_probability": 0.0, "randomize": True}
        out = record_policy(CPGPolicy(params), settings, args.video_seconds,
                            args.video_seed, args.video_out)
        print(f"Saved E0 video to {out.resolve()}")


if __name__ == "__main__":
    main()
