"""Plot a training run's rollout metrics without opening a GUI."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    with (args.run_dir / "metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No rollout metrics found")
    steps = [int(r["steps"]) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    reward_keys = [k for k in rows[0] if k.startswith("reward_")]
    axes[0].plot(steps, [sum(float(r[k]) for k in reward_keys) for r in rows])
    axes[0].set_ylabel("Mean reward / step")
    axes[1].plot(steps, [float(r["mean_forward_speed"]) for r in rows])
    axes[1].set_ylabel("Forward speed (m/s)")
    axes[2].plot(steps, [float(r["hard_limit_fraction"]) for r in rows])
    axes[2].set_ylabel("Torque limit fraction")
    axes[2].set_xlabel("Environment steps")
    log = args.run_dir / "weights.csv"
    if log.is_file():
        with log.open(encoding="utf-8", newline="") as f:
            weights = list(csv.DictReader(f))
        # A change is plotted at the first logged update, not the nominal boundary.
        for stage, color in (("B", "tab:orange"), ("C", "tab:green")):
            if not weights:
                break
            change = next((int(r["steps"]) for prev, r in zip(weights, weights[1:])
                           if r.get("stage") == stage and prev.get("stage") != stage), None)
            if change is not None:
                for ax in axes:
                    ax.axvline(change, ls="--", color=color, lw=1)
                axes[0].text(change, 0.95, " " + stage, transform=axes[0].get_xaxis_transform(),
                             color=color, va="top")
    for ax in axes:
        ax.grid(alpha=0.3)
    out = args.run_dir / "training_metrics.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
