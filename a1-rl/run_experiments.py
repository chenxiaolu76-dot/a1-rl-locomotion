"""Run the E0-E5 experiment commands for this project.

The script only orchestrates the existing command-line entry points.  Use
``--dry-run`` to inspect the exact commands without starting any training.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _cmd(*parts):
    return [sys.executable, *map(str, parts)]


def experiment_commands(suite, seed, episodes, eval_seed):
    e1_model = ROOT / "runs" / f"E1-flat-cpg-s{seed}" / "model.zip"
    e1_dir = ROOT / "runs" / f"E1-flat-cpg-s{seed}"
    commands = []

    def add_eval(model, slope=None, out=None):
        cmd = _cmd("evaluate.py", "--model", model, "--episodes", episodes, "--seed", eval_seed)
        if slope is not None:
            cmd += ["--slope", str(slope)]
        if out is not None:
            cmd += ["--out", str(out)]
        commands.append(cmd)

    if suite in ("e0", "all"):
        commands.append(_cmd(
            "baselines/cpg.py", "--eval", "--episodes", episodes, "--seed", eval_seed,
            "--out", ROOT / "reports" / "E0-eval.csv",
            "--video-out", ROOT / "reports" / "vid_E0_flat.mp4",
        ))

    if suite in ("e1", "all"):
        commands.append(_cmd(
            "train.py", "--config", "configs/e1_flat_cpg.json", "--seed", seed,
            "--run-dir", e1_dir,
        ))
        add_eval(e1_model)

    if suite in ("e2", "all"):
        for name in ("no_smooth", "no_energy", "hard_switch"):
            run_dir = ROOT / "runs" / f"E2-{name.replace('_', '-')}-s{seed}"
            commands.append(_cmd(
                "train.py", "--config", f"configs/e2_{name}.json", "--seed", seed,
                "--run-dir", run_dir,
            ))
            add_eval(run_dir / "model.zip", slope=0, out=run_dir / "eval-flat-seed100")

    if suite in ("e3", "all"):
        # Zero-shot transfer of the flat policy to slopes.  These commands
        # reuse the E1 checkpoint and require E1 to have finished first.
        add_eval(e1_model, slope=5, out=e1_dir / "eval-zero-shot-slope5-seed100")
        add_eval(e1_model, slope=8, out=e1_dir / "eval-zero-shot-slope8-seed100")

    if suite in ("e4", "all"):
        previous = e1_model
        for angle, config in ((3, "configs/e4_slope3.json"),
                              (5, "configs/e4_slope5.json"),
                              (8, "configs/e4_slope8.json")):
            run_dir = ROOT / "runs" / f"E4-slope{angle}-s{seed}"
            commands.append(_cmd(
                "train.py", "--config", config, "--resume", previous, "--seed", seed,
                "--run-dir", run_dir,
            ))
            previous = run_dir / "model.zip"
        add_eval(previous, slope=8)
        add_eval(previous, slope=0, out=ROOT / "runs" / f"E4-slope8-s{seed}" / "eval-flat-seed100")

    if suite in ("e5", "all"):
        mix_dir = ROOT / "runs" / f"E5-mix-s{seed}"
        no_mix_dir = ROOT / "runs" / f"E5-nomix-s{seed}"
        commands.append(_cmd(
            "train.py", "--config", "configs/e5_with_flat_mix.json", "--resume", e1_model,
            "--seed", seed, "--run-dir", mix_dir,
        ))
        commands.append(_cmd(
            "train.py", "--config", "configs/e5_no_flat_mix.json", "--resume", e1_model,
            "--seed", seed, "--run-dir", no_mix_dir,
        ))
        # Compare retaining vs forgetting the flat-ground task after transfer.
        add_eval(mix_dir / "model.zip", slope=0, out=mix_dir / "eval-flat-seed100")
        add_eval(no_mix_dir / "model.zip", slope=0, out=no_mix_dir / "eval-flat-seed100")
        add_eval(mix_dir / "model.zip", slope=3, out=mix_dir / "eval-slope3-seed100")
        add_eval(no_mix_dir / "model.zip", slope=3, out=no_mix_dir / "eval-slope3-seed100")

    return commands


def main():
    parser = argparse.ArgumentParser(description="Run E0-E5 experiments")
    parser.add_argument("--suite", choices=("e0", "e1", "e2", "e3", "e4", "e5", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    failed = False
    for seed in args.seeds:
        for command in experiment_commands(args.suite, seed, args.episodes, args.eval_seed):
            print(" ".join(command), flush=True)
            if args.dry_run:
                continue
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode != 0:
                print(f"Command failed with exit code {result.returncode}", flush=True)
                failed = True
                break
        if failed:
            break
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
