"""Run the E0-E5 experiment commands for this project.

The script only orchestrates the existing command-line entry points.  Use
``--dry-run`` to inspect the exact commands without starting any training.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

from experiment import digest

ROOT = Path(__file__).resolve().parent
V2 = ("flat-v2", "e1-v2", "e2-v2", "diagnose-v2", "e3-v2", "e4-v2", "e5-v2")
FLAT_GROUPS = ("e1_flat", "e2_no_smooth", "e2_no_energy", "e2_hard_switch")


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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def launching(command, dry):
    print(subprocess.list2cmdline(command), flush=True)
    if not dry:
        subprocess.run(command, cwd=ROOT, check=True)


def check_groups():
    """Reject unpaired comparisons before spending a training budget."""
    def load(name):
        conf = read_json(ROOT / "configs" / f"{name}_v2.json")
        conf.pop("experiment")
        return conf

    base = load("e1_flat_cpg_800k")
    if (not base["no_early_stop"] or not base["require_full_schedule"]
            or any(base[flag] for flag in ("hard_switch", "no_smooth", "no_energy"))):
        raise ValueError("Expected a complete, non-early-stopping E1-800k baseline")
    for name in FLAT_GROUPS[1:]:
        flag = name[3:]
        if load(name + "_cpg_800k") != dict(base, **{flag: True}):
            raise ValueError(f"Unpaired flat configuration: {name}")
    mix = load("e5_with_flat_mix_fixed")
    if (mix["flat_prob"] != 0.5 or mix != load("e4_slope3_fixed")
            or load("e5_no_flat_mix_fixed") != dict(mix, flat_prob=0.0)):
        raise ValueError("E5 must match E4 slope3 except for flat_prob")
    for angle in (5, 8):
        if load(f"e4_slope{angle}_fixed") != dict(mix, slope=angle):
            raise ValueError(f"Unexpected settings for E4 {angle} degrees")


def trained(run, expected):
    if not run.exists():
        return False
    files = ("completed.json", "config.json", "model.zip", "weights.csv", "metrics.csv")
    if not all((run / name).is_file() and (run / name).stat().st_size for name in files):
        raise ValueError(f"Incomplete training, preserved without changes: {run}")
    actual = read_json(run / "config.json")
    for key in ("seed", "experiment", "requested_steps", "n_envs", "early_stop",
                "env", "ppo", "course_start_steps", "eval_every", "eval_episodes", "source_sha256"):
        if actual.get(key) != expected[key]:
            raise ValueError(f"Config mismatch ({key}): {run}")
    if (actual.get("parent") or {}).get("sha256") != (expected["parent"] or {}).get("sha256"):
        raise ValueError(f"Different parent checkpoint: {run}")
    result = read_json(run / "completed.json")
    if (result["model_sha256"] != digest(run / "model.zip")
            or result["run"] != expected["planned_steps"]):
        raise ValueError(f"Model or actual training budget differs: {run}")
    return True


def complete_episodes(path, opts, angle):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return len(rows) == opts.episodes and all(
        int(row["seed"]) == opts.eval_seed + i and float(row["slope_deg"]) == angle
        for i, row in enumerate(rows))


def train_group(name, run, seed, dry, parent=None):
    cfg = ROOT / "configs" / f"{name}_v2.json"
    command = _cmd("train.py", "--config", cfg, "--seed", seed, "--run-dir", run)
    if parent:
        command += ["--resume", str(parent)]
    # A parent scheduled earlier in this preview may not exist yet.
    if not dry or run.exists() or not parent or parent.is_file():
        from train import resolve_training
        _, _, expected = resolve_training(command[2:])
        if dry:
            print(f"Budget {expected['requested_steps']}, projected {expected['planned_steps']}, "
                  f"early_stop={expected['early_stop']}, env={expected['env']}, "
                  f"ppo={expected['ppo']}, parent={expected['parent']}")
        if trained(run, expected):
            print("Skip verified training", run)
            return run / "model.zip"
    else:
        print(f"Pending parent {parent}, verify after previous stage: {read_json(cfg)}")
    launching(command, dry)
    return run / "model.zip"


def eval_group(model, angle, out, opts):
    if out.exists() and any(out.iterdir()):
        from evaluate import load_settings
        expected = dict(model_sha256=digest(model), seed=opts.eval_seed, episodes=opts.episodes,
                        settings=load_settings(model, angle), scale_override=None)
        files = ("summary.json", "episodes.csv", "startup.json", "evaluation.json")
        if (not all((out / name).is_file() and (out / name).stat().st_size for name in files)
                or read_json(out / "evaluation.json") != expected
                or not complete_episodes(out / "episodes.csv", opts, angle)
                or read_json(out / "summary.json")["success"]["n"] != opts.episodes):
            raise ValueError(f"Partial or incompatible evaluation, preserved: {out}")
        print("Skip verified evaluation", out)
    else:
        launching(_cmd("evaluate.py", "--model", model, "--slope", angle,
                       "--episodes", opts.episodes, "--seed", opts.eval_seed, "--out", out),
                  opts.dry_run)
    return out / "summary.json"


def run_v2(opts):
    check_groups()
    suite, dry = opts.suite, opts.dry_run
    results = {}
    label = f"seed{opts.eval_seed}-n{opts.episodes}"
    for seed in opts.seeds:
        origin = opts.parent or ROOT / "runs" / f"E1-flat-cpg-s{seed}" / "model.zip"
        if suite in ("e1-v2", "e2-v2", "flat-v2"):
            for name in FLAT_GROUPS:
                if (suite == "e1-v2" and name != "e1_flat") or (suite == "e2-v2" and name == "e1_flat"):
                    continue
                key = name.replace("_", "-").replace("e", "E", 1) + "-cpg-800k-v2"
                run = ROOT / "runs" / f"{key}-s{seed}"
                model = train_group(name + "_cpg_800k", run, seed, dry)
                path = eval_group(model, 0, run / f"eval-flat-{label}", opts)
                results.setdefault(key, {})[seed] = path
            continue

        if not origin.is_file() or not (origin.parent / "config.json").is_file():
            raise ValueError(f"Missing flat checkpoint or config: {origin}. Use --parent explicitly.")
        if suite in ("diagnose-v2", "e3-v2"):
            for angle in opts.angles or (0, 1, 2, 3, 5, 8):
                if suite == "diagnose-v2" and seed == opts.seeds[0]:
                    out = ROOT / "reports" / f"E0-v2-slope{angle}-{label}.csv"
                    meta = out.with_name(out.stem + "-summary.json")
                    trace = out.with_name(out.stem + "-startup.json")
                    if out.exists() or meta.exists() or trace.exists():
                        if not all(x.is_file() and x.stat().st_size for x in (out, meta, trace)):
                            raise ValueError(f"Incomplete CPG evaluation: {out}")
                        cpg = read_json(meta)
                        if (not complete_episodes(out, opts, angle)
                                or cpg["candidate"] != "tracking" or cpg["seed"] != opts.eval_seed
                                or cpg["episodes"] != opts.episodes or cpg["slope_deg"] != angle):
                            raise ValueError(f"Conflicting baseline: {out}")
                        print("Skip CPG", out)
                    else:
                        launching(_cmd("baselines/cpg.py", "--eval", "--candidate", "tracking",
                                       "--episodes", opts.episodes, "--seed", opts.eval_seed,
                                       "--slope", angle, "--out", out), dry)
                key = f"E3-v2-slope{angle}"
                out = ROOT / "reports" / f"{key}-s{seed}-{label}"
                results.setdefault(key, {})[seed] = eval_group(origin, angle, out, opts)
            continue

        previous = origin
        stages = [("e4_slope3", 3)] if suite == "e5-v2" else [
            (f"e4_slope{a}", a) for a in (3, 5, 8) if a <= opts.through]
        if suite == "e5-v2":
            stages.append(("e5_no_flat_mix", 3))
        for name, angle in stages:
            mixed = name.startswith("e4")
            key = (f"E4-slope{angle}" if mixed else "E5-nomix") + "-fixed-v2"
            run = ROOT / "runs" / f"{key}-s{seed}"
            # E5 reuses the verified E4 mixed run. Both arms start from origin.
            previous = train_group(name + "_fixed", run, seed, dry,
                                   previous if mixed else origin)
            for test in ((0, 3, 5, 8) if angle == 8 else (0, angle)):
                path = eval_group(previous, test, run / f"eval-slope{test}-{label}", opts)
                results.setdefault(f"{key}-test{test}", {})[seed] = path
    if not dry:
        summary = aggregate(results)
        if suite == "e4-v2":
            label += f"-through{opts.through}"
        if suite in ("diagnose-v2", "e3-v2") and opts.angles:
            label += "-angles" + "-".join(map(str, opts.angles))
        out = ROOT / "reports" / f"{suite}-{label}-s{'-'.join(map(str, opts.seeds))}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and read_json(out) != summary:
            raise ValueError(f"Summary already exists with different data: {out}")
        if not out.exists():
            out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Summary", out)


def aggregate(results):
    summary = {}
    for group, paths in results.items():
        rows = {str(seed): read_json(path) for seed, path in paths.items()}
        stats = {}
        for key, metric in next(iter(rows.values())).items():
            if "mean" not in metric:
                continue
            per_seed = {seed: row[key]["mean"] for seed, row in rows.items()}
            values = [value for value in per_seed.values() if value is not None]
            stats[key] = dict(per_seed=per_seed, n=len(values),
                              mean=statistics.mean(values) if values else None,
                              std=statistics.stdev(values) if len(values) > 1 else None)
        summary[group] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run E0-E5 experiments")
    parser.add_argument("--suite", choices=("e0", "e1", "e2", "e3", "e4", "e5", "all", *V2), default="all")
    parser.add_argument("--parent", type=Path, help="Explicit shared transfer checkpoint for v2")
    parser.add_argument("--through", type=int, choices=(3, 5, 8))
    parser.add_argument("--angles", nargs="+", type=int, choices=(0, 1, 2, 3, 5, 8))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.through is not None and args.suite != "e4-v2":
        parser.error("--through is only valid with e4-v2")
    args.through = args.through or 3
    if args.angles and args.suite not in ("diagnose-v2", "e3-v2"):
        parser.error("--angles is only valid for slope evaluations")
    if args.parent and args.suite not in ("e3-v2", "e4-v2", "e5-v2", "diagnose-v2"):
        parser.error("--parent is only valid for v2 transfer experiments")
    if args.suite in V2:
        if args.parent:
            args.parent = args.parent.resolve()
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("Duplicate training seeds")
        if args.parent and len(args.seeds) > 1 and args.suite in ("e3-v2", "diagnose-v2"):
            parser.error("A shared parent needs only one zero-shot evaluation per terrain")
        try:
            run_v2(args)
        except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        return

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
