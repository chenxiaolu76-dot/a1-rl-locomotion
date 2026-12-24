"""Train PPO on A1 flat ground or fine-tune on a requested slope."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time

import gymnasium
import numpy as np
import pybullet as p
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from a1_env import A1Env

ROOT = Path(__file__).resolve().parent
FULL_SCHEDULE = (800_000, 2_500_000, 100_000)
SMOKE_SCHEDULE = (800, 2500, 400)


def source_hashes():
    names = ("a1_robot.py", "a1_env.py", "terrain.py", "rewards.py", "cpg_core.py",
             "train.py", "evaluate.py", "assets/a1.urdf")
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def build_env(settings):
    return Monitor(A1Env(**settings))


class TrainingLog(BaseCallback):
    def __init__(self, run_dir, settings, seed, eval_interval=0, eval_episodes=5,
                 early_stop=False, schedule_interval=1024, checkpoint_interval=200_000):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.interval = schedule_interval
        self.checkpoint_interval = checkpoint_interval
        self.next_update = 0
        self.next_checkpoint = 0
        self.samples = []
        self.episodes = []
        self.terms = {}
        self.settings = settings
        self.seed = seed
        self.eval_interval = eval_interval
        self.eval_episodes = eval_episodes
        self.early_stop = early_stop
        self.next_eval = 0
        self.stable_evaluations = 0

    def _on_training_start(self):
        self.training_env.env_method("set_training_step", self.num_timesteps)
        self.next_update = self.num_timesteps + self.interval
        self.next_checkpoint = (self.num_timesteps // self.checkpoint_interval + 1) * self.checkpoint_interval
        if self.eval_interval:
            self.next_eval = (self.num_timesteps // self.eval_interval + 1) * self.eval_interval

    def _on_step(self):
        if self.num_timesteps >= self.next_update:
            self.training_env.env_method("set_training_step", self.num_timesteps)
            self.next_update = self.num_timesteps + self.interval
        if self.num_timesteps >= self.next_checkpoint:
            self.model.save(self.run_dir / f"model_{self.num_timesteps}")
            self.next_checkpoint += self.checkpoint_interval
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            self.samples.append((info["forward_speed"], info["hard_limit_fraction"]))
            for name, value in info["reward_terms"].items():
                self.terms[name] = self.terms.get(name, 0.0) + value
            if done:
                self.episodes.append(float(info["is_success"]))
        if self.eval_interval and self.num_timesteps >= self.next_eval:
            from evaluate import evaluate_policy, summarize
            settings = dict(self.settings, flat_probability=0.0, randomize=True)
            start = time.perf_counter()
            rows = evaluate_policy(self.model, settings, self.eval_episodes, 10_000 + self.seed * 100)
            stats = summarize(rows)
            accuracy = stats["speed_accuracy"]["mean"]
            success = stats["success"]["mean"]
            result = {"steps": self.num_timesteps, "slope_deg": settings["slope_deg"],
                      "speed_accuracy": accuracy, "success_rate": success,
                      "wall_seconds": time.perf_counter() - start}
            path = self.run_dir / "validation.csv"
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(result))
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(result)
            stable = accuracy is not None and accuracy >= 0.8 and success >= 0.8
            self.stable_evaluations = self.stable_evaluations + 1 if stable else 0
            self.next_eval = (self.num_timesteps // self.eval_interval + 1) * self.eval_interval
            print(f"Validation at {self.num_timesteps}: accuracy={accuracy}, success={success}")
            if self.early_stop and self.stable_evaluations >= 3:
                print("Stopping after three consecutive stable validations.")
                return False
        return True

    def _on_rollout_end(self):
        if not self.samples:
            return
        n = len(self.samples)
        row = {"steps": self.num_timesteps,
               "mean_forward_speed": sum(s[0] for s in self.samples) / n,
               "hard_limit_fraction": sum(s[1] for s in self.samples) / n,
               "episode_success_rate": sum(self.episodes) / len(self.episodes) if self.episodes else ""}
        row.update({"reward_" + key: value / n for key, value in self.terms.items()})
        path = self.run_dir / "metrics.csv"
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        self.samples.clear()
        self.episodes.clear()
        self.terms.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, help="Optional JSON experiment config; CLI flags override it")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved config and exit without training")
    parser.add_argument("--smoke", action="store_true", help="Short integration test with compressed reward schedule")
    parser.add_argument("--steps", type=int, help="Additional environment steps")
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slope", type=float, default=0)
    parser.add_argument("--flat-prob", type=float, default=0.5)
    parser.add_argument("--resume", type=Path, help="Fine-tune an existing PPO checkpoint")
    parser.add_argument("--run-dir", type=Path, help="New output directory; must not already exist")
    parser.add_argument("--eval-every", type=int, help="Validation interval in steps, 0 disables")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--hard-switch", action="store_true", help="Use hard stage switches instead of linear ramps")
    parser.add_argument("--no-smooth", action="store_true", help="Disable the smoothness reward term (E2)")
    parser.add_argument("--no-energy", action="store_true", help="Disable the energy reward term (E2)")
    parser.add_argument("--disable-reward", action="append", choices=("smooth", "energy"),
                        dest="disabled_rewards", default=None,
                        help="Disable a reward term; may be repeated (E2)")
    parser.add_argument("--cpg-residual", action="store_true",
                        help="Use the E0 CPG as a gait prior and let PPO learn a residual")
    parser.add_argument("--cpg-candidate", choices=("slow", "tracking", "fast"), default="tracking")
    parser.add_argument("--cpg-residual-scale", type=float, default=0.25)

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args()
    loaded = {}
    ppo_overrides = {}
    if known.config:
        loaded = json.loads(known.config.read_text(encoding="utf-8"))
        ppo_overrides = dict(loaded.get("ppo", {}))
        allowed = {action.dest for action in parser._actions} - {"config"}
        parser.set_defaults(**{key: value for key, value in loaded.items() if key in allowed})
    args = parser.parse_args()

    steps = args.steps if args.steps is not None else (4096 if args.smoke else 4_000_000)
    n_envs = args.n_envs if args.n_envs is not None else (1 if args.smoke else 8)
    if steps <= 0 or n_envs <= 0 or not -20 <= args.slope <= 20 or not 0 <= args.flat_prob <= 1:
        parser.error("Invalid steps, number of environments, slope or flat probability")
    if args.cpg_residual_scale < 0:
        parser.error("--cpg-residual-scale must be non-negative")
    if args.smoke and args.resume:
        parser.error("--smoke cannot be combined with --resume")
    eval_interval = args.eval_every if args.eval_every is not None else (0 if args.smoke else 50_000)
    if eval_interval < 0 or args.eval_episodes < 1:
        parser.error("Invalid validation interval or episode count")
    disabled_rewards = set(args.disabled_rewards or ())
    if args.no_smooth:
        disabled_rewards.add("smooth")
    if args.no_energy:
        disabled_rewards.add("energy")
    torch.set_num_threads(1)
    schedule = SMOKE_SCHEDULE if args.smoke else FULL_SCHEDULE
    settings = {"slope_deg": args.slope, "flat_probability": args.flat_prob,
                "schedule": list(schedule), "hard_switch": args.hard_switch,
                "disabled_rewards": sorted(disabled_rewards),
                "cpg_residual": args.cpg_residual,
                "cpg_candidate": args.cpg_candidate,
                "cpg_residual_scale": args.cpg_residual_scale}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = args.run_dir or ROOT / "runs" / f"{'smoke' if args.smoke else 'ppo'}-s{args.seed}-{stamp}"
    config = {"experiment": loaded.get("experiment"),
              "config_file": str(known.config.resolve()) if known.config else None,
              "run_dir": str(run_dir.resolve()),
              "seed": args.seed, "requested_steps": steps, "n_envs": n_envs,
              "smoke": args.smoke, "env": settings,
              "eval_every": eval_interval, "eval_episodes": args.eval_episodes,
              "reward_ablation": {"hard_switch": args.hard_switch,
                                  "disabled_rewards": sorted(disabled_rewards)},
              "source_sha256": source_hashes(),
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "gymnasium": gymnasium.__version__, "sb3": stable_baselines3.__version__,
                           "numpy": np.__version__, "pybullet_api": p.getAPIVersion()},
              "resume": str(args.resume.resolve()) if args.resume else None}
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    factories = [lambda: build_env(settings) for _ in range(n_envs)]
    vec = DummyVecEnv(factories) if n_envs == 1 else SubprocVecEnv(factories, start_method="spawn")
    try:
        vec.seed(args.seed)
        if args.resume:
            model = PPO.load(args.resume, env=vec, device="cpu")
            model.learning_rate = 1e-4
            model.lr_schedule = get_schedule_fn(1e-4)
            model.set_random_seed(args.seed)
        else:
            ppo_kwargs = {
                "learning_rate": 3e-4,
                "n_steps": 128 if args.smoke else 2048,
                "batch_size": 64 if args.smoke else 256,
                "n_epochs": 2 if args.smoke else 10,
                "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.005,
                "policy_kwargs": {"net_arch": [256, 256], "log_std_init": -0.7},
            }
            if ppo_overrides:
                policy_kwargs = dict(ppo_kwargs["policy_kwargs"])
                policy_kwargs.update(ppo_overrides.get("policy_kwargs", {}))
                ppo_kwargs.update({key: value for key, value in ppo_overrides.items()
                                   if key != "policy_kwargs"})
                ppo_kwargs["policy_kwargs"] = policy_kwargs
            model = PPO("MlpPolicy", vec, **ppo_kwargs,
                        tensorboard_log=str(run_dir / "tensorboard"), seed=args.seed,
                        device="cpu", verbose=0 if args.smoke else 1)
        # Loaded models retain their rollout settings and prior timestep count.
        model.tensorboard_log = str(run_dir / "tensorboard")
        config["ppo"] = {"n_steps": model.n_steps, "batch_size": model.batch_size,
                         "n_epochs": model.n_epochs, "learning_rate": model.learning_rate,
                         "gamma": model.gamma, "gae_lambda": model.gae_lambda,
                         "clip_range": 0.2, "ent_coef": model.ent_coef,
                         "start_steps": model.num_timesteps}
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        callback = TrainingLog(run_dir, settings, args.seed, eval_interval, args.eval_episodes,
                               early_stop=not (args.no_early_stop or args.smoke or args.slope),
                               schedule_interval=64 if args.smoke else 1024,
                               checkpoint_interval=2048 if args.smoke else 200_000)
        model.learn(total_timesteps=steps, callback=callback, reset_num_timesteps=False,
                    tb_log_name="ppo")
        model.save(run_dir / "model")
        print(f"Saved model and logs to {run_dir.resolve()}")
    finally:
        vec.close()


if __name__ == "__main__":
    main()
