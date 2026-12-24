"""Training configuration and checkpoint metadata, without starting a simulator."""
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from rewards import resolve_schedule


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counters(step, start, course):
    if step < start or (course is not None and not 0 <= course <= start):
        raise ValueError("Invalid global, run or curriculum starting step")
    return {"global": step, "run": step - start,
            "curriculum": None if course is None else step - course}


def read_parent(path, env, overrides):
    """Read SB3's JSON header before loading any serialized model objects."""
    path = Path(path)
    cfg = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    completed = path.parent / "completed.json"
    if path.name == "model.zip" and completed.exists():
        expected = json.loads(completed.read_text(encoding="utf-8"))["model_sha256"]
        if digest(path) != expected:
            raise ValueError("Parent model does not match completed.json")
    with ZipFile(path) as checkpoint:
        data = json.loads(checkpoint.read("data"))
    for name, size in (("observation_space", 45), ("action_space", 12)):
        if data[name]["_shape"] != [size]:
            raise ValueError(f"Incompatible parent {name}")
    previous = cfg["env"]
    if previous.get("cpg_residual", False) != env["cpg_residual"]:
        raise ValueError("Parent cpg_residual differs from requested action mode")
    if env["cpg_residual"]:
        for key, default in (("cpg_candidate", "tracking"), ("cpg_residual_scale", 0.25)):
            if previous.get(key, default) != env[key]:
                raise ValueError(f"Parent {key} differs from requested action mode")
    ppo = {k: data[k] for k in ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda",
                               "ent_coef", "policy_kwargs", "vf_coef", "max_grad_norm",
                               "normalize_advantage", "target_kl")}
    ppo["clip_range"] = cfg["ppo"]["clip_range"]
    ppo["learning_rate"] = overrides.get("learning_rate", 1e-4)
    for key, value in overrides.items():
        if key == "policy_kwargs":
            for field, expected in value.items():
                if ppo[key].get(field) != expected:
                    raise ValueError(f"Cannot change policy_kwargs.{field} on resume")
        elif ppo.get(key) != value:
            raise ValueError(f"Cannot change PPO {key} on resume")
    return ppo, data["num_timesteps"], cfg.get("course_start_steps")


def prepare_training(args, loaded, root):
    disabled = set(args.disabled_rewards or [])
    if args.no_smooth:
        disabled.add("smooth")
    if args.no_energy:
        disabled.add("energy")
    if disabled - {"smooth", "energy"}:
        raise ValueError("Unknown disabled_rewards")
    spec = resolve_schedule(loaded.get("reward_schedule"), smoke=args.smoke,
                            hard_switch=args.hard_switch, disabled=disabled)
    env = dict(slope_deg=args.slope, flat_probability=args.flat_prob, reward_schedule=spec,
               hard_switch=args.hard_switch, disabled_rewards=sorted(disabled),
               cpg_residual=args.cpg_residual, cpg_candidate=args.cpg_candidate,
               cpg_residual_scale=args.cpg_residual_scale)
    overrides = loaded.get("ppo", {})
    if not isinstance(overrides, dict) or not isinstance(overrides.get("policy_kwargs", {}), dict):
        raise ValueError("ppo and ppo.policy_kwargs must be objects")
    ppo = dict(learning_rate=3e-4, n_steps=128 if args.smoke else 2048,
               batch_size=64 if args.smoke else 256, n_epochs=2 if args.smoke else 10,
               gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
               vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True, target_kl=None,
               policy_kwargs={"net_arch": [256, 256], "log_std_init": -0.7})
    unknown = overrides.keys() - ppo.keys()
    if unknown:
        raise ValueError(f"Unknown PPO settings: {sorted(unknown)}")
    start, course, parent = 0, None, None
    if args.resume:
        ppo, start, course = read_parent(args.resume, env, overrides)
        path = Path(args.resume).resolve()
        parent = {"path": path.relative_to(root).as_posix() if path.is_relative_to(root)
                  else str(path), "sha256": digest(path)}
    else:
        ppo["policy_kwargs"].update(overrides.get("policy_kwargs", {}))
        ppo.update({k: v for k, v in overrides.items() if k != "policy_kwargs"})
    if course is None and (args.slope or spec.get("clock") == "curriculum"):
        course = start
    clocks = counters(start, start, course)
    for field in ("n_steps", "batch_size", "n_epochs"):
        if type(ppo[field]) is not int or ppo[field] <= 0:
            raise ValueError(f"Invalid ppo.{field}")
    for field in ("learning_rate", "clip_range"):
        if not math.isfinite(ppo[field]) or ppo[field] <= 0:
            raise ValueError(f"Invalid ppo.{field}")
    batch = args.n_envs * ppo["n_steps"]
    if ppo["normalize_advantage"] and min(ppo["batch_size"], batch) < 2:
        raise ValueError("PPO needs at least two samples to normalize advantages")
    planned = math.ceil(args.steps / batch) * batch
    interval = 64 if args.smoke else 1024
    if loaded.get("require_full_schedule"):
        if spec["mode"] != "staged" or not args.no_early_stop or args.resume:
            raise ValueError("Full ablation runs require staged rewards, no resume and no early stop")
        end = spec["stage_c"] + (0 if args.hard_switch else spec["ramp"])
        stride = math.ceil(interval / args.n_envs) * args.n_envs
        if math.ceil(end / stride) * stride > planned - batch:
            raise ValueError("Budget must include a full rollout after the final reward transition")
    return dict(env=env, ppo=dict(ppo, start_steps=start), parent=parent,
                course_start_steps=course, initial_counters=clocks,
                schedule_interval=interval, rollout_size=batch, planned_steps=planned,
                early_stop=not (args.no_early_stop or args.smoke or args.slope))
