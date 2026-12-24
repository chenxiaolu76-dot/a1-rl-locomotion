"""Interactive PyBullet viewer for the archived A1 experiments. No recording."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "a1-rl"))
MODELS = {
    "course": "E4-course-41406-slope5-s0",
    "flat": "E1-flat-cpg-800k-v2-s0",
}


def prepare(key):
    run = HERE.parent / "a1-rl" / "runs" / MODELS[key]
    model = run / "model.zip"
    expected = json.loads((run / "completed.json").read_text(encoding="utf-8"))["model_sha256"]
    if sha256(model.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Invalid checkpoint: {model}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["course", "flat", "cpg"], nargs="?", default="course")
    parser.add_argument("--slope", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--prepare", action="store_true", help="Only verify the local models")
    args = parser.parse_args()
    if args.prepare:
        for key in MODELS:
            print(prepare(key))
        return

    import pybullet as p
    import torch
    from stable_baselines3 import PPO
    from a1_env import A1Env, CONTROL_DT
    from evaluate import load_settings

    torch.set_num_threads(1)
    slope = args.slope if args.slope is not None else (5 if args.scene == "course" else 0)
    seed = args.seed if args.seed is not None else (524 if args.scene == "course" else 100)
    if args.scene == "cpg":
        from baselines.cpg import CPGPolicy, CANDIDATES
        model = CPGPolicy(CANDIDATES["tracking"])
        settings = dict(slope_deg=slope, flat_probability=0, randomize=True)
    else:
        path = prepare(args.scene)
        settings = load_settings(path, slope)
        model = PPO.load(path, device="cpu")
    env = A1Env(**dict(settings, render_mode="human"))
    cid = env.client
    try:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
        theta = math.radians(slope)
        for meter in range(-1, 14):
            x, z = meter*math.cos(theta), meter*math.sin(theta)+.004
            p.addUserDebugLine([x,-9,z], [x,9,z], [.52,.58,.62], 1, physicsClientId=cid)

        def camera():
            pos, _ = p.getBasePositionAndOrientation(env.robot.body, physicsClientId=cid)
            p.resetDebugVisualizerCamera(1.65, 23, -14, [pos[0],pos[1],pos[2]], physicsClientId=cid)

        def restart():
            if args.scene == "cpg":
                model.reset()
            obs, _ = env.reset(seed=seed)
            camera()
            return obs

        obs = restart()
        paused, done = True, False
        print(f"{args.scene} | {slope:g} deg | seed {seed} | SPACE play/pause | R restart | Q quit", flush=True)
        while p.isConnected(physicsClientId=cid):
            t = time.perf_counter()
            keys = p.getKeyboardEvents(physicsClientId=cid)
            def pressed(letter):
                return keys.get(ord(letter), 0) & p.KEY_WAS_TRIGGERED
            if pressed("q"):
                break
            if pressed("r") or (done and pressed(" ")):
                obs = restart()
                paused, done = False, False
            elif pressed(" "):
                paused = not paused
            if not paused:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, ended, truncated, info = env.step(action)
                camera()
                if ended or truncated:
                    done = paused = True
                    print(f"{env.steps*CONTROL_DT:.2f} s | {info['progress']:.3f} m | fell={info['fell']}", flush=True)
            time.sleep(max(0, CONTROL_DT - (time.perf_counter()-t)))
    except p.error:
        if p.isConnected(physicsClientId=cid):
            raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
