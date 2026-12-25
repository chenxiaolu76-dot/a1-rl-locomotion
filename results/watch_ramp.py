"""Replay a frozen A1 policy across a level approach, ramp and upper deck."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from hashlib import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "a1-rl"))

import pybullet as p
import torch
from stable_baselines3 import PPO
from a1_env import A1Env, CONTROL_DT
from evaluate import load_settings

RUNS = {"stage1": "E4-course-41406-slope4.5-s0", "stage2": "E4-course-41406-slope5-s0"}
START, TOP, GOAL, LIMIT = 2., 6., 8., 24.


def checkpoint(key):
    run = RUNS[key]
    model = ROOT / "a1-rl" / "runs" / run / "model.zip"
    expected = json.loads(model.with_name("completed.json").read_text(encoding="utf-8"))
    if sha256(model.read_bytes()).hexdigest() != expected["model_sha256"]:
        raise ValueError(f"Checksum mismatch: {model}")
    return model


def surface(x, angle):
    return max(0., min(x, TOP) - START) * math.tan(angle)


def build_track(env, angle):
    """All three boxes are a single static body for non-foot contact checks."""
    cid = env.client
    p.removeBody(env.ground, physicsClientId=cid)
    extents, centers, orns = [], [], []
    for lo, hi, pitch in [(-4, START, 0), (START, TOP, angle), (TOP, 13, 0)]:
        mid = (lo+hi)/2
        extents.append([(hi-lo)/2/math.cos(pitch), 8, .05])
        centers.append([mid+.05*math.sin(pitch), 0, surface(mid, angle)+.05-.05*math.cos(pitch)])
        orns.append(p.getQuaternionFromEuler([0, -pitch, 0]))
    args = dict(shapeTypes=[p.GEOM_BOX]*3, halfExtents=extents, physicsClientId=cid)
    collision = p.createCollisionShapeArray(**args, collisionFramePositions=centers,
                                           collisionFrameOrientations=orns)
    visual = p.createVisualShapeArray(**args, visualFramePositions=centers, visualFrameOrientations=orns,
                                     rgbaColors=[[.69,.75,.81,1],[.35,.57,.67,1],[.59,.77,.73,1]])
    env.ground = p.createMultiBody(0, collision, visual, [0,0,-.05], physicsClientId=cid)
    p.changeDynamics(env.ground, -1, lateralFriction=.7, restitution=0, physicsClientId=cid)
    for x in [0,1.98,2.02,4,5.98,6.02,8]:
        hit = p.rayTest([x,2,2], [x,2,-1], physicsClientId=cid)[0]
        if hit[0] != env.ground or abs(hit[3][2]-surface(x,angle))>.001:
            raise RuntimeError(f"Unexpected surface at {x}: {hit}")


def trial(env, model, angle, seed, view=None):
    obs, _ = env.reset(seed=seed)
    peak = total = 0.
    if view:
        view(env, None)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        # Reuse the original controller, physics and observations. The stock
        # single-plane reward, height and 20 s flat timeout do not apply here.
        obs, _, _, _, info = env.step(action)
        x = env.start_x + info["progress"]
        pos, _ = p.getBasePositionAndOrientation(env.robot.body, physicsClientId=env.client)
        h = (pos[2]-surface(x,angle)) * (math.cos(angle) if START < x < TOP else 1)
        t = env.steps*CONTROL_DT
        total += info["lateral_y"]**2
        peak = max(peak, abs(info["lateral_y"]))
        if view:
            view(env, info)
        if h < .16 or info["excessive_tilt"] or info["nonfoot_contact"]:
            result = "fall"
        elif x >= GOAL:
            result = "success"
        elif t >= LIMIT:
            result = "timeout"
        else:
            continue
        return dict(seed=seed, outcome=result, seconds=round(t,2), x_m=round(x,5),
                    lateral_rms_m=round(math.sqrt(total/env.steps),5), max_lateral_m=round(peak,5),
                    contact=",".join(info["contact_links"]))


def markings(env, angle):
    """Cosmetic geometry only. No extra collision shapes or guide rails."""
    shapes, sizes, centers, rotations, colors = [], [], [], [], []
    white, navy, amber = [.96,.98,1,1], [.08,.17,.25,1], [1,.56,.08,1]

    def box(x, y, z, length, width, height, color, pitch=0):
        shapes.append(p.GEOM_BOX)
        sizes.append([length/2, width/2, height/2])
        centers.append([x,y,z])
        rotations.append(p.getQuaternionFromEuler([0,-pitch,0]))
        colors.append(color)

    def flush():
        shape = p.createVisualShapeArray(shapeTypes=shapes, halfExtents=sizes, rgbaColors=colors,
                                         visualFramePositions=centers, visualFrameOrientations=rotations,
                                         physicsClientId=env.client)
        p.createMultiBody(0, -1, shape, physicsClientId=env.client)
        for items in (shapes,sizes,centers,rotations,colors):
            items.clear()

    for x in range(-1,11):
        pitch = angle if START < x < TOP else 0
        z = surface(x,angle)
        for sign in (-1,1):
            box(x,sign*1.18,z+.005,.036,.23,.008,navy,pitch)
        if x in (START, TOP, GOAL):
            box(x,0,z+.006,.052,2.18,.007,amber if x != GOAL else white)
        if x in (0,START,TOP,GOAL):
            box(x,1.30,z+.22,.045,.045,.44,navy)
            box(x,1.30,z+.43,.085,.085,.095,amber)
        if x < 10:
            a = angle if START <= x < TOP else 0
            m = x+.5
            for sign in (-1,1):
                box(m,sign*1.05,surface(m,angle)+.003,1/math.cos(a),.035,.005,white,a)
            box(m,0,surface(m,angle)+.003,.30,.022,.005,white,a)
        flush()


def camera_pose(env, angle, mode):
    x,y,_ = p.getBasePositionAndOrientation(env.robot.body, physicsClientId=env.client)[0]
    z = surface(x,angle)
    if mode == 1:
        return 5.8, 0, -11, [4,0,surface(4,angle)+.16]
    if mode == 2:
        return 1.7, 32, -17, [x+.15,y,z+.24]
    return 2.45, 8, -12, [x+.42,y,z+.22]


class Restart(Exception):
    pass


def show(env, model, angle, seed):
    cid = env.client
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=cid)
    markings(env, angle)
    print("Space: play/pause   C: camera   R: restart   Q: quit", flush=True)
    mode, paused, deadline = 0, True, time.perf_counter()

    def view(env, info, finished=False):
        nonlocal mode, paused, deadline
        p.resetDebugVisualizerCamera(*camera_pose(env,angle,mode), physicsClientId=cid)
        if finished:
            paused = True
        while p.isConnected(physicsClientId=cid):
            keys = p.getKeyboardEvents(physicsClientId=cid)
            def hit(k):
                return keys.get(ord(k),0) & p.KEY_WAS_TRIGGERED
            if hit("q"):
                raise SystemExit
            if hit("c"):
                mode = (mode+1)%3
                p.resetDebugVisualizerCamera(*camera_pose(env,angle,mode), physicsClientId=cid)
            if hit("r") or (finished and hit(" ")):
                paused = False
                raise Restart
            if hit(" "):
                paused = not paused
            now = time.perf_counter()
            if not paused:
                deadline = max(deadline+CONTROL_DT,now)
                time.sleep(max(0,deadline-now))
                return
            time.sleep(.02)
        raise SystemExit

    while p.isConnected(physicsClientId=cid):
        try:
            print(trial(env,model,angle,seed,view), flush=True)
            view(env,None,True)
        except Restart:
            continue
        except p.error:
            if p.isConnected(physicsClientId=cid):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RUNS, default="stage1")
    parser.add_argument("--angle", type=float, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--check", type=int, metavar="EPISODES")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 600 if args.check else 607
    if not 0 <= args.angle <= 10 or (args.check is not None and args.check < 1):
        parser.error("angle must be 0..10 and episodes must be positive")
    torch.set_num_threads(1)
    path = checkpoint(args.model)
    model = PPO.load(path, device="cpu")
    angle = math.radians(args.angle)
    env = A1Env(**load_settings(path, 0), render_mode=None if args.check else "human")
    try:
        build_track(env, angle)
        if args.check:
            rows = []
            for seed in range(args.seed,args.seed+args.check):
                row = dict(model=args.model, slope_deg=args.angle, **trial(env,model,angle,seed))
                print(row, flush=True)
                rows.append(row)
            if args.csv:
                with args.csv.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
        else:
            show(env, model, angle, args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
