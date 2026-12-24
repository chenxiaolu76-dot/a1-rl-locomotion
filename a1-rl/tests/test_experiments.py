import csv
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from a1_env import A1Env
from a1_robot import Q_STAND
from baselines.cpg import CANDIDATES, CPGPolicy
from evaluate import evaluate_policy, load_settings, mean_change, summarize
from experiment import counters, digest
from rewards import resolve_schedule, stage_weights, weights_at
from run_experiments import aggregate, check_groups, trained
from train import TrainingLog, resolve_training


class ExperimentTest(unittest.TestCase):
    def test_weight_boundaries(self):
        staged = resolve_schedule(dict(stage_b=160000, stage_c=500000, ramp=20000, clock="run"))
        for step, smooth in [(159999, 0), (160000, 0), (170000, .005), (180000, .01)]:
            self.assertAlmostEqual(weights_at(staged, step)["smooth"], smooth)
        self.assertEqual(weights_at(staged, 160000, True)["smooth"], .01)
        self.assertEqual(weights_at(staged, 170000, disabled=["smooth"])["smooth"], 0)
        self.assertEqual(weights_at(staged, 510000)["energy"], .00005)
        self.assertEqual(weights_at(staged, 510000, disabled=["energy"])["energy"], 0)
        self.assertEqual(weights_at(staged, 520000)["energy"], .0001)

    def test_invalid_schedules(self):
        w = stage_weights(3000000)
        for spec in ({"clock": "unknown"}, {"mode": "incorrect"}, {"stage_b": False},
                     {"stage_d": 2}, {"stage_b": 20, "stage_c": 30, "ramp": 12},
                     {"mode": "fixed", "weights": {}},
                     {"mode": "fixed", "weights": dict(w, fall=-1)},
                     {"mode": "fixed", "weights": dict(w, energy=float("nan"))},
                     {"mode": "fixed", "weights": w, "ramp": 50}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                resolve_schedule(spec)
        with self.assertRaises(ValueError):
            resolve_schedule({"mode": "fixed", "weights": w}, hard_switch=True)

    def test_fixed_env_and_legacy_schedule(self):
        weights = dict(stage_weights(3000000), alive=.17, energy=.005)
        env = A1Env(reward_schedule=dict(mode="fixed", weights=weights))
        try:
            for step in (0, 1000000, 3000000):
                self.assertEqual(env.set_training_step(step), weights)
        finally:
            env.close()
        env = A1Env(schedule=[10, 20, 5])
        try:
            self.assertEqual(env.set_training_step(15)["smooth"], .01)
        finally:
            env.close()

    def test_clock_callback(self):
        self.assertEqual(counters(450000, 350000, 150000),
                         {"global": 450000, "run": 100000, "curriculum": 300000})
        with self.assertRaises(ValueError):
            counters(5, 7, 0)
        with tempfile.TemporaryDirectory() as tmp:
            callback = TrainingLog(tmp, {"reward_schedule": resolve_schedule({"clock": "curriculum"})}, 0,
                                   course_start=150000)
            callback.model = Mock()
            env = callback.model.get_env.return_value
            env.env_method.return_value = [stage_weights(0)]
            callback.num_timesteps = 350000
            callback._on_training_start()
            env.env_method.assert_called_with("set_training_step", 200000)
            callback.num_timesteps = 450000
            callback._update_weights()
            env.env_method.assert_called_with("set_training_step", 300000)
            with (Path(tmp) / "weights.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-1]["run_steps"], "100000")

    def test_preview_groups_and_old_defaults(self):
        check_groups()
        _, _, legacy = resolve_training([])
        self.assertTrue(legacy["early_stop"])
        self.assertEqual(legacy["env"]["reward_schedule"]["stage_b"], 800000)
        _, _, smoke = resolve_training(["--smoke"])
        self.assertEqual(smoke["env"]["reward_schedule"]["stage_c"], 2500)
        for path in (ROOT / "configs").glob("*800k_v2.json"):
            _, _, cfg = resolve_training(["--config", str(path), "--seed", "2", "--dry-run"])
            self.assertFalse(cfg["early_stop"])
            self.assertEqual(cfg["seed"], 2)
            self.assertEqual(cfg["planned_steps"], 802816)

    def test_reject_incomplete_budget_and_missing_parent(self):
        for argv, message in [
                (["--config", str(ROOT / "configs/e1_flat_cpg_800k_v2.json"),
                  "--steps", "500000"], "final reward transition"),
                (["--config", str(ROOT / "configs/e4_slope3_fixed_v2.json")], "--resume")]:
            output = io.StringIO()
            with contextlib.redirect_stderr(output), self.assertRaises(SystemExit):
                resolve_training(argv)
            self.assertIn(message, output.getvalue())

    def test_weight_logs_for_four_real_configs_without_learning(self):
        configs = list((ROOT / "configs").glob("*800k_v2.json"))
        self.assertEqual(len(configs), 4)
        for path in configs:
            _, _, cfg = resolve_training(["--config", str(path)])
            env = A1Env(**cfg["env"])
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    callback = TrainingLog(tmp, cfg["env"], 0)
                    callback.model = Mock()
                    callback.model.get_env.return_value.env_method.side_effect = (
                        lambda method, step: [getattr(env, method)(step)])
                    callback._on_training_start()
                    for step in (159744, 160768, 180224, 499712, 500736, 520192):
                        callback.num_timesteps = step
                        callback._update_weights()
                    with (Path(tmp) / "weights.csv").open() as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual([r["stage"] for r in rows], list("AABBBCC"))
                    self.assertEqual(float(rows[-1]["energy"]), 0 if "no_energy" in path.name else .0001)
                    self.assertEqual(float(rows[-1]["smooth"]), 0 if "no_smooth" in path.name else .01)
                    self.assertEqual(float(rows[2]["orientation"]) == .3, "hard_switch" in path.name)
            finally:
                env.close()

    def test_legacy_parent(self):
        model = ROOT / "runs/E1-flat-cpg-s0/model.zip"
        if not model.exists():
            self.skipTest("Archived model not present")
        before = load_settings(model)
        override = load_settings(model, 3, 0)
        self.assertEqual(override["cpg_residual_scale"], 0)
        self.assertEqual(load_settings(model), before)
        _, _, cfg = resolve_training(["--config", str(ROOT / "configs/e4_slope3_fixed_v2.json"),
                                       "--resume", str(model)])
        self.assertEqual(cfg["parent"]["sha256"], digest(model))
        self.assertEqual(cfg["course_start_steps"], 150000)
        self.assertEqual(cfg["planned_steps"], 212992)
        self.assertEqual(cfg["ppo"]["learning_rate"], .0001)

    def test_cpg_residual_and_standing_targets(self):
        policy = CPGPolicy(CANDIDATES["tracking"])
        residual, direct = A1Env(cpg_residual=True, diagnostics=True), A1Env(diagnostics=True)
        try:
            residual.reset(seed=1)
            direct.reset(seed=1)
            for _ in range(6):
                a = residual.step(np.zeros(12))[-1]
                b = direct.step(policy.predict(None)[0])[-1]
                np.testing.assert_allclose(a["target"], b["target"], atol=1e-6)
                self.assertIsNone(b["residual"])
            direct.reset(seed=1)
            np.testing.assert_allclose(direct.step(np.zeros(12))[-1]["target"], Q_STAND)
            direct.robot.apply_pd(Q_STAND + 10)
            np.testing.assert_allclose(direct.robot.last_target, direct.robot.upper)
        finally:
            direct.close()
            residual.close()

    def test_diagnostics_and_smoothness(self):
        traces = []
        rows = evaluate_policy(CPGPolicy(CANDIDATES["tracking"]), {"slope_deg": 3}, 1, 100, traces)
        self.assertEqual(traces[0]["frames"][0]["step"], 0)
        self.assertEqual(len(traces[0]["frames"]), 6)
        self.assertEqual(rows[0]["fell"], int(any(rows[0][k] for k in
                         ("low_height", "excessive_tilt", "nonfoot_contact"))))
        self.assertIsNone(rows[0]["residual_change_sq"])
        self.assertGreater(rows[0]["target_change_sq_rad2"], 0)
        self.assertEqual(summarize(rows)["residual_change_sq"]["n"], 0)
        samples = [{"a": [0, 0]}, {"a": [0, 0]}, {"a": [1, -1]}]
        self.assertIsNone(mean_change(samples[:1], "a"))
        self.assertEqual(mean_change(samples[:2], "a"), 0)
        self.assertEqual(mean_change(samples, "a"), 1)

    def test_batch_skip_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with self.assertRaises(ValueError):
                trained(run, {})
            _, _, config = resolve_training(["--smoke"])
            (run / "config.json").write_text(json.dumps(config))
            for name in ("model.zip", "metrics.csv", "weights.csv"):
                (run / name).write_bytes(b"test")
            result = dict(run=config["planned_steps"], model_sha256=digest(run / "model.zip"))
            (run / "completed.json").write_text(json.dumps(result))
            self.assertTrue(trained(run, config))
            with self.assertRaises(ValueError):
                trained(run, dict(config, seed=1))
            with self.assertRaises(ValueError):
                trained(run, dict(config, parent={"sha256": "other"}))
            paths = {}
            for seed in range(3):
                paths[seed] = run / f"{seed}.json"
                paths[seed].write_text(json.dumps({"score": {"mean": seed}}))
            scores = aggregate({"group": paths})["group"]["score"]
            self.assertEqual((scores["mean"], scores["std"], scores["n"]), (1, 1, 3))


if __name__ == "__main__":
    unittest.main()
