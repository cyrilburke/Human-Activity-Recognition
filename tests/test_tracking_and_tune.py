"""W&B tracking (offline via a fake module) and Optuna trial configuration."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import yaml

from src import tune
from src.train import run_training, tracking_run

OUTPUT_FILES = ("best_model.pt", "history.json", "metrics.json", "resolved_config.yaml")


class TrackingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(444)
        X = rng.normal(size=(12, 128, 9)).astype(np.float32)
        y = np.tile(np.arange(6), 2)
        for name, subject in (("train", 1), ("validation", 2)):
            np.savez(self.root / f"{name}.npz", X=X, y=y, subjects=np.full(12, subject))
        self.config = {"model": {"type": "small_cnn", "hidden_channels": 4, "kernel_size": 3},
                       "epochs": 2, "patience": 0, "batch_size": 6, "device": "cpu",
                       "output_dir": str(self.root / "run"),
                       "data": {"train_file": str(self.root / "train.npz"),
                                "validation_file": str(self.root / "validation.npz")}}

    def test_untracked_training_writes_local_outputs_without_wandb(self):
        for tracking in (None, {"enabled": False, "project": "unused"}):
            with self.subTest(wandb=tracking):
                config = copy.deepcopy(self.config)
                if tracking is not None:
                    config["wandb"] = tracking
                # A None entry makes any `import wandb` fail.
                with patch.dict(sys.modules, {"wandb": None}):
                    metrics = run_training(config)
                for name in OUTPUT_FILES:
                    self.assertTrue((self.root / "run" / name).exists(), name)
                self.assertEqual(metrics["epochs_completed"], 2)

    def test_enabled_but_missing_wandb_is_a_clear_error(self):
        config = dict(self.config, wandb={"enabled": True})
        with patch.dict(sys.modules, {"wandb": None}), \
                self.assertRaisesRegex(RuntimeError, "W&B is enabled but not installed"):
            run_training(config)

    def test_enabled_run_logs_epochs_summary_and_artifact(self):
        fake = MagicMock()
        run = fake.init.return_value
        run.summary = {}
        config = dict(self.config, wandb={"enabled": True, "project": "har-test", "mode": "offline"})
        with patch.dict(sys.modules, {"wandb": fake}):
            metrics = run_training(config, run_name="sweep_1/trial2")
        kwargs = fake.init.call_args.kwargs
        self.assertEqual((kwargs["project"], kwargs["name"], kwargs["mode"]),
                         ("har-test", "sweep_1/trial2", "offline"))
        self.assertEqual(kwargs["config"]["runtime_device"], "cpu")
        self.assertEqual(kwargs["config"]["model.hidden_channels"], 4)
        self.assertEqual([c.kwargs["step"] for c in run.log.call_args_list], [1, 2])
        self.assertIn("validation_macro_f1", run.log.call_args_list[0].args[0])
        self.assertEqual(run.summary["best_validation_macro_f1"], metrics["best_validation"]["macro_f1"])
        self.assertEqual(run.summary["best_epoch"], metrics["best_epoch"])
        self.assertEqual(fake.Artifact.call_args.args[0], "sweep_1-trial2")
        self.assertEqual(fake.Artifact.return_value.add_file.call_count, len(OUTPUT_FILES))
        run.log_artifact.assert_called_once_with(fake.Artifact.return_value)
        run.finish.assert_called_once_with()
        for name in OUTPUT_FILES:
            self.assertTrue((self.root / "run" / name).exists(), name)

    def test_failed_run_still_finishes(self):
        fake = MagicMock()
        with patch.dict(sys.modules, {"wandb": fake}), self.assertRaises(KeyboardInterrupt):
            with tracking_run({"wandb": {"enabled": True}}, "failing", {}):
                raise KeyboardInterrupt
        fake.init.return_value.finish.assert_called_once_with(exit_code=1)


class FakeTrial:
    def suggest_float(self, name, low, high, log=False):
        return high

    def suggest_categorical(self, name, choices):
        return choices[0]


class TuneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = {"model": {"type": "small_cnn", "hidden_channels": 32, "kernel_size": 5, "dropout": 0.1},
                     "data": {"train_file": "data/processed/train.npz",
                              "validation_file": "data/processed/validation.npz"},
                     "output_dir": str(self.root / "small_cnn"), "learning_rate": 0.001,
                     "wandb": {"enabled": True, "project": "har"}}

    def test_search_space_depends_on_model(self):
        self.assertIn("model.kernel_size", tune.search_space("small_cnn"))
        self.assertIn("model.hidden_channels", tune.search_space("lstm_cnn"))
        self.assertEqual(set(tune.search_space("lstm")), {
            "learning_rate", "weight_decay", "model.dropout",
            "model.hidden_channels", "model.num_layers", "batch_size",
        })

    def test_trial_config_patches_nested_values_without_mutating_base(self):
        original = copy.deepcopy(self.base)
        params = tune.sample_params(FakeTrial(), tune.search_space("small_cnn"))
        config, run_name = tune.trial_config(self.base, params, self.root / "small_cnn_optuna_1", 7)
        self.assertEqual(self.base, original)
        self.assertEqual(config["learning_rate"], 1e-2)
        self.assertEqual(config["weight_decay"], 1e-2)
        self.assertEqual(config["model"], {"type": "small_cnn", "hidden_channels": 16,
                                           "kernel_size": 3, "dropout": 0.5})
        self.assertEqual(Path(config["output_dir"]), self.root / "small_cnn_optuna_1" / "trial_007")
        self.assertEqual(run_name, "small_cnn_optuna_1/trial7")
        self.assertEqual(config["run_name"], run_name)
        self.assertEqual(config["wandb"]["group"], "small_cnn_optuna_1")

    def test_invalid_configs_rejected(self):
        test_data = dict(self.base["data"], validation_file="data/processed/test.npz")
        for config, message in (({"model": {"type": "majority"}}, "majority"),
                                ({"data": self.base["data"]}, "model"),
                                (dict(self.base, model={"type": "transformer"}), "Unsupported"),
                                (dict(self.base, data={}), "train_file"),
                                (dict(self.base, data=test_data), "test set")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                tune.validate_config(config)

    def run_main(self, *args):
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(self.base), encoding="utf-8")
        output = io.StringIO()
        with patch.object(sys, "argv", ["tune", "--config", str(path), *args]), \
                contextlib.redirect_stdout(output):
            tune.main()
        return output.getvalue()

    def test_dry_run_does_not_train_or_write(self):
        with patch("src.tune.run_training") as train:
            output = self.run_main("--n-trials", "3", "--dry-run")
        train.assert_not_called()
        self.assertIn("model.kernel_size", output)
        self.assertFalse((self.root / "small_cnn_optuna_1").exists())

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_study_runs_trials_through_run_training_and_reports_winner(self):
        scores = iter([(0.7, 0.4), (0.9, 0.5), (0.9, 0.3)])
        calls = []

        def fake_training(config, run_name):
            calls.append((config, run_name))
            f1, loss = next(scores)
            return {"best_validation": {"macro_f1": f1, "loss": loss, "accuracy": f1}}

        @contextlib.contextmanager
        def fake_tracking(*_args, **_kwargs):
            run = MagicMock()
            run.summary = {}
            yield run

        with patch("src.tune.run_training", side_effect=fake_training), \
                patch("src.tune.tracking_run", fake_tracking):
            output = self.run_main("--n-trials", "3")
        self.assertEqual(len({config["output_dir"] for config, _ in calls}), 3)
        self.assertEqual([name for _, name in calls], [f"small_cnn_optuna_1/trial{n}" for n in range(3)])
        self.assertIn("Best trial: 2 | validation macro F1 0.9000", output)
        self.assertIn(str(self.root / "small_cnn_optuna_1" / "trial_002"), output)
        self.assertIn("Logged Optuna settings before trials", output)
        settings_path = self.root / "small_cnn_optuna_1" / "optuna_settings.json"
        self.assertTrue(settings_path.exists())
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        self.assertEqual(settings["n_trials"], 3)
        self.assertIn("search_space", settings)


if __name__ == "__main__":
    unittest.main()
