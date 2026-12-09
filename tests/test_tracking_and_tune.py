"""W&B tracking (offline via a fake module) and Optuna trial configuration."""
import contextlib
import copy
import gc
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
        # Initialize lazy PyTorch modules before patch.dict restores sys.modules.
        torch.manual_seed(444)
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
        # Resume tests mock training but also exercise settings logging. Never contact W&B.
        tracker = patch("src.tune.tracking_run", side_effect=lambda *a, **kw: contextlib.nullcontext(None))
        tracker.start()
        self.addCleanup(tracker.stop)

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(gc.collect)
        self.root = Path(self.temp.name)
        for name in ("train", "validation"):
            (self.root / f"{name}.npz").write_bytes(name.encode())
        self.base = {"model": {"type": "small_cnn", "hidden_channels": 32, "kernel_size": 5, "dropout": 0.1},
                     "data": {"train_file": str(self.root / "train.npz"),
                              "validation_file": str(self.root / "validation.npz")},
                     "output_dir": str(self.root / "small_cnn"), "learning_rate": 0.001,
                     "wandb": {"enabled": True, "project": "har"}}

    def test_search_space_depends_on_model(self):
        self.assertIn("model.kernel_size", tune.search_space("small_cnn"))
        self.assertIn("model.hidden_channels", tune.search_space("small_cnn"))
        self.assertEqual(set(tune.search_space("lstm")), {
            "learning_rate", "weight_decay", "model.dropout",
            "model.hidden_channels", "model.num_layers", "batch_size",
        })

    def test_trial_config_patches_nested_values_without_mutating_base(self):
        original = copy.deepcopy(self.base)
        params = tune.sample_params(FakeTrial(), tune.search_space("small_cnn"))
        config, run_name = tune.trial_config(self.base, params, self.root / "small_cnn_optuna_1", 7)
        self.assertEqual(self.base, original)
        self.assertEqual(config["learning_rate"], 3e-3)
        self.assertEqual(config["weight_decay"], 1e-3)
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

    def persistent_run(self, database="study.db", trials=1):
        import optuna

        storage_url = f"sqlite:///{(self.root / database).as_posix()}"
        storage = optuna.storages.RDBStorage(storage_url)
        original_create_study = optuna.create_study

        def create_with_storage(*args, **kwargs):
            kwargs["storage"] = storage
            return original_create_study(*args, **kwargs)

        try:
            with patch(
                "optuna.create_study",
                side_effect=create_with_storage,
            ):
                return self.run_main(
                    "--n-trials",
                    str(trials),
                    "--study-name",
                    "experiment",
                    "--storage",
                    storage_url,
                )
        finally:
            storage.remove_session()
            storage.engine.dispose()

    @staticmethod
    def fake_training(config, run_name):
        (Path(config["output_dir"]) / "best_model.pt").write_bytes(b"original checkpoint")
        return {"best_validation": {"macro_f1": 0.8, "loss": 0.3}}

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_resume_adds_trials_and_allows_tracking_changes(self):
        with patch("src.tune.run_training", side_effect=self.fake_training) as train:
            self.persistent_run()
            self.base["wandb"] = {"enabled": False}
            self.base["run_name"] = "different display name"
            self.persistent_run(trials=2)
        self.assertEqual(train.call_count, 3)
        folder = self.root / "experiment"
        for number in range(3):
            self.assertEqual((folder / f"trial_{number:03d}" / "best_model.pt").read_bytes(),
                             b"original checkpoint")
        self.assertTrue((folder / "study_manifest.json").is_file())

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_new_database_cannot_reuse_outputs(self):
        with patch("src.tune.run_training", side_effect=self.fake_training):
            self.persistent_run()
        with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "unverified"):
            self.persistent_run(database="other.db")
        train.assert_not_called()
        self.assertEqual((self.root / "experiment/trial_000/best_model.pt").read_bytes(),
                         b"original checkpoint")

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_resume_rejects_changed_experiment_before_training(self):
        with patch("src.tune.run_training", side_effect=self.fake_training):
            self.persistent_run()
        original = copy.deepcopy(self.base)
        changes = [{"augmentation": {"rotation": {"enabled": True, "probability": 0.5}}},
                   {"epochs": 50}, {"model": {"type": "lstm", "hidden_channels": 32}}]
        for change in changes:
            with self.subTest(change=change):
                self.base = {**copy.deepcopy(original), **change}
                with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "changed"):
                    self.persistent_run()
                train.assert_not_called()
        self.base = original
        for name in ("train", "validation"):
            with self.subTest(data=name):
                path = self.root / f"{name}.npz"
                path.write_bytes(b"different contents at the same path")
                with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "changed"):
                    self.persistent_run()
                train.assert_not_called()
                path.write_bytes(name.encode())
        space = tune.search_space("small_cnn")
        space["model.kernel_size"]["choices"] = [3, 5]
        with patch("src.tune.search_space", return_value=space), \
                patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "changed"):
            self.persistent_run()
        train.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_existing_trial_folder_is_never_overwritten(self):
        with patch("src.tune.run_training", side_effect=self.fake_training):
            self.persistent_run()
        folder = self.root / "experiment/trial_001"
        folder.mkdir()
        checkpoint = folder / "best_model.pt"
        checkpoint.write_bytes(b"keep this checkpoint")
        with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "refusing to overwrite"):
            self.persistent_run()
        train.assert_not_called()
        self.assertEqual(checkpoint.read_bytes(), b"keep this checkpoint")

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_missing_or_mismatched_manifest_blocks_resume(self):
        with patch("src.tune.run_training", side_effect=self.fake_training):
            self.persistent_run()
        path = self.root / "experiment/study_manifest.json"
        saved = json.loads(path.read_text())
        saved["study_id"] = "a different study"
        path.write_text(json.dumps(saved))
        with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "does not match"):
            self.persistent_run()
        train.assert_not_called()
        path.unlink()
        with patch("src.tune.run_training") as train, self.assertRaisesRegex(ValueError, "missing"):
            self.persistent_run()
        train.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_legacy_study_and_recreated_database_are_not_adopted(self):
        import optuna
        study = optuna.create_study(study_name="legacy", direction="maximize")
        study.add_trial(optuna.trial.create_trial(value=0.8))
        with self.assertRaisesRegex(ValueError, "unverified"):
            tune.prepare_study(study, self.root / "legacy", None, {})
        with patch("src.tune.run_training", side_effect=self.fake_training):
            self.persistent_run()
        recreated = optuna.create_study(study_name="experiment", direction="maximize")
        with self.assertRaisesRegex(ValueError, "unverified"):
            tune.prepare_study(recreated, self.root / "experiment",
                               f"sqlite:///{(self.root / 'study.db').as_posix()}",
                               tune.experiment_signature(self.base, tune.search_space("small_cnn")))


if __name__ == "__main__":
    unittest.main()
