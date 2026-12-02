"""Grid selection, independent outputs, interruption recovery, and real training."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.inference import load_model, predict_probabilities
from src.train import expand_grid, run_grid_search


class GridSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {
            "model": {"type": "small_cnn", "hidden_channels": 4, "kernel_size": 3},
            "output_dir": str(self.root / "sweep"),
            "grid_search": {"learning_rate": [0.0001, 0.0003, 0.001]},
        }

    def fake_training(self, scores):
        outcomes = iter(scores)

        def run(config, name):
            f1, loss, accuracy = next(outcomes)
            output = Path(config["output_dir"])
            output.mkdir(parents=True)
            checkpoint = output / "best_model.pt"
            checkpoint.write_text(name, encoding="utf-8")
            (output / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            return {"best_validation": {"macro_f1": f1, "loss": loss, "accuracy": accuracy},
                    "best_epoch": 2, "epochs_completed": 3, "training_seconds": 1.0,
                    "parameter_count": 100, "checkpoint": str(checkpoint)}
        return run

    def test_ranking_tiebreak_and_preserved_previous_sweep(self):
        old = self.root / "sweep_1"
        old.mkdir()
        (old / "best_model.pt").write_text("previous winner", encoding="utf-8")
        original = copy.deepcopy(self.config)
        with patch("src.train.run_training", side_effect=self.fake_training([
                (0.8, 0.2, 0.99), (0.9, 0.5, 0.90), (0.9, 0.3, 0.89)])):
            result = run_grid_search(self.config)
        self.assertEqual(self.config, original)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["completed_trials"], 3)
        self.assertEqual(result["best_trial"], "sweep_2/trial3")
        self.assertEqual(Path(result["best_checkpoint"]).read_text(), "sweep_2/trial3")
        self.assertEqual((old / "best_model.pt").read_text(), "previous winner")
        with (self.root / "sweep_2" / "leaderboard.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["trial"] for row in rows],
                         ["sweep_2/trial3", "sweep_2/trial2", "sweep_2/trial1"])
        self.assertEqual(rows[0]["param.learning_rate"], "0.001")
        exported = yaml.safe_load((self.root / "sweep_2" / "best_config.yaml").read_text())
        self.assertNotIn("grid_search", exported)
        self.assertEqual(exported["learning_rate"], 0.001)
        self.assertEqual(Path(exported["output_dir"]).name, "retrain")

    def test_dry_run_has_no_training_or_files(self):
        with patch("src.train.run_training") as train:
            result = run_grid_search(self.config, dry_run=True)
        train.assert_not_called()
        self.assertEqual(result["trial_count"], 3)
        self.assertFalse(Path(result["output_dir"]).exists())

    def test_invalid_grid_keys_and_values(self):
        for grid in ({"learniing_rate": [0.1]}, {"learning_rate": []}, [0.1],
                     {"hidden_channels": [4], "model.hidden_channels": [8]}):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                expand_grid(dict(self.config, grid_search=grid))

    def test_completed_trials_survive_failure_or_interrupt(self):
        for error, expected in ((RuntimeError("training failed"), "failed"),
                                (KeyboardInterrupt(), "interrupted")):
            with self.subTest(status=expected):
                config = dict(self.config, output_dir=str(self.root / expected))
                fake = self.fake_training([(0.8, 0.3, 0.8)])
                calls = []

                def interrupted(trial, name):
                    calls.append(name)
                    if len(calls) > 1:
                        raise error
                    return fake(trial, name)

                with patch("src.train.run_training", side_effect=interrupted), self.assertRaises(type(error)):
                    run_grid_search(config)
                output = self.root / f"{expected}_1"
                summary = json.loads((output / "grid_results.json").read_text())
                self.assertEqual(summary["status"], expected)
                self.assertEqual(summary["completed_trials"], 1)
                self.assertTrue(Path(summary["best_checkpoint"]).exists())

    def test_two_real_trials_produce_reloadable_winner(self):
        rng = np.random.default_rng(444)
        X = rng.normal(size=(12, 128, 9)).astype(np.float32)
        y = np.tile(np.arange(6), 2)
        for name, subject in (("train", 1), ("validation", 2)):
            np.savez(self.root / f"{name}.npz", X=X, y=y, subjects=np.full(12, subject))
        config = dict(self.config, epochs=1, batch_size=6, device="cpu", num_threads=2,
                      mlflow={"enabled": False}, seed=444,
                      augmentation={"rotation": {"enabled": True, "probability": 0.5}},
                      data={"train_file": str(self.root / "train.npz"),
                            "validation_file": str(self.root / "validation.npz")},
                      grid_search={"learning_rate": [0.0003, 0.001]})
        result = run_grid_search(config)
        self.assertEqual(result["completed_trials"], 2)
        model, checkpoint = load_model(result["best_checkpoint"])
        self.assertTrue(checkpoint["augmentation"]["rotation"]["enabled"])
        scores = predict_probabilities(model, X[:1])
        self.assertEqual(scores.shape, (1, 6))
        np.testing.assert_allclose(scores.sum(), 1, atol=1e-6)
        best = result["trials"][0]
        self.assertEqual(checkpoint["validation_metrics"]["macro_f1"], best["validation_macro_f1"])


if __name__ == "__main__":
    unittest.main()
