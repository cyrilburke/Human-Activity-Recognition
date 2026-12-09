"""Regression checks for the HAR migration (run with unittest discovery)."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.dataset import CHANNEL_NAMES, CHANNEL_UNITS, CLASS_NAMES, HARDataset, load_uci_split
from src.evaluate import classification_metrics
from src.inference import load_model, predict_probabilities
from src.model import build_model
from src.prepare_data import prepare_data
from src.train import expand_grid, run_training, validate_partitions


class HARTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.X = np.random.default_rng(7).normal(size=(12, 128, 9)).astype(np.float32)
        self.y = np.tile(np.arange(6, dtype=np.int64), 2)

    def save(self, name="windows.npz", **overrides):
        contents = dict(X=self.X, y=self.y, subjects=np.ones(12, dtype=np.int64))
        contents.update(overrides)
        path = self.root / name
        np.savez(path, **contents)
        return path

    def test_model_outputs_and_gradients(self):
        for kind in ("small_cnn", "lstm"):
            with self.subTest(model=kind):
                model = build_model(kind, hidden_channels=4, num_layers=2)
                logits = model(torch.from_numpy(self.X[:3]))
                self.assertEqual(tuple(logits.shape), (3, 6))
                torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2])).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                with self.assertRaises(ValueError):
                    model(torch.zeros(3, 14, 12, 14))

    def test_labels_and_prediction_without_targets(self):
        path = self.save()
        self.assertEqual(HARDataset(path)[0][1].dtype, torch.long)
        # Labeled inputs used for inference must return X, not (X,y).
        self.assertEqual(tuple(HARDataset(path, require_targets=False)[0].shape), (128, 9))
        path = self.root / "unlabeled.npz"
        np.savez(path, X=self.X)
        self.assertEqual(len(HARDataset(path, require_targets=False)), 12)
        with self.assertRaisesRegex(ValueError, "Targets"):
            HARDataset(path)

    def test_reject_invalid_arrays_and_metadata(self):
        for overrides in ({"X": np.zeros((12, 14, 12, 14))},
                          {"X": np.full_like(self.X, np.nan)},
                          {"X": self.X[:0]}, {"y": self.y + 1},
                          {"y": self.y.astype(float)}, {"y": self.y[:, None]},
                          {"subjects": np.zeros(12)},
                          {"channel_names": CHANNEL_NAMES[::-1]},
                          {"channel_units": ["g"] * 9}):
            with self.subTest(fields=list(overrides)), self.assertRaises(ValueError):
                HARDataset(self.save(**overrides))

    def test_training_statistics_and_constant_channels(self):
        X = self.X.copy()
        X[:, :, 0] = 4
        dataset = HARDataset(self.save(X=X))
        mean, std = dataset.input_statistics()
        self.assertEqual(mean[0], 4)
        self.assertEqual(std[0], 1)
        normalized = build_model("small_cnn", input_mean=mean, input_std=std).normalize(torch.from_numpy(X))
        np.testing.assert_allclose(normalized.numpy().mean(axis=(0, 1)), 0, atol=1e-6)
        with self.assertRaises(ValueError):
            build_model("lstm", input_std=[0] * 9)

    def test_metrics_have_fixed_class_order(self):
        metrics = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 0.8) / 6)
        self.assertEqual(np.asarray(metrics["confusion_matrix"]).shape, (6, 6))
        self.assertEqual(metrics["class_names"], list(CLASS_NAMES))

    def test_subject_overlap_rejected(self):
        dataset = HARDataset(self.save())
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_partitions(dataset, dataset)

    def test_grid_is_independent_and_does_not_mutate_input(self):
        config = {"model": {"type": "lstm"}, "output_dir": str(self.root / "grid"),
                  "grid_search": {"num_layers": [1, 2], "learning_rate": [0.01, 0.001]}}
        original = copy.deepcopy(config)
        trials = expand_grid(config)
        self.assertEqual(len(trials), 4)
        self.assertEqual(config, original)
        self.assertEqual(trials[-1][1]["model"]["num_layers"], 2)
        trials[0][1]["model"]["type"] = "changed"
        self.assertEqual(trials[1][1]["model"]["type"], "lstm")

    def test_uci_preparation_units_labels_and_subject_split(self):
        for split, people in (("train", [1, 2, 3, 4]), ("test", [5])):
            root = self.root / split
            (root / "Inertial Signals").mkdir(parents=True)
            labels = np.tile(np.arange(1, 7), len(people))
            np.savetxt(root / f"y_{split}.txt", labels, fmt="%d")
            np.savetxt(root / f"subject_{split}.txt", np.repeat(people, 6), fmt="%d")
            for channel in CHANNEL_NAMES:
                np.savetxt(root / "Inertial Signals" / f"{channel}_{split}.txt", np.ones((len(labels), 128)))
        X, y, _ = load_uci_split(self.root, "train")
        np.testing.assert_allclose(X[:, :, :6], 9.80665)
        np.testing.assert_allclose(X[:, :, 6:], 1)
        self.assertEqual(set(y), set(range(6)))
        metadata = prepare_data(self.root, self.root / "prepared", validation_fraction=0.25)
        repeated = prepare_data(self.root, self.root / "repeated", validation_fraction=0.25)
        self.assertEqual(metadata, repeated)
        parts = metadata["partitions"]
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertFalse(set(parts[a]["subjects"]) & set(parts[b]["subjects"]))
        self.assertEqual(parts["train"]["windows"] + parts["validation"]["windows"], 24)

    def test_all_checkpoints_round_trip_and_inference(self):
        train = self.save("train.npz")
        validation = self.save("validation.npz", X=self.X + 100, subjects=np.full(12, 2))
        for kind in ("majority", "small_cnn", "lstm"):
            with self.subTest(model=kind):
                output = self.root / kind
                config = {"model": {"type": kind, "hidden_channels": 4}, "epochs": 1,
                          "batch_size": 6, "device": "cpu", "output_dir": str(output),
                          "data": {"train_file": str(train), "validation_file": str(validation)}}
                result = run_training(config)
                model, checkpoint = load_model(result["checkpoint"])
                np.testing.assert_allclose(checkpoint["input_mean"], HARDataset(train).input_statistics()[0])
                scores = predict_probabilities(model, self.X, batch_size=5)
                np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
                expected = model(torch.from_numpy(self.X)).softmax(dim=1).detach().numpy()
                np.testing.assert_allclose(scores, expected, atol=1e-6)
                self.assertEqual(scores.shape, (12, 6))
                if kind == "majority":
                    self.assertTrue((scores.argmax(axis=1) == 0).all())

    def test_unused_hybrid_model_removed(self):
        for kind in ("lstm_cnn", "cnn-lstm"):
            with self.subTest(model=kind), self.assertRaisesRegex(ValueError, "Unknown HAR model type"):
                build_model(kind)

    def test_old_checkpoints_rejected(self):
        path = self.root / "ocean.pt"
        torch.save({"model_type": "small_cnn"}, path)
        with self.assertRaisesRegex(ValueError, "HAR classification"):
            load_model(path)


if __name__ == "__main__":
    unittest.main()
