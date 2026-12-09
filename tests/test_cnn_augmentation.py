"""Geometry, data-isolation, and training integration checks for orientation augmentation."""
import copy
from functools import partial
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.augmentation import (
    RandomGaussianNoise,
    RandomYZRotation,
    Compose,
    resolve_augmentation,
    rotate_yz_degrees,
    rotate_yz_window,
)
from src.dataset import HARDataset
from src.evaluate import evaluate, main as evaluate_main
from src.inference import load_model, predict_probabilities
from src.train import run_training


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.x = torch.arange(128 * 9, dtype=torch.float32).reshape(128, 9) + 1

    def test_noise_scales_and_preserves_implied_gravity(self):
        x = torch.zeros((128, 9), dtype=torch.float32)
        x[:, 0] = 9.80665
        original = x.clone()

        transform = RandomGaussianNoise(
            training_std=list(range(1, 10)),
            probability=1.0,
            std_ratio=0.005,
        )

        # Make noise deterministic to check the exact scaling.
        with patch(
            "src.augmentation.torch.randn",
            return_value=torch.ones((128, 3)),
        ):
            actual = transform(x)

        expected = original.clone()
        acceleration_noise = torch.tensor([0.020, 0.025, 0.030])
        gyroscope_noise = torch.tensor([0.035, 0.040, 0.045])

        expected[:, 0:3] += acceleration_noise
        expected[:, 3:6] += acceleration_noise
        expected[:, 6:9] += gyroscope_noise

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(x, original)
        torch.testing.assert_close(
            actual[:, 0:3] - actual[:, 3:6],
            original[:, 0:3] - original[:, 3:6],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_noise_repeatability_and_disabled_behavior(self):
        transform = RandomGaussianNoise(
            training_std=[1.0] * 9,
            probability=1.0,
            std_ratio=0.005,
        )

        torch.manual_seed(444)
        first = transform(self.x)
        torch.manual_seed(444)
        second = transform(self.x)

        torch.testing.assert_close(first, second)
        self.assertFalse(torch.equal(first, self.x))

        for probability, ratio in ((0.0, 0.005), (1.0, 0.0)):
            disabled = RandomGaussianNoise(
                [1.0] * 9,
                probability=probability,
                std_ratio=ratio,
            )
            state = torch.random.get_rng_state().clone()
            torch.testing.assert_close(disabled(self.x), self.x)
            torch.testing.assert_close(torch.random.get_rng_state(), state)

    def test_noise_configuration_validation(self):
        self.assertFalse(resolve_augmentation()["noise"]["enabled"])

        invalid = (
            {"enabled": "true"},
            {"probability": -0.1},
            {"probability": 1.1},
            {"probability": True},
            {"std_ratio": -0.1},
            {"std_ratio": "0.005"},
            {"std_ratio": float("nan")},
            {"std_ratio": float("inf")},
            {"unknown_setting": 1},
        )

        for settings in invalid:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    resolve_augmentation({"noise": settings})

    def test_exact_axis_mapping_for_every_sensor_and_timestep(self):
        original = self.x.clone()
        vectors = original.reshape(128, 3, 3)
        for turns in range(4):
            with self.subTest(turns=turns):
                actual = rotate_yz_window(self.x, turns).reshape(128, 3, 3)
                expected_yz = ((vectors[..., 1], vectors[..., 2]),
                               (-vectors[..., 2], vectors[..., 1]),
                               (-vectors[..., 1], -vectors[..., 2]),
                               (vectors[..., 2], -vectors[..., 1]))[turns]
                torch.testing.assert_close(actual[..., 0], vectors[..., 0])
                torch.testing.assert_close(actual[..., 1], expected_yz[0])
                torch.testing.assert_close(actual[..., 2], expected_yz[1])
                self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(self.x, original)

    def test_rotations_preserve_lengths_handedness_and_have_inverses(self):
        # Three sensor groups encode the three basis vectors; they must stay right-handed.
        basis = torch.eye(3).reshape(1, 9).repeat(128, 1)
        for turns in range(4):
            rotated_basis = rotate_yz_window(basis, turns).reshape(128, 3, 3)[0]
            torch.testing.assert_close(torch.linalg.det(rotated_basis), torch.tensor(1.0))
            torch.testing.assert_close(torch.linalg.cross(rotated_basis[0], rotated_basis[1]), rotated_basis[2])
            result = rotate_yz_window(self.x, turns)
            torch.testing.assert_close(result.reshape(128, 3, 3).square().sum(-1),
                                       self.x.reshape(128, 3, 3).square().sum(-1))
            torch.testing.assert_close(rotate_yz_window(result, (-turns) % 4), self.x)


    def test_arbitrary_angle_preserves_geometry_and_source(self):
        original = self.x.clone()
        actual = rotate_yz_degrees(self.x, 10.0)

        before = original.reshape(128, 3, 3)
        after = actual.reshape(128, 3, 3)

        # The source and all x-axis values must remain unchanged.
        torch.testing.assert_close(self.x, original)
        self.assertTrue(torch.equal(after[..., 0], before[..., 0]))

        # Rotation preserves each vector's squared magnitude.
        torch.testing.assert_close(
            after.square().sum(-1),
            before.square().sum(-1),
            rtol=1e-5,
            atol=1e-5,
        )

        # Applying the inverse should recover the original.
        recovered = rotate_yz_degrees(actual, -10.0)
        torch.testing.assert_close(
            recovered, original, rtol=1e-5, atol=1e-5
        )

        # The general-angle formula must agree with the existing mapping.
        torch.testing.assert_close(
            rotate_yz_degrees(self.x, 90.0),
            rotate_yz_window(self.x, 1),
        )

    def test_jitter_uses_one_offset_and_is_repeatable(self):
        transform = RandomYZRotation(
            probability=1.0,
            angle_jitter_degrees=10.0,
        )

        # Force a 90-degree base and a +5-degree offset:
        # (2 * 0.75 - 1) * 10 = 5.
        with patch(
            "src.augmentation.torch.randint",
            return_value=torch.tensor(1),
        ), patch(
            "src.augmentation.torch.rand",
            return_value=torch.tensor(0.75),
        ):
            actual = transform(self.x)

        torch.testing.assert_close(
            actual,
            rotate_yz_degrees(self.x, 95.0),
        )

        torch.manual_seed(444)
        first = [transform(self.x) for _ in range(10)]

        torch.manual_seed(444)
        second = [transform(self.x) for _ in range(10)]

        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)

        # Probability zero must keep the window unchanged even with jitter set.
        torch.testing.assert_close(
            RandomYZRotation(0.0, 10.0)(self.x),
            self.x,
        )

    def test_jitter_configuration_validation(self):
        default = resolve_augmentation()
        self.assertEqual(
            default["rotation"]["angle_jitter_degrees"], 0.0
        )

        configured = resolve_augmentation(
            {"rotation": {"enabled": True, "angle_jitter_degrees": 10.0}}
        )
        self.assertEqual(
            configured["rotation"]["angle_jitter_degrees"], 10.0
        )

        for value in (-1, 46, True, "10", float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    resolve_augmentation(
                        {"rotation": {"angle_jitter_degrees": value}}
                    )

    def test_probability_endpoints_and_seed_repeatability(self):
        torch.manual_seed(123)
        state = torch.random.get_rng_state().clone()
        torch.testing.assert_close(RandomYZRotation(0)(self.x), self.x)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        transform = RandomYZRotation(1)
        allowed = [rotate_yz_window(self.x, turns) for turns in (1, 2, 3)]
        torch.manual_seed(444)
        first = [transform(self.x) for _ in range(20)]
        torch.manual_seed(444)
        second = [transform(self.x) for _ in range(20)]
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)
            self.assertTrue(any(torch.equal(a, candidate) for candidate in allowed))
            self.assertFalse(torch.equal(a, self.x))
        self.assertTrue(all(any(torch.equal(a, candidate) for a in first) for candidate in allowed))

    def test_probability_selects_some_windows_and_keeps_others_clean(self):
        torch.manual_seed(444)
        transform = RandomYZRotation(0.5)
        changed = sum(not torch.equal(transform(self.x), self.x) for _ in range(1000))
        self.assertTrue(400 < changed < 600, changed)

    def test_config_validation_and_defaults(self):
        default = resolve_augmentation()
        self.assertFalse(default["rotation"]["enabled"])
        config = {"rotation": {"enabled": True}}
        original = copy.deepcopy(config)
        self.assertEqual(resolve_augmentation(config)["rotation"]["probability"], 0.5)
        self.assertEqual(config, original)
        invalid = ({"rotation": {"probability": -0.1}},
                   {"rotation": {"probability": 1.1}},
                   {"rotation": {"probability": float("nan")}},
                   {"rotation": {"probability": "0.5"}},
                   {"rotation": {"enabled": "false"}},
                   {"rotation": {"probabilty": 0.5}},
                   {"masking": {"enabled": True}}, {"rotation": None})
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                resolve_augmentation(config)
        with self.assertRaises(ValueError):
            rotate_yz_window(torch.zeros(9, 128), 1)
        with self.assertRaises(ValueError):
            rotate_yz_window(self.x, 4)

    def test_dataset_protects_sources_even_for_in_place_transforms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windows.npz"
            original = self.x.numpy()[None].copy()
            np.savez(path, X=original, y=np.array([4]), subjects=np.array([1]))
            dataset = HARDataset(path, transform=lambda x: x.zero_())
            mean, std = dataset.input_statistics()
            actual, label = dataset[0]
            self.assertEqual(label.item(), 4)
            self.assertEqual(actual.count_nonzero().item(), 0)
            np.testing.assert_array_equal(dataset.X, original)
            self.assertEqual(dataset.input_statistics(), (mean, std))
            clean = HARDataset(path)
            torch.testing.assert_close(clean[0][0], self.x)
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["X"], original)

    def test_rotation_configs_share_data_and_keep_separate_outputs(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        locations = (
            ("cnn/small_cnn.yaml", "cnn/small_cnn_rotation.yaml"),
            ("lstm/path1/baseline/lstm.yaml", "lstm/path1/individual-aug/lstm_rotation.yaml"),
            ("lstm_cnn/lstm_cnn.yaml", "lstm_cnn/lstm_cnn_rotation.yaml"),
        )
        for baseline_path, augmented_path in locations:
            baseline = yaml.safe_load((root / baseline_path).read_text())
            augmented = yaml.safe_load((root / augmented_path).read_text())
            name = baseline["model"]["type"]
            self.assertNotEqual(baseline["output_dir"], augmented["output_dir"])
            self.assertEqual(augmented["data"], baseline["data"])
            self.assertEqual(augmented["model"]["type"], baseline["model"]["type"])
            self.assertTrue(augmented["run_name"])
            self.assertNotEqual(augmented["run_name"], baseline.get("run_name", name))
            self.assertTrue(resolve_augmentation(augmented["augmentation"])["rotation"]["enabled"])
            self.assertFalse(resolve_augmentation(baseline.get("augmentation"))["rotation"]["enabled"])
            # Learning rate, architecture size, and other tuning settings can differ.

    def test_training_is_augmented_validation_and_inference_stay_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X = np.random.default_rng(7).normal(size=(12, 128, 9)).astype(np.float32)
            y = np.tile(np.arange(6), 2)
            train_path, val_path = root / "train.npz", root / "validation.npz"
            np.savez(train_path, X=X, y=y, subjects=np.ones(12, dtype=int))
            np.savez(val_path, X=X + 5, y=y, subjects=np.full(12, 2))
            for kind in ("small_cnn", "lstm", "lstm_cnn"):
                with self.subTest(model=kind):
                    datasets = []

                    def record_dataset(*args, **kwargs):
                        dataset = HARDataset(*args, **kwargs)
                        datasets.append(dataset)
                        return dataset

                    config = {"model": {"type": kind, "hidden_channels": 4},
                              "epochs": 1, "device": "cpu", "batch_size": 6,
                              "output_dir": str(root / kind),
                              "augmentation": {
                                  "rotation": {
                                      "enabled": True,
                                      "probability": 1.0,
                                      "angle_jitter_degrees": 10.0,
                                  },
                                  "noise": {
                                      "enabled": True,
                                      "probability": 1.0,
                                      "std_ratio": 0.005,
                                  },
                              },
                              "data": {"train_file": str(train_path), "validation_file": str(val_path)}}
                    with patch("src.train.HARDataset", side_effect=record_dataset):
                        result = run_training(config)
                    training, validation = datasets
                    self.assertIsInstance(
                        training.transform, Compose
                    )
                    self.assertIsInstance(
                        training.transform.transforms[0], RandomYZRotation
                    )
                    self.assertEqual(
                        training.transform.transforms[0].angle_jitter_degrees,
                        10.0,
                    )
                    self.assertIsInstance(
                        training.transform.transforms[1], RandomGaussianNoise
                    )
                    expected_acc_std = (
                        training.X.std(
                            axis=(0, 1), dtype=np.float64
                        ).astype(np.float32)[3:6] * 0.005
                    )
                    np.testing.assert_allclose(
                        training.transform.transforms[1].acc_std.numpy(),
                        expected_acc_std,
                    )
                    self.assertIsNone(validation.transform)
                    np.testing.assert_array_equal(training.X, X)
                    np.testing.assert_array_equal(validation[0][0].numpy(), X[0] + 5)
                    self.assertEqual(training[0][1].item(), y[0])
                    model, checkpoint = load_model(result["checkpoint"])
                    self.assertEqual(checkpoint["augmentation"], resolve_augmentation(config["augmentation"]))
                    self.assertEqual(result["augmentation"], resolve_augmentation(config["augmentation"]))
                    self.assertEqual(checkpoint["input_mean"], training.input_statistics()[0])
                    self.assertEqual(checkpoint["input_std"], training.input_statistics()[1])
                    # No runtime augmentation is attached to a loaded inference model.
                    predictions = predict_probabilities(model, X)
                    np.testing.assert_array_equal(predictions, predict_probabilities(model, X))
                    resolved = yaml.safe_load((root / kind / "resolved_config.yaml").read_text())
                    self.assertEqual(resolved["augmentation"], resolve_augmentation(config["augmentation"]))

                    # Exercise explicit fixed-angle evaluation and the default clean path.
                    if kind == "small_cnn":
                        for angle in (0, 90):
                            output = root / f"evaluation_{angle}.json"
                            argv = ["evaluate", "--checkpoint", result["checkpoint"],
                                    "--input", str(val_path), "--output", str(output),
                                    "--device", "cpu", "--batch-size", "6",
                                    "--rotation-degrees", str(angle)]
                            with patch("sys.argv", argv):
                                evaluate_main()
                            metrics = json.loads(output.read_text())
                            self.assertEqual(metrics["input_rotation_degrees"], angle)
                            expected_data = HARDataset(val_path, transform=partial(
                                rotate_yz_window, quarter_turns=angle // 90))
                            expected = evaluate(model, DataLoader(expected_data, batch_size=6), "cpu")
                            self.assertEqual(metrics["confusion_matrix"], expected["confusion_matrix"])
                            self.assertAlmostEqual(metrics["loss"], expected["loss"])


if __name__ == "__main__":
    unittest.main()
