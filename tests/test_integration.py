"""Cross-model compatibility, shared memory, switching, and grouped evaluation."""
import concurrent.futures
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from src.augmentation import build_augmentation, resolve_augmentation
from src.dataset import HARDataset, load_dataset, reuse_datasets
from src.ensemble_eval import subject_folds, stack_cv_f1
from src.inference import load_model, predict_probabilities
from src.live_models import LiveModelRegistry, load_registry
from src.live_rooms import RoomRegistry, RoomsFull
from src.sensor_logger_live import LiveServer, make_room_factory, make_handler, BoundedHTTPServer
from test_sensor_logger_live import batch


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_every_training_recipe_builds_without_modifying_source(self):
        for path in Path("configs").rglob("*.yaml"):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            recipes = [config.get("augmentation")]
            recipes += [m["augmentation"] for m in config.get("ensemble", {}).get("members", [])
                        if "augmentation" in m]
            for recipe in recipes:
                with self.subTest(config=str(path), recipe=recipe):
                    transform = build_augmentation(resolve_augmentation(recipe), np.ones(9))
                    original = torch.randn(128, 9)
                    source = original.clone()
                    if transform:
                        result = transform(source)
                        self.assertEqual(result.shape, (128, 9))
                        self.assertTrue(torch.isfinite(result).all())
                    torch.testing.assert_close(source, original)

    def test_dataset_cache_shares_sources_but_isolates_transforms_and_expires(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.npz"
            X = np.ones((6, 128, 9), dtype=np.float32)
            np.savez(path, X=X, y=np.arange(6), subjects=np.ones(6, dtype=int))
            with patch("src.dataset.np.load", wraps=np.load) as load:
                with reuse_datasets():
                    a, b = load_dataset(path), load_dataset(path)
                    self.assertIs(a.X, b.X)
                    self.assertIs(a._statistics, b._statistics)
                    self.assertFalse(a.X.flags.writeable)
                    a.transform = lambda x: x.zero_()
                    self.assertIsNone(b.transform)
                    a[0]
                    np.testing.assert_array_equal(a.X, X)
                    sample, _ = b[0]
                    sample.zero_()
                    np.testing.assert_array_equal(b.X, X)
                    self.assertEqual(a.input_statistics(), b.input_statistics())
                    self.assertEqual(load.call_count, 1)
                load_dataset(path)
                self.assertEqual(load.call_count, 2)

    def test_subject_folds_never_share_people(self):
        y = np.tile(np.arange(6), 10)
        subjects = np.repeat(np.arange(5), 12)
        held_out = []
        for train, validation in subject_folds(y, subjects):
            self.assertFalse(set(subjects[train]) & set(subjects[validation]))
            held_out.extend(validation)
        self.assertEqual(sorted(held_out), list(range(len(y))))
        probs = np.eye(6)[y] * .9 + .1 / 6
        score, predictions = stack_cv_f1(probs, probs, y, subjects=subjects)
        self.assertEqual(score, 1.0)
        np.testing.assert_array_equal(predictions, y)
        with self.assertRaises(ValueError):
            subject_folds(y, None)

    def test_deployed_models_match_direct_predictions_and_provenance(self):
        registry = load_registry()
        self.assertEqual(set(registry.entries), {"cnn", "lstm_soft"})
        windows = np.random.default_rng(444).normal(size=(4, 128, 9)).astype(np.float32)
        for name, entry in registry.entries.items():
            expected = np.mean([predict_probabilities(m, windows) for m in entry["models"]], axis=0)
            np.testing.assert_array_equal(registry.predict(name, windows), expected)
        record = json.loads(Path("models/live/cnn_rotation.json").read_text())
        self.assertEqual(record["sha256"], hashlib.sha256(Path("models/live/cnn_rotation.pt").read_bytes()).hexdigest())

    def test_switch_changes_predictions_and_clears_only_this_rooms_results(self):
        registry = load_registry()
        factory = make_room_factory(registry, "LSTM", 25, 4, 2)
        first, second = factory(), factory()
        self.assertIs(first.models[0], second.models[0])
        first.process(batch(count=200))
        second.process(batch(count=200))
        rotation = first.rotation.copy()
        self.assertTrue(first.snapshot()["sessions"][0]["history"])
        first.set_active_model("cnn")
        state = first.snapshot()
        self.assertEqual(state["active_model_id"], "cnn")
        self.assertEqual(state["sessions"][0]["history"], [])
        self.assertNotIn("probabilities", state["sessions"][0])
        self.assertIn("missing_sensors", state["sessions"][0])
        self.assertEqual(second.active_model_id, "lstm_soft")
        self.assertTrue(second.snapshot()["sessions"][0]["history"])
        np.testing.assert_array_equal(first.rotation, rotation)
        windows = np.ones((1, 128, 9), dtype=np.float32)
        np.testing.assert_array_equal(first.predict_windows(windows), registry.predict("cnn", windows))
        first.set_active_model("lstm_soft")
        np.testing.assert_array_equal(first.predict_windows(windows), second.predict_windows(windows))
        with self.assertRaises(ValueError):
            first.set_active_model("unknown")

    def test_existing_rooms_cannot_bypass_active_limit(self):
        now = [0.0]
        rooms = RoomRegistry(object, max_active=2, clock=lambda: now[0])
        codes = [rooms.create()[0] for _ in range(3)]
        rooms.get(codes[0]); rooms.get(codes[1])
        self.assertIsNotNone(rooms.get(codes[2], touch=False))
        with self.assertRaises(RoomsFull):
            rooms.get(codes[2])
        self.assertEqual(rooms.active_count(), 2)
        now[0] = 121
        self.assertIsNotNone(rooms.get(codes[2]))

    def test_inference_is_serialized_across_rooms(self):
        registry = LiveModelRegistry({"cnn": {"label": "CNN", "models": [object()]}}, "cnn")
        active = 0
        peak = 0
        lock = threading.Lock()
        def predict(*args):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(.02)
            with lock:
                active -= 1
            return np.ones((1, 6)) / 6
        with patch("src.live_models.predict_soft_average", side_effect=predict):
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                results = list(pool.map(lambda _: registry.predict("cnn", None), range(10)))
        self.assertEqual(peak, 1)
        self.assertEqual(len(results), 10)

    def test_http_selector_runs_selected_model_and_activation_returns_503(self):
        registry = load_registry()
        rooms = RoomRegistry(make_room_factory(registry, "LSTM", 25, 4, 2), max_active=1)
        first, room = rooms.create()
        other, _ = rooms.create()
        server = BoundedHTTPServer(("127.0.0.1", 0), make_handler(None, rooms, "http://localhost"))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def request(method, path, payload=None):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path, json.dumps(payload) if payload is not None else None)
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()
        try:
            status, reply = request("POST", "/api/model", {"room": first, "id": "cnn"})
            self.assertEqual((status, reply["active_model_id"]), (200, "cnn"))
            status, reply = request("POST", f"/data/{first}", batch(count=200))
            self.assertEqual(status, 200)
            self.assertEqual(len(reply["probabilities"]), 6)
            self.assertEqual(room.active_model_id, "cnn")
            self.assertEqual(request("GET", f"/api/status?room={other}")[0], 503)
            self.assertEqual(request("POST", f"/data/{other}", batch())[0], 503)
            self.assertEqual(request("GET", f"/api/status?room={first}")[0], 200)
        finally:
            server.shutdown(); server.server_close(); worker.join()

    def test_request_pool_rejects_overload_and_recovers(self):
        entered, release = threading.Event(), threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass
            def do_GET(self):
                if self.path == "/hold":
                    entered.set()
                    release.wait(5)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
        server = BoundedHTTPServer(("127.0.0.1", 0), Handler, max_requests=1)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def request(path):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request("GET", path)
                response = connection.getresponse()
                response.read()
                return response.status
            finally:
                connection.close()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(request, "/hold")
                self.assertTrue(entered.wait(2))
                try:
                    self.assertEqual(request("/"), 503)
                finally:
                    release.set()
                self.assertEqual(pending.result(), 200)
            # Thread cleanup can follow the response by a few milliseconds.
            for _ in range(50):
                status = request("/")
                if status == 200:
                    break
                time.sleep(.01)
            self.assertEqual(status, 200)
        finally:
            release.set()
            server.shutdown(); server.server_close(); worker.join()


if __name__ == "__main__":
    unittest.main()
