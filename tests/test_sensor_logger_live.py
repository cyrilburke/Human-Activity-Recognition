"""Sensor Logger HTTP integration, units, alignment, and stream isolation."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import numpy as np

from src.sensor_logger_live import AlignedWindows, LiveServer, make_handler, parse_batch

EPOCH = 1_790_000_000_000_000_000


def batch(start=0, count=50, message_id=0, session="one", offset=False):
    payload = []
    for name, values, delay in (("accelerometer", (1, 2, 3), 0),
                                ("gravity", (0, 0, 9.80665), 2_000_000),
                                ("gyroscope", (4, 5, 6), 4_000_000)):
        for index in range(start, start + count):
            payload.append({"name": name, "time": EPOCH + index * 20_000_000 + (delay if offset else 0),
                            "values": dict(zip("xyz", values))})
    return {"deviceId": "phone", "sessionId": session, "messageId": message_id,
            "payload": payload[::-1]}  # Records need not arrive in sensor/time order.


class SensorLoggerTests(unittest.TestCase):
    def test_si_units_and_async_sensor_alignment_across_batches(self):
        windows = AlignedWindows()
        ready = []
        for index in range(4):
            ready.extend(windows.add(parse_batch(batch(index * 50, offset=True))))
        self.assertEqual(len(ready), 2)
        self.assertEqual(ready[0].shape, (1, 128, 9))
        np.testing.assert_allclose(ready[0][0, 0], [1, 2, 12.80665, 1, 2, 3, 4, 5, 6], rtol=1e-6)
        for rate in windows.rates().values():
            self.assertAlmostEqual(rate, 50)

    def test_missing_sensor_does_not_generate_windows(self):
        groups = parse_batch(batch(count=200))
        groups["gravity"] = []
        windows = AlignedWindows()
        self.assertEqual(windows.add(groups), [])
        self.assertEqual(len(windows.window), 0)

    def test_interpolation_uses_measurement_time(self):
        message = batch(count=3)
        for item in message["payload"]:
            index = (item["time"] - EPOCH) // 20_000_000
            if item["name"] == "accelerometer":
                item["values"] = dict.fromkeys("xyz", float(index))
        message["payload"] = [item for item in message["payload"]
                              if item["name"] != "accelerometer" or item["time"] != EPOCH + 20_000_000]
        windows = AlignedWindows()
        windows.add(parse_batch(message))
        np.testing.assert_allclose(windows.window[1][3:6], np.ones(3))

    def test_duplicate_data_and_gap_reset(self):
        windows = AlignedWindows()
        groups = parse_batch(batch(count=128))
        self.assertEqual(len(windows.add(groups)), 1)
        self.assertEqual(windows.add(groups), [])
        self.assertEqual(windows.count, 128)
        self.assertEqual(windows.add(parse_batch(batch(200, 50))), [])
        self.assertEqual(len(windows.window), 50)
        self.assertGreater(windows.resets, 0)

    def test_reject_invalid_data(self):
        for value in ("nan", "inf", None):
            message = batch(count=1)
            message["payload"][0]["values"]["x"] = value
            with self.assertRaises(ValueError):
                parse_batch(message)
        message = batch(count=1)
        message["payload"][0]["time"] = 1790000000  # Seconds are not nanoseconds.
        with self.assertRaises(ValueError):
            parse_batch(message)

    def test_http_probe_prediction_dedup_and_sessions(self):
        live_server = LiveServer(None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live_server))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/health")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["status"], "ready")
            with patch("src.sensor_logger_live.predict_probabilities",
                       return_value=np.array([[0, 0, 0, 0, 1, 0]], dtype=np.float32)) as predict:
                for message, expected in (({}, "connected"), (batch(count=150), "receiving"),
                                          (batch(count=150), "ignored"),
                                          (batch(count=50, session="two"), "receiving")):
                    connection.request("POST", "/data", json.dumps(message), {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    result = json.loads(response.read())
                    self.assertEqual(result["status"], expected)
                    if message.get("sessionId") == "two":
                        self.assertEqual(result["buffer_samples"], 50)
                        self.assertNotIn("activity", result)
                    if result.get("activity"):
                        self.assertEqual(result["activity"], "Standing")
                self.assertEqual(predict.call_count, 1)
            connection.request("POST", "/data", "bad json")
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            response.read()
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_soft_average_uses_both_specialists(self):
        live_server = LiveServer([object(), object()])
        probs = [
            np.array([[0.8, 0.1, 0.05, 0.02, 0.02, 0.01]], dtype=np.float32),
            np.array([[0.2, 0.1, 0.05, 0.02, 0.61, 0.02]], dtype=np.float32),
        ]
        with patch("src.inference.predict_probabilities", side_effect=probs) as predict:
            scores = live_server.predict_window(np.zeros((1, 128, 9), dtype=np.float32))
        self.assertEqual(predict.call_count, 2)
        np.testing.assert_allclose(scores, (probs[0][0] + probs[1][0]) / 2.0, rtol=1e-6)
        self.assertEqual(int(scores.argmax()), 0)  # Walking after soft average

    def test_plain_model_list_offers_only_its_own_model(self):
        """A server given a bare model list (tests, debugging) offers just that model."""
        live_server = LiveServer(None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live_server))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/api/status")
            status = json.loads(connection.getresponse().read())
            self.assertEqual(status["active_model_id"], "lstm_soft")
            self.assertEqual([(m["id"], m["available"]) for m in status["available_models"]],
                             [("lstm_soft", True)])
            connection.request("POST", "/api/model", json.dumps({"id": "cnn"}),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            response.read()
            self.assertEqual(response.status, 400)
            connection.request("POST", "/api/model", json.dumps({"id": "lstm_soft"}),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = json.loads(response.read())
            self.assertEqual(response.status, 200)
            self.assertEqual(body["active_model_id"], "lstm_soft")
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_no_coming_later_left(self):
        root = Path(__file__).resolve().parents[1] / "src"
        for path in [*root.rglob("*.py"), *(root / "web").glob("*.js")]:
            self.assertNotIn("Coming later", path.read_text(), path.name)


class LiveRegistryOverrideTests(unittest.TestCase):
    """--checkpoint / --ensemble-config swap one model; the toggle keeps both."""

    def test_checkpoint_replaces_cnn_and_keeps_lstm(self):
        from src.sensor_logger_live import build_live_registry
        registry = build_live_registry("configs/live/models.yaml", checkpoint="models/live/cnn_rotation.pt")
        self.assertEqual(set(registry.entries), {"lstm_soft", "cnn"})
        self.assertEqual(registry.default, "cnn")
        self.assertEqual([m["label"] for m in registry.available()], ["LSTM", "CNN"])

    def test_ensemble_config_replaces_lstm_and_keeps_cnn(self):
        import tempfile
        from src.sensor_logger_live import build_live_registry
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "pair.yaml"
            config.write_text("ensemble:\n  members:\n"
                              "    - {name: scale, checkpoint: models/live/lstm_scale.pt}\n"
                              "    - {name: magnitude_warp, checkpoint: models/live/lstm_magnitude_warp.pt}\n")
            registry = build_live_registry("configs/live/models.yaml", ensemble_config=str(config))
        self.assertEqual(set(registry.entries), {"lstm_soft", "cnn"})
        self.assertEqual(registry.default, "lstm_soft")
        self.assertEqual(len(registry.entries["lstm_soft"]["models"]), 2)
        self.assertEqual([m["label"] for m in registry.available()], ["LSTM", "CNN"])

    def test_default_registry_unchanged(self):
        from src.sensor_logger_live import build_live_registry
        registry = build_live_registry("configs/live/models.yaml")
        self.assertEqual((set(registry.entries), registry.default), ({"lstm_soft", "cnn"}, "lstm_soft"))

if __name__ == "__main__":
    unittest.main()
