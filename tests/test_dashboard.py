"""Dashboard HTTP routes and prediction lifecycle regressions."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import patch

import numpy as np

from src.sensor_logger_live import LiveReceiver, make_handler
from test_sensor_logger_live import batch


class DashboardTests(unittest.TestCase):
    def test_snapshot_isolation_stale_resume_and_gaps(self):
        receiver = LiveReceiver(None, model_name="test model")
        with patch("src.sensor_logger_live.predict_probabilities",
                   return_value=np.array([[0, 0, 0, 0, 1, 0]], dtype=np.float32)):
            receiver.process(batch(count=150))
            receiver.process(batch(count=20, session="two"))
            first, second = receiver.snapshot()["sessions"]
            self.assertEqual(first["activity"], "Standing")
            self.assertEqual(len(first["history"]), 1)
            self.assertNotIn("activity", second)
            receiver.sessions[("phone", "one")]["seen"] -= 10
            self.assertTrue(receiver.snapshot()["sessions"][0]["stale"])
            receiver.process(batch(start=150, count=20, message_id=1))
            resumed = receiver.snapshot()["sessions"][0]
            self.assertFalse(resumed["stale"])
            self.assertNotIn("activity", resumed)
            receiver.process(batch(start=170, count=150, message_id=2))
            self.assertIn("activity", receiver.snapshot()["sessions"][0])
            receiver.process(batch(start=500, count=20, message_id=3))
            self.assertNotIn("activity", receiver.snapshot()["sessions"][0])

    def test_http_dashboard_assets_status_and_ingestion(self):
        receiver = LiveReceiver(None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(receiver))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            for path, mime in [("/", "text/html"), ("/dashboard.css", "text/css"),
                               ("/dashboard.js", "text/javascript"), ("/api/status", "application/json"),
                               ("/api/setup", "application/json"), ("/health", "application/json")]:
                conn.request("GET", path)
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(mime, response.getheader("Content-Type"))
                self.assertTrue(response.read())
            conn.request("POST", "/data", json.dumps(batch(count=30)))
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            conn.request("GET", "/api/status")
            data = json.loads(conn.getresponse().read())
            self.assertEqual(data["sessions"][0]["buffer_samples"], 30)
            conn.request("GET", "/../sensor_logger_live.py")
            response = conn.getresponse()
            self.assertEqual(response.status, 404)
            response.read()
        finally:
            conn.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
