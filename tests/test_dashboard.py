"""Dashboard HTTP routes and prediction lifecycle regressions."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import numpy as np

from src.sensor_logger_live import LiveServer, make_handler
from test_sensor_logger_live import batch


class DashboardTests(unittest.TestCase):
    def test_snapshot_isolation_stale_resume_and_gaps(self):
        live_server = LiveServer(None, model_name="test model")
        with patch("src.sensor_logger_live.predict_probabilities",
                   return_value=np.array([[0, 0, 0, 0, 1, 0]], dtype=np.float32)):
            live_server.process(batch(count=150))
            live_server.process(batch(count=20, session="two"))
            first, second = live_server.snapshot()["sessions"]
            self.assertEqual(first["activity"], "Standing")
            self.assertEqual(len(first["history"]), 1)
            self.assertNotIn("activity", second)
            live_server.sessions[("phone", "one")]["seen"] -= 10
            self.assertTrue(live_server.snapshot()["sessions"][0]["stale"])
            live_server.process(batch(start=150, count=20, message_id=1))
            resumed = live_server.snapshot()["sessions"][0]
            self.assertFalse(resumed["stale"])
            self.assertNotIn("activity", resumed)
            live_server.process(batch(start=170, count=150, message_id=2))
            self.assertIn("activity", live_server.snapshot()["sessions"][0])
            live_server.process(batch(start=500, count=20, message_id=3))
            self.assertNotIn("activity", live_server.snapshot()["sessions"][0])

    def test_http_dashboard_assets_status_and_ingestion(self):
        live_server = LiveServer(None)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(live_server))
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
            self.assertEqual(data["active_model_id"], "lstm_soft")
            self.assertEqual(len(data["available_models"]), 2)
            conn.request("GET", "/")
            html = conn.getresponse().read().decode()
            self.assertIn('id="model-toggle"', html)
            self.assertIn('id="setup-stage"', html)
            self.assertIn('id="live-stage"', html)
            self.assertIn('id="show-setup"', html)
            self.assertIn('id="back-live"', html)
            self.assertIn('phase-setup', html)
            self.assertIn('apps.apple.com/us/app/sensor-logger/id1531582925', html)
            self.assertIn('play.google.com/store/apps/details?id=com.kelvin.sensorapp', html)
            self.assertIn('Sensor Logger by Choi Tsz Hei', html)
            self.assertIn('id="roles"', html)
            self.assertIn('id="device-hint"', html)
            self.assertIn('id="wifi-ip"', html)
            self.assertIn('id="phone-page-url"', html)
            self.assertIn('id="mount-guide"', html)
            self.assertIn('id="mount-live"', html)
            self.assertIn('/phone-mount.svg', html)
            self.assertIn('id="mount-check"', html)
            self.assertIn('cameras on your right', html)
            self.assertIn('id="calibrate"', html)
            self.assertIn('id="shown-row"', html)
            self.assertIn('id="model-row"', html)
            self.assertIn("smoothing", data)
            self.assertFalse(data["calibration"]["calibrated"])
            conn.request("GET", "/phone-mount.svg")
            image = conn.getresponse()
            self.assertEqual(image.status, 200)
            self.assertIn("image/svg+xml", image.getheader("Content-Type"))
            self.assertIn(b"<svg", image.read())
            conn.request("GET", "/phone-mount-back.svg")
            image = conn.getresponse()
            self.assertEqual(image.status, 200)
            self.assertIn("image/svg+xml", image.getheader("Content-Type"))
            self.assertIn(b"<svg", image.read())
            self.assertIn('Laptop runs the server', html)
            self.assertIn('Phone streams', html)
            conn.request("POST", "/api/calibrate", "{}")
            response = conn.getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn("error", json.loads(response.read()))
            conn.request("GET", "/api/setup")
            setup = json.loads(conn.getresponse().read())
            self.assertIn("wifi_ip", setup)
            self.assertIn("port", setup)
            self.assertIn("push_urls", setup)
            self.assertTrue(setup["port"])
            if setup["wifi_ip"]:
                self.assertTrue(setup["phone_page_url"].startswith(f"http://{setup['wifi_ip']}:"))
                self.assertTrue(any(setup["wifi_ip"] in url for url in setup["push_urls"]))
            conn.request("GET", "/../sensor_logger_live.py")
            response = conn.getresponse()
            self.assertEqual(response.status, 404)
            response.read()
        finally:
            conn.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_hosted_copy_present(self):
        web = Path(__file__).resolve().parents[1] / "src" / "web"
        html = (web / "index.html").read_text()
        script = (web / "dashboard.js").read_text()
        css = (web / "dashboard.css").read_text()
        self.assertIn('data-mode="hosted"', html)
        self.assertIn("Open this site on the laptop", html)
        self.assertIn("scan the QR code in step 3", html)
        self.assertIn("Opening the site any other way gives a different push URL", html)
        self.assertIn("This link is yours", html)
        self.assertIn("/r/", script)
        self.assertIn("session_ended", script)
        self.assertIn("document.hidden", script)  # hidden tabs poll with touch=0
        self.assertIn("touch=0", script)
        self.assertIn("mode-hosted", css)
        self.assertIn("Server offline", script)
        self.assertIn("<h2>Open Sensor Logger</h2>", html)

    def test_qr_code_in_step_three(self):
        web = Path(__file__).resolve().parents[1] / "src" / "web"
        html = (web / "index.html").read_text()
        script = (web / "dashboard.js").read_text()
        self.assertIn('id="qr"', html)
        self.assertIn("Scan with your phone to copy your push URL there", html)
        self.assertIn("/api/qr", script)

    def test_feedback_link(self):
        web = Path(__file__).resolve().parents[1] / "src" / "web"
        html = (web / "index.html").read_text()
        self.assertIn('id="feedback"', html)
        self.assertIn("Report an issue", html)
        self.assertIn("feedback_url", (web / "dashboard.js").read_text())

    def test_people_read_server_not_receiver(self):
        """The page, code and deploy files call it the server. Logs may mention the old
        word; README.md is left for the final rewrite (see its notes at the end)."""
        root = Path(__file__).resolve().parents[1]
        files = [*(root / "src").rglob("*.py"), *(root / "src" / "web").glob("*.*"),
                 *(root / name for name in ("Dockerfile", "fly.toml", "requirements-live.txt"))]
        for path in files:
            self.assertFalse("receiver" in path.read_text().lower(), path.relative_to(root))


    def test_phase_switch_keeps_hosted_class(self):
        """setPhase must swap only the phase class; replacing className drops mode-hosted."""
        script = (Path(__file__).resolve().parents[1] / "src" / "web" / "dashboard.js").read_text()
        set_phase = script[script.index("function setPhase"):script.index("function currentSession")]
        self.assertNotIn("className =", set_phase)
        self.assertIn("classList", set_phase)

if __name__ == "__main__":
    unittest.main()
