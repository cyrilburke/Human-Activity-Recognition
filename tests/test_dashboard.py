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
            self.assertEqual(len(data["available_models"]), 1)  # a bare server offers only its model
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
            self.assertNotIn('phone-mount-back', html)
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
            old = conn.getresponse()
            old.read()
            self.assertEqual(old.status, 404)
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
        self.assertNotIn("Opening the site any other way", html)  # one hosted intro line now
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
        # The QR code holds the push URL itself; the phone's camera offers to copy it.
        self.assertIn("Scan with your phone to copy the push URL.", html)
        # The push URL is also written under the QR code, for phones that cannot scan.
        qr = html[html.index('id="qr-wrap"'):html.index("</figure>", html.index('id="qr-wrap"'))]
        self.assertIn('id="qr-url"', qr)
        self.assertIn("$('qr-url').textContent", script)
        css = (web / "dashboard.css").read_text()
        rule = css[css.index(".qr-url {"):]
        self.assertIn("white-space: nowrap", rule[:rule.index("}")])  # the URL never splits
        self.assertIn("/api/qr", script)

    def test_setup_matches_agreed_design(self):
        """Setup guide layout Damian approved (picture, 2026-12-09)."""
        web = Path(__file__).resolve().parents[1] / "src" / "web"
        html = (web / "index.html").read_text()
        css = (web / "dashboard.css").read_text()
        script = (web / "dashboard.js").read_text()
        self.assertIn("Get Sensor Logger by Choi Tsz Hei.", html)
        self.assertNotIn("Sensor Zoo", html)
        push = html.index("Push URL: Paste the push URL from the QR code below")
        self.assertLess(html.index("HTTP Push → Enable HTTP Push: Toggle ON"), push)
        # The QR code and the copy box sit under the Push URL bullet, before Standardisation.
        standardise = html.index("Standardise Units &amp; Frames: Toggle ON.")
        self.assertLess(push, html.index('id="qr-wrap"'))
        self.assertLess(html.index('id="qr-wrap"'), standardise)
        self.assertLess(html.index('id="push-url"'), standardise)
        self.assertIn("set Frequency to 50 Hz.</li>", html)
        self.assertNotIn("then Done", html)
        # Wearing the phone comes before the numbered steps, in the left column.
        steps = html[html.index('<ol class="steps">'):html.index("</ol>", html.index('<ol class="steps">'))]
        self.assertEqual(steps.count("<h2>"), 4)
        self.assertLess(html.index('id="mount-guide"'), html.index('<ol class="steps">'))
        self.assertLess(html.index('class="setup-intro"'), html.index('id="mount-guide"'))
        self.assertIn("Before you record: wear it at your waist", html)
        # Laptops: the QR code replaces the copy box. Phones: the copy box shows instead.
        self.assertIn("has-qr", css)
        self.assertIn("has-qr", script)

    def test_help_covers_every_platform(self):
        """OS-specific help names Windows, macOS and Linux, and iPhone and Android."""
        html = (Path(__file__).resolve().parents[1] / "src" / "web" / "index.html").read_text()
        trouble = html[html.index("<summary>Phone not connecting?</summary>"):]
        trouble = trouble[:trouble.index("</details>")]
        for name in ("Windows", "macOS", "Linux"):
            self.assertIn(name, trouble)
        self.assertNotIn("Local Network → Sensor Logger", trouble)  # removed at Damian's request
        restart = html[html.index("<summary>Restart the server on the laptop</summary>"):]
        restart = restart[:restart.index("</details>")]
        self.assertIn(r".\.venv\Scripts\python.exe -m src.sensor_logger_live --port 8000", restart)
        self.assertIn(".venv/bin/python -m src.sensor_logger_live --port 8000", restart)

    def test_live_view_fits_one_screen(self):
        """Laptops see the whole live view without scrolling; the explanation opens on demand."""
        web = Path(__file__).resolve().parents[1] / "src" / "web"
        html = (web / "index.html").read_text()
        css = (web / "dashboard.css").read_text()
        script = (web / "dashboard.js").read_text()
        live = html[html.index('id="live-stage"'):html.index("</main>")]
        row = live[live.index('class="model-row"'):live.index('id="notice"')]
        self.assertIn('id="explain-toggle"', row)
        self.assertIn("How the label is decided?", row)
        self.assertIn('aria-controls="explain"', row)
        self.assertIn('aria-expanded="false"', row)
        panel = live[live.index('id="explain"'):]
        self.assertIn("hidden", panel[:panel.index(">")])
        for hook in ('id="pipeline-title"', 'id="pipeline-calibration"', 'data-fill="hop"',
                     'data-fill="vote"', 'data-fill="dwell"'):
            self.assertIn(hook, panel)
        top = live[live.index('class="live-top"'):live.index('class="card timeline-card"')]
        self.assertIn('id="probabilities"', top)  # scores sit beside the activity
        self.assertNotIn("live-bottom", html)
        self.assertIn("100dvh", css)
        self.assertIn("aria-expanded", script)
        self.assertIn("Escape", script)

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
