"""Hosted mode: private rooms over HTTP."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import re
import threading
import unittest

from src.live_rooms import RoomRegistry
from src.sensor_logger_live import LiveServer, make_handler
from test_sensor_logger_live import batch

PUBLIC_URL = "https://motion-lab.fly.dev"


class HostedServer:
    def __init__(self, rooms=None, public_url=PUBLIC_URL, live_server=None, feedback_url=None):
        self.rooms = rooms if rooms is not None or public_url is None else RoomRegistry(
            lambda: LiveServer(None))
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(live_server, rooms=self.rooms, public_url=public_url,
                                       feedback_url=feedback_url))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method, path, body=None, headers=None):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            data = json.dumps(body) if isinstance(body, dict) else body
            sent = {"Content-Type": "application/json"} if data else {}
            connection.request(method, path, data, {**sent, **(headers or {})})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read().decode("utf-8")
        finally:
            connection.close()

    def new_room(self):
        status, headers, _ = self.request("GET", "/")
        assert status == 302, status
        return headers["Location"].rsplit("/", 1)[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class HostedRouteTests(unittest.TestCase):
    def setUp(self):
        self.site = HostedServer()

    def tearDown(self):
        self.site.close()

    def test_root_redirects_to_new_room(self):
        status, headers, _ = self.site.request("GET", "/")
        self.assertEqual(status, 302)
        self.assertRegex(headers["Location"], r"^/r/[a-z2-9]{8}$")

    def test_room_page_and_unknown_room(self):
        code = self.site.new_room()
        status, headers, body = self.site.request("GET", f"/r/{code}")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("Motion Lab", body)
        self.assertEqual(self.site.request("GET", f"/r/{code}/")[0], 200)
        status, _, body = self.site.request("GET", "/r/zzzzzzzz")
        self.assertEqual(status, 404)
        self.assertIn("This session ended", body)
        self.assertIn('<header class="site">', body)  # same look as the app

    def test_setup_gives_personal_push_url(self):
        code = self.site.new_room()
        status, _, body = self.site.request("GET", f"/api/setup?room={code}")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["mode"], "hosted")
        self.assertEqual(data["push_url"], f"{PUBLIC_URL}/data/{code}")

    def test_rooms_are_isolated(self):
        a, b = self.site.new_room(), self.site.new_room()
        self.assertEqual(self.site.request("POST", f"/data/{a}", batch(count=30))[0], 200)
        status_a = json.loads(self.site.request("GET", f"/api/status?room={a}")[2])
        status_b = json.loads(self.site.request("GET", f"/api/status?room={b}")[2])
        self.assertEqual(status_a["sessions"][0]["buffer_samples"], 30)
        self.assertEqual(status_b["sessions"], [])
        self.assertEqual(self.site.request("POST", "/api/model", {"room": a, "id": "lstm_soft"})[0], 200)
        status, _, body = self.site.request("POST", "/api/calibrate", {"room": b})
        self.assertEqual(status, 400)
        self.assertIn("No live phone data", body)
        status_a = json.loads(self.site.request("GET", f"/api/status?room={a}")[2])
        self.assertFalse(status_a["calibration"]["calibrated"])

    def test_uppercase_and_trailing_slash_codes(self):
        code = self.site.new_room()
        self.assertEqual(self.site.request("POST", f"/data/{code.upper()}/", batch(count=30))[0], 200)
        data = json.loads(self.site.request("GET", f"/api/status?room={code}")[2])
        self.assertEqual(data["sessions"][0]["buffer_samples"], 30)

    def test_push_without_code_and_unknown_room(self):
        status, _, body = self.site.request("POST", "/data", batch(count=10))
        self.assertEqual(status, 404)
        self.assertIn("personal push URL", body)
        for method, path, payload in (("POST", "/data/zzzzzzzz", batch(count=10)),
                                      ("GET", "/api/status?room=zzzzzzzz", None),
                                      ("POST", "/api/calibrate", {"room": "zzzzzzzz"})):
            status, _, body = self.site.request(method, path, payload)
            self.assertEqual(status, 404, path)
            self.assertTrue(json.loads(body)["session_ended"])

    def test_full_after_five_rooms(self):
        for _ in range(5):
            code = self.site.new_room()
            self.assertEqual(self.site.request("GET", f"/api/status?room={code}")[0], 200)
        status, _, body = self.site.request("GET", "/")
        self.assertEqual(status, 503)
        self.assertIn("full right now", body)

    def test_page_loads_do_not_take_slots(self):
        """Link previews follow the redirect and fetch the page but never run its script."""
        for _ in range(8):
            code = self.site.new_room()
            self.assertEqual(self.site.request("GET", f"/r/{code}")[0], 200)
        self.assertEqual(self.site.request("GET", "/")[0], 302)

    def test_hidden_tab_polls_do_not_take_slots(self):
        for _ in range(5):
            code = self.site.new_room()
            self.assertEqual(self.site.request("GET", f"/api/status?room={code}&touch=0")[0], 200)
        self.assertEqual(self.site.request("GET", "/")[0], 302)

    def test_health(self):
        status, _, body = self.site.request("GET", "/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["message"], "Motion Lab is reachable.")

    def test_push_url_opened_in_a_browser(self):
        """Visitors test their push URL in a browser; the replies must use hosted wording."""
        code = self.site.new_room()
        status, _, body = self.site.request("GET", f"/data/{code}")
        self.assertEqual(status, 200)
        self.assertIn("This is your personal push URL", body)
        status, _, body = self.site.request("GET", "/data")
        self.assertEqual(status, 404)
        self.assertIn("personal push URL", body)
        status, _, body = self.site.request("GET", "/data/zzzzzzzz")
        self.assertEqual(status, 404)
        self.assertTrue(json.loads(body)["session_ended"])
        for path in ("/health", f"/data/{code}", "/data"):
            self.assertNotIn("Laptop", self.site.request("GET", path)[2])


class QrCodeTests(unittest.TestCase):
    """Scanning the QR code opens the same page on the phone, so the push URL can be copied there."""

    def test_hosted_qr_holds_the_push_url(self):
        import segno
        from src.sensor_logger_live import qr_svg
        site = HostedServer()
        try:
            code = site.new_room()
            status, headers, body = site.request("GET", f"/api/qr?room={code}")
            self.assertEqual(status, 200)
            self.assertIn("image/svg+xml", headers["Content-Type"])
            self.assertEqual(body, qr_svg(f"{PUBLIC_URL}/data/{code}"))
            # Loaded through <img src>, so the SVG must carry its namespace or browsers skip it.
            self.assertIn('xmlns="http://www.w3.org/2000/svg"', body)
            status, _, body = site.request("GET", "/api/qr?room=zzzzzzzz")
            self.assertEqual(status, 404)
            self.assertTrue(json.loads(body)["session_ended"])
        finally:
            site.close()

    def test_qr_fetch_does_not_take_a_slot(self):
        site = HostedServer()
        try:
            for _ in range(5):
                code = site.new_room()
                self.assertEqual(site.request("GET", f"/api/qr?room={code}")[0], 200)
            self.assertEqual(site.request("GET", "/")[0], 302)
        finally:
            site.close()

    def test_laptop_qr_holds_the_wifi_push_url(self):
        from unittest.mock import patch
        from src.sensor_logger_live import qr_svg
        site = HostedServer(public_url=None, live_server=LiveServer(None))
        try:
            with patch("src.sensor_logger_live.laptop_setup",
                       return_value={"push_urls": ["http://192.168.1.20:8000/data"]}):
                status, headers, body = site.request("GET", "/api/qr")
            self.assertEqual(status, 200)
            self.assertIn("image/svg+xml", headers["Content-Type"])
            self.assertEqual(body, qr_svg("http://192.168.1.20:8000/data"))
            with patch("src.sensor_logger_live.laptop_setup", return_value={"push_urls": []}):
                status, _, body = site.request("GET", "/api/qr")
            self.assertEqual(status, 404)
            self.assertIn("Wi-Fi", body)
        finally:
            site.close()


class CopyPageTests(unittest.TestCase):
    """A browser opening a push URL (tapping the QR link) gets a page to copy it from."""
    BROWSER = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}

    def test_hosted_push_url_in_a_browser(self):
        site = HostedServer()
        try:
            code = site.new_room()
            status, headers, body = site.request("GET", f"/data/{code}", headers=self.BROWSER)
            self.assertEqual(status, 200)
            self.assertIn("text/html", headers["Content-Type"])
            self.assertIn(f'value="{PUBLIC_URL}/data/{code}"', body)
            self.assertIn(">Copy</button>", body)
            self.assertIn("Sensor Logger", body)
            # Looks like the app: same stylesheet, header with the brand, URL in a card.
            self.assertIn('href="/dashboard.css"', body)
            self.assertIn('<header class="site">', body)
            self.assertIn('class="brand"', body)
            self.assertIn('class="card message-card"', body)
            # Apps and scripts that do not ask for a web page still get the short message.
            self.assertIn("application/json", site.request("GET", f"/data/{code}")[1]["Content-Type"])
            status, _, body = site.request("GET", "/data/zzzzzzzz", headers=self.BROWSER)
            self.assertEqual(status, 404)
            self.assertIn("This session ended", body)
        finally:
            site.close()

    def test_copy_page_does_not_take_a_slot(self):
        site = HostedServer()
        try:
            for _ in range(6):
                code = site.new_room()
                self.assertEqual(site.request("GET", f"/data/{code}", headers=self.BROWSER)[0], 200)
            self.assertEqual(site.request("GET", "/")[0], 302)
        finally:
            site.close()

    def test_laptop_push_url_in_a_browser(self):
        site = HostedServer(public_url=None, live_server=LiveServer(None))
        try:
            status, headers, body = site.request(
                "GET", "/data", headers={**self.BROWSER, "Host": "192.168.1.20:8000"})
            self.assertEqual(status, 200)
            self.assertIn("text/html", headers["Content-Type"])
            self.assertIn('value="http://192.168.1.20:8000/data"', body)
            self.assertIn("application/json", site.request("GET", "/data")[1]["Content-Type"])
        finally:
            site.close()


class FeedbackLinkTests(unittest.TestCase):
    FORM = "https://forms.gle/example123"

    def test_setup_gives_feedback_link_in_both_modes(self):
        hosted = HostedServer(feedback_url=self.FORM)
        laptop = HostedServer(public_url=None, live_server=LiveServer(None), feedback_url=self.FORM)
        try:
            code = hosted.new_room()
            data = json.loads(hosted.request("GET", f"/api/setup?room={code}")[2])
            self.assertEqual(data["feedback_url"], self.FORM)
            self.assertEqual(json.loads(laptop.request("GET", "/api/setup")[2])["feedback_url"], self.FORM)
        finally:
            hosted.close()
            laptop.close()

    def test_no_link_when_unset_or_not_a_web_address(self):
        from src.sensor_logger_live import clean_feedback_url
        for bad in (None, "", "  ", "javascript:alert(1)", "forms.gle/x", "ftp://x"):
            self.assertIsNone(clean_feedback_url(bad), bad)
        self.assertEqual(clean_feedback_url(f" {self.FORM} "), self.FORM)
        site = HostedServer()
        try:
            code = site.new_room()
            self.assertIsNone(json.loads(site.request("GET", f"/api/setup?room={code}")[2])["feedback_url"])
        finally:
            site.close()


class HostedTimingTests(unittest.TestCase):
    def test_streaming_keeps_room_alive(self):
        now = [0.0]
        site = HostedServer(RoomRegistry(lambda: LiveServer(None), clock=lambda: now[0]))
        try:
            code = site.new_room()
            now[0] += 1700
            self.assertEqual(site.request("POST", f"/data/{code}", batch(count=10))[0], 200)
            now[0] += 1700
            self.assertEqual(site.request("GET", f"/api/status?room={code}")[0], 200)
        finally:
            site.close()


class LaptopModeTests(unittest.TestCase):
    def test_laptop_setup_reports_mode(self):
        site = HostedServer(public_url=None, live_server=LiveServer(None))
        try:
            status, _, body = site.request("GET", "/api/setup")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["mode"], "laptop")
        finally:
            site.close()



class RoomFactoryTests(unittest.TestCase):
    def test_room_factory_shares_models(self):
        from src.live_postprocess import UCI_FROM_BELT_MOUNT
        from src.sensor_logger_live import make_room_factory
        import numpy as np
        models = [object(), object()]
        factory = make_room_factory(models, "LSTM", stride=25, vote_windows=4, dwell_windows=2)
        first, second = factory(), factory()
        self.assertIs(first.models[0], second.models[0])
        self.assertIsNone(first.debug_dir)
        self.assertEqual((first.stride, first.vote_windows, first.dwell_windows), (25, 4, 2))
        first.rotation = np.eye(3)
        np.testing.assert_array_equal(second.rotation, UCI_FROM_BELT_MOUNT)


class ContainerDependencyTests(unittest.TestCase):
    def test_live_prediction_needs_only_container_packages(self):
        """Live inference must not import the training-only packages."""
        import subprocess
        import os
        import sys
        from pathlib import Path
        script = """
import sys
for name in ("sklearn", "pandas", "matplotlib", "seaborn", "optuna", "wandb"):
    sys.modules[name] = None  # importing any of these now fails
import numpy as np
import torch
from src.model import build_model
from src.sensor_logger_live import LiveServer
models = [build_model("lstm", hidden_channels=8).eval() for _ in range(2)]
scores = LiveServer(models).predict_windows(np.zeros((1, 128, 9), dtype=np.float32))
assert scores.shape == (1, 6), scores.shape
print("ok")
"""
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True,
                                text=True, timeout=120, env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])})
        self.assertEqual(result.returncode, 0, result.stderr[-800:])
        self.assertIn("ok", result.stdout)

if __name__ == "__main__":
    unittest.main()
