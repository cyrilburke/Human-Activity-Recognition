"""Local HTTP Push server and dashboard for Sensor Logger by Choi Tsz Hei.

Enable calibrated Accelerometer, Gravity, Gyroscope at 50 Hz and Standardise
Units & Frames in the phone app. This is a local test server, not deployment code.
"""
import argparse
import html
import io
from bisect import bisect_left
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import socket
import threading
import time

import numpy as np
import segno
import torch

import yaml

from src.dataset import CLASS_NAMES, WINDOW_SIZE
from src.inference import load_model, predict_probabilities, predict_soft_average
from src.live_models import DEFAULT_MODEL_CONFIG, LiveModelRegistry, load_registry
from src.live_rooms import RoomRegistry, RoomsFull, normalize_room_code
from src.live_postprocess import (MOUNT_MESSAGES, UCI_FROM_BELT_MOUNT, LabelSmoother,
                                  classify_mount, is_phone_at_rest, standing_calibration,
                                  to_model_frame, window_motion_stats)

SENSORS = ("accelerometer", "gravity", "gyroscope")
STEP_NS = 20_000_000
MAX_GAP_NS = 100_000_000
MAX_BODY = 2_000_000
SAMPLE_HZ = 50
HISTORY_LENGTH = 40
REST_LABEL = "Phone at rest"
DEBUG_EVERY_WINDOWS = 10  # One saved window per 5 s at stride 25
DEBUG_MAX_SAVES = 120
MODEL_LABELS = {"lstm_soft": "LSTM", "cnn": "CNN"}


def parse_batch(message):
    """Validate an entire batch before changing any session state."""
    if not isinstance(message, dict) or not isinstance(message.get("payload"), list):
        raise ValueError("Expected a Sensor Logger object with a payload array")
    groups = {name: [] for name in SENSORS}
    for record in message["payload"]:
        if not isinstance(record, dict):
            raise ValueError("Every payload entry must be an object")
        name = record.get("name")
        if name not in SENSORS:
            continue
        try:
            raw_time = record["time"]
            timestamp = int(raw_time)
            if isinstance(raw_time, bool) or timestamp < 10**17 or timestamp > 10**20:
                raise ValueError("time must be UNIX epoch nanoseconds")
            if isinstance(raw_time, float) and not raw_time.is_integer():
                raise ValueError("time must be integer nanoseconds")
            vector = np.asarray([float(record["values"][axis]) for axis in "xyz"],
                                dtype=np.float64)
            if not np.isfinite(vector).all() or np.any(np.abs(vector) > 1e6):
                raise ValueError("sensor values must be finite physical measurements")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid {name} record: {exc}") from exc
        groups[name].append((timestamp, vector))
    return groups


class AlignedWindows:
    """Align three independently timestamped sensors to an integer 50 Hz grid."""

    def __init__(self, stride=50):
        if stride < 1:
            raise ValueError("stride must be positive")
        self.stride = stride
        self.data = {name: [] for name in SENSORS}
        self.window = deque(maxlen=WINDOW_SIZE)
        self.count = 0
        self.next_time = None
        self.resets = 0

    def clear_window(self):
        self.window.clear()
        self.count = 0
        self.resets += 1

    def add(self, groups):
        for name in SENSORS:
            # Merge boundary readings; duplicate timestamps never add grid samples.
            merged = dict(self.data[name])
            merged.update(groups[name])
            self.data[name] = sorted(merged.items())[-1000:]
        if any(not self.data[name] for name in SENSORS):
            return []
        first = max(self.data[name][0][0] for name in SENSORS)
        last = min(self.data[name][-1][0] for name in SENSORS)
        if self.next_time is None:
            self.next_time = first
        elif self.next_time < first:
            self.clear_window()
            self.next_time = first
        timestamps = {name: [item[0] for item in self.data[name]] for name in SENSORS}
        ready = []
        while self.next_time <= last:
            values = {}
            jump_to = self.next_time
            for name in SENSORS:
                rows = self.data[name]
                index = bisect_left(timestamps[name], self.next_time)
                right_time, right_value = rows[index]
                if right_time == self.next_time:
                    values[name] = right_value
                else:
                    left_time, left_value = rows[index - 1]
                    if right_time - left_time > MAX_GAP_NS:
                        jump_to = max(jump_to, right_time)
                        continue
                    weight = (self.next_time - left_time) / (right_time - left_time)
                    values[name] = left_value + weight * (right_value - left_value)
            if jump_to > self.next_time:
                # Never synthesize an activity window across a sensor outage.
                self.clear_window()
                self.next_time = jump_to
                ready.clear()
                continue
            body, gravity, gyro = (values[name] for name in SENSORS)
            # Sensor Logger's calibrated phone values are already m/s² and rad/s.
            self.window.append(np.concatenate((body + gravity, body, gyro)).astype(np.float32))
            self.count += 1
            if self.count >= WINDOW_SIZE and (self.count - WINDOW_SIZE) % self.stride == 0:
                ready.append(np.asarray(self.window, dtype=np.float32)[None, :, :])
            self.next_time += STEP_NS
        # Retain two seconds for measured rates and cross-batch interpolation.
        cutoff = self.next_time - 2_000_000_000
        for name in SENSORS:
            rows = self.data[name]
            index = max(0, bisect_left(timestamps[name], cutoff) - 1)
            self.data[name] = rows[index:]
        return ready

    def rates(self):
        result = {}
        for name, rows in self.data.items():
            recent = rows[-101:]
            result[name] = ((len(recent) - 1) * 1e9 / (recent[-1][0] - recent[0][0])
                            if len(recent) > 1 else 0.0)
        return result


def seconds_to_windows(seconds, stride):
    """Convert a smoothing span in seconds to a count of stride-spaced windows."""
    return max(1, round(seconds * SAMPLE_HZ / stride))


class LiveServer:
    def __init__(self, models, stride=50, model_name="HAR model", active_model_id="lstm_soft",
                 vote_windows=4, dwell_windows=2, debug_dir=None):
        self.registry = models if isinstance(models, LiveModelRegistry) else None
        if self.registry is not None:
            active_model_id = self.registry.default
            entry = self.registry.entries[active_model_id]
            models, model_name = entry["models"], entry["label"]
        # One model = debug/single path; two+ = soft-average specialists.
        if not isinstance(models, (list, tuple)):
            models = [models]
        self.models = list(models)
        self.model = self.models[0] if self.models else None  # tests / legacy alias
        self.model_name = model_name
        self.stride = stride
        self.sessions = {}
        self.lock = threading.Lock()
        # Without a registry (tests, debugging) the server offers only the model it was given.
        self.available_models = (self.registry.available() if self.registry else
                                 [{"id": active_model_id,
                                   "label": MODEL_LABELS.get(active_model_id, active_model_id),
                                   "available": True}])
        self.active_model_id = active_model_id
        self.vote_windows = max(1, int(vote_windows))
        self.dwell_windows = max(1, int(dwell_windows))
        self.debug_dir = Path(debug_dir) if debug_dir else None
        # Phone axes -> model axes: fixed belt-mount remap until a standing calibration.
        self.rotation = UCI_FROM_BELT_MOUNT.copy()
        self.calibration = None

    def new_smoother(self):
        return LabelSmoother(self.vote_windows, self.dwell_windows)

    def set_active_model(self, model_id):
        for item in self.available_models:
            if item["id"] != model_id:
                continue
            if not item.get("available", False):
                raise ValueError(item.get("reason", "Model not available"))
            with self.lock:
                if self.active_model_id == model_id:
                    return item
                self.active_model_id = model_id
                if self.registry:
                    entry = self.registry.entries[model_id]
                    self.models = list(entry["models"])
                    self.model = self.models[0]
                    self.model_name = entry["label"]
                for session in self.sessions.values():
                    session["smoother"].reset()
                    session["result"] = {key: value for key, value in session.get("result", {}).items()
                                         if key in ("status", "buffer_samples", "source_hz",
                                                    "missing_sensors", "window_resets")}
                    for key in ("history", "prediction", "prediction_seen"):
                        session.pop(key, None)
            return item
        raise ValueError(f"Unknown model id: {model_id}")

    def predict_windows(self, windows):
        """Class probabilities for a (k, 128, 9) batch: one row per window."""
        if self.registry:
            return self.registry.predict(self.active_model_id, windows)
        if len(self.models) == 1:
            return predict_probabilities(self.models[0], windows)
        return predict_soft_average(self.models, windows)

    def predict_window(self, window):
        return self.predict_windows(window)[0]

    def smoothing_info(self):
        hop = self.stride / SAMPLE_HZ
        return {"vote_windows": self.vote_windows, "dwell_windows": self.dwell_windows,
                "hop_seconds": hop, "vote_seconds": self.vote_windows * hop,
                "dwell_seconds": self.dwell_windows * hop}

    def calibration_info(self):
        if self.calibration is None:
            return {"calibrated": False, "degrees": None, "at": None}
        return {"calibrated": True, **self.calibration}

    def calibrate(self, device=None, recording=None):
        """Use the newest full window of a live recording as the standing reference."""
        with self.lock:
            now = time.monotonic()
            if device and recording:
                session = self.sessions.get((str(device), str(recording)))
            else:
                live = [item for item in self.sessions.values() if now - item["seen"] <= 5]
                session = max(live, key=lambda item: item["seen"]) if live else None
            if session is None or now - session["seen"] > 5:
                raise ValueError("No live phone data. Start recording in Sensor Logger first.")
            window = session["windows"].window
            if len(window) < WINDOW_SIZE:
                raise ValueError("Still filling the first window. Try again in 3 seconds.")
            rotation, degrees = standing_calibration(np.asarray(window))
            self.rotation = rotation
            self.calibration = {"degrees": round(degrees, 1), "at": time.time()}
            for item in self.sessions.values():
                # Votes cast in the old frame would hold the old label for 2 s.
                item["smoother"].reset()
            return self.calibration_info()

    def snapshot(self):
        """Copy bounded session state under the same lock used by inference."""
        with self.lock:
            now = time.monotonic()
            sessions = []
            for (device, recording), session in self.sessions.items():
                age = now - session["seen"]
                sessions.append({"device": device, "recording": recording,
                                 "age_seconds": round(age, 1), "stale": age > 5,
                                 "prediction_age_seconds": now - session.get("prediction_seen", now - 999),
                                 **session.get("result", {}),
                                 "history": list(session.get("history", []))})
            return {"model": self.model_name, "classes": CLASS_NAMES,
                    "window_size": WINDOW_SIZE, "stride": self.stride,
                    "active_model_id": self.active_model_id,
                    "available_models": list(self.available_models),
                    "smoothing": self.smoothing_info(),
                    "calibration": self.calibration_info(),
                    "sessions": sessions}

    def process(self, message):
        groups = parse_batch(message)
        if not any(groups.values()):
            return {"status": "connected", "message": "HTTP works. Start recording with "
                    "Accelerometer, Gravity and Gyroscope enabled."}
        key = tuple(str(message.get(name, "")) for name in ("deviceId", "sessionId"))
        if not all(key):
            raise ValueError("Motion batches need deviceId and sessionId")
        message_id = message.get("messageId")
        if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id < 0:
            raise ValueError("Motion batches need a nonnegative integer messageId")
        with self.lock:
            now = time.monotonic()
            if key not in self.sessions:
                if len(self.sessions) >= 8:
                    oldest = min(self.sessions, key=lambda item: self.sessions[item]["seen"])
                    del self.sessions[oldest]
                self.sessions[key] = {"windows": AlignedWindows(self.stride), "id": -1, "seen": now,
                                      "smoother": self.new_smoother()}
                print("New phone recording connected. Filling 128-sample window...", flush=True)
            session = self.sessions[key]
            if message_id <= session["id"]:
                return {"status": "ignored", "message": "Duplicate or out-of-order batch"}
            if now - session["seen"] > 5:
                session["windows"] = AlignedWindows(self.stride)
                session["smoother"].reset()
                session.pop("prediction", None)
                print("Stream resumed after a pause; refilling window.", flush=True)
            session["seen"], session["id"] = now, message_id
            windows = session["windows"]
            resets_before = windows.resets
            ready = windows.add(groups)
            if windows.resets > resets_before:
                # Votes from before a sensor gap describe a different stretch of motion.
                session["smoother"].reset()
                session.pop("prediction", None)
            rates = windows.rates()
            missing = [name for name in SENSORS if not windows.data[name]]
            response = {"status": "receiving", "buffer_samples": len(windows.window),
                        "source_hz": rates, "missing_sensors": missing,
                        "window_resets": windows.resets}
            rates_text = " / ".join(f"{rates[name]:.1f}" for name in SENSORS)
            if missing:
                print("Enable missing sensors: " + ", ".join(missing), flush=True)
            else:
                print(f"Sensor Hz (accel/gravity/gyro): {rates_text} | "
                      f"buffer {len(windows.window)}/128", flush=True)
                if windows.resets > resets_before:
                    print("Sensor gap detected; discarded the interrupted window.", flush=True)
                if any(len(windows.data[name]) > 25 and not 45 <= rates[name] <= 55
                       for name in SENSORS):
                    print("Check sampling settings: each motion sensor should be near 50 Hz.", flush=True)
            if ready:
                # Every complete window votes, in order; the newest one is shown as "raw".
                batch = np.concatenate(ready, axis=0)
                all_scores = self.predict_windows(to_model_frame(batch, self.rotation))
                history = session.setdefault("history", deque(maxlen=HISTORY_LENGTH))
                for window, scores in zip(ready, all_scores):
                    display, mount = self.interpret_window(session["smoother"], window, scores)
                    best = int(scores.argmax())
                    history.append({"activity": CLASS_NAMES[best], "score": float(scores[best]),
                                    "display": display["activity"], "time": time.time()})
                    self.save_debug_window(session, window, scores, display)
                response.update(activity=CLASS_NAMES[best], score=float(scores[best]),
                                probabilities={name: float(value) for name, value in zip(CLASS_NAMES, scores)},
                                display=display, mount=mount)
                session["prediction"] = {key: response[key] for key in
                                         ("activity", "score", "probabilities", "display", "mount")}
                session["prediction"]["predicted_at"] = time.time()
                session["prediction_seen"] = time.monotonic()
                mean = window[0].mean(axis=0)
                total_mean, body_mean, gyro_mean = mean[0:3], mean[3:6], mean[6:9]
                grav_mean = total_mean - body_mean
                print(f"Activity: {CLASS_NAMES[best]} | model score {scores[best]:.3f} | "
                      f"shown {display['activity']} ({display['votes']}/{display['window']} votes) | "
                      f"mount {mount['state']}", flush=True)
                short = ("W", "WU", "WD", "Sit", "Stand", "Lie")
                print(
                    "  probs "
                    + " ".join(f"{label}={scores[i]:.2f}" for i, label in enumerate(short)),
                    flush=True,
                )
                print(
                    "  mean total "
                    + np.array2string(total_mean, precision=2, suppress_small=True)
                    + " body "
                    + np.array2string(body_mean, precision=2, suppress_small=True)
                    + " grav* "
                    + np.array2string(grav_mean, precision=2, suppress_small=True)
                    + " gyro "
                    + np.array2string(gyro_mean, precision=2, suppress_small=True),
                    flush=True,
                )
            session["result"] = {**response, **session.get("prediction", {})}
            return response

    def save_debug_window(self, session, window, scores, display):
        """Keep one raw phone-frame window every few seconds for offline checks."""
        count = session["debug_count"] = session.get("debug_count", 0) + 1
        saves = session.get("debug_saves", 0)
        if self.debug_dir is None or saves >= DEBUG_MAX_SAVES or (count - 1) % DEBUG_EVERY_WINDOWS:
            return
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        label = display["activity"].replace(" ", "_").lower()
        path = self.debug_dir / f"window_{int(time.time())}_{count:04d}_{label}.npz"
        np.savez_compressed(path, window=window.astype(np.float32),
                            rotation=self.rotation.astype(np.float32),
                            probabilities=scores.astype(np.float32),
                            class_names=np.asarray(CLASS_NAMES), shown=display["activity"])
        session["debug_saves"] = saves + 1

    def interpret_window(self, smoother, window, scores):
        """Turn one window's probabilities into the label the dashboard shows."""
        stats = window_motion_stats(window[0])
        mount_state = classify_mount(stats["gravity"])
        mount = {"state": mount_state, "message": MOUNT_MESSAGES[mount_state],
                 "gravity": [round(float(value), 2) for value in stats["gravity"]]}
        if is_phone_at_rest(window[0]):
            # A still, flat phone looks like UCI lying; do not call it a person lying down.
            smoother.reset()
            return {"activity": REST_LABEL, "state": "rest", "score": None,
                    "votes": 0, "window": 0, "pending": None}, mount
        smoothed = smoother.update(scores)
        pending = smoothed["pending"]
        return {"activity": CLASS_NAMES[smoothed["index"]], "state": "model",
                "score": smoothed["score"], "votes": smoothed["votes"],
                "window": smoothed["window"],
                "pending": CLASS_NAMES[pending] if pending is not None else None}, mount


SESSION_ENDED = "This session ended. Open the site again for a new link."
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
          "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
          "/phone-mount.svg": ("phone-mount.svg", "image/svg+xml")}


def app_page(title, content):
    """A small page in the app's look: same stylesheet, header and card as the dashboard."""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Motion Lab: {title}</title><link rel="stylesheet" href="/dashboard.css"></head>'
            '<body class="message-page"><header class="site"><span class="brand">'
            '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 17h5l3-8 5 15 4-11 3 4h6"/></svg>'
            '<span>Motion Lab</span></span>'
            '<span class="course">EGR 444, Human Activity Recognition</span></header>'
            f'<main class="message"><section class="card message-card"><h1>{title}</h1>{content}'
            '</section></main></body></html>')


def copy_page(push_url):
    """What a browser shows at a push URL (tapping the QR link): the URL and a Copy button."""
    value = html.escape(push_url, quote=True)
    return app_page("Your push URL", (
        '<p>Copy it. In Sensor Logger, open Settings, then Data Streaming → HTTP Push, '
        'and paste it into Push URL.</p>'
        f'<div class="copy-row"><input id="push-url" readonly spellcheck="false" value="{value}">'
        '<button id="copy" class="button" type="button">Copy</button></div>'
        '<p id="copy-result" class="hint" role="status"></p>'
        '<script>'
        "const input = document.getElementById('push-url'), result = document.getElementById('copy-result');"
        "document.getElementById('copy').addEventListener('click', async () => {"
        "  try { await navigator.clipboard.writeText(input.value); result.textContent = 'Copied. Paste it into Sensor Logger.'; }"
        # Plain-http pages (laptop mode) have no clipboard API: select and use the old copy command.
        "  catch { input.focus(); input.setSelectionRange(0, input.value.length);"
        "    result.textContent = document.execCommand('copy') ? 'Copied. Paste it into Sensor Logger.'"
        "      : 'Selected. Copy it from the menu.'; }"
        "});"
        '</script>'))


def message_page(title, message, link_text):
    """Small page for the hosted 'full' and 'session ended' answers."""
    return app_page(title, f'<p>{message}</p><p><a class="button" href="/">{link_text}</a></p>')


def qr_svg(url):
    """QR code for url as an SVG, black on white so phone cameras read it on any theme."""
    out = io.BytesIO()  # a standalone file (served to <img>), so it keeps its xmlns
    segno.make(url, error="m").save(out, kind="svg", scale=1, border=2, dark="#000",
                                    light="#fff", omitsize=True, xmldecl=False)
    return out.getvalue().decode("utf-8")


def clean_feedback_url(raw):
    """The feedback form address, or None unless it is an http(s) web address."""
    url = (raw or "").strip()
    return url if url.startswith(("https://", "http://")) and len(url) > len("https://") else None


def make_handler(live_server, rooms=None, public_url=None, feedback_url=None):
    """Laptop mode serves one live server; hosted mode (rooms given) gives each visitor a room."""
    hosted = rooms is not None
    public_url = (public_url or "").rstrip("/")
    feedback_url = clean_feedback_url(feedback_url)
    ended = {"error": SESSION_ENDED, "session_ended": True}

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *args):
            pass

        def reply(self, code, data):
            content = json.dumps(data, allow_nan=False).encode("utf-8")
            self.send(code, content, "application/json")

        def send(self, code, content, content_type, headers=()):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

        def send_asset(self, path):
            filename, content_type = ASSETS[path]
            self.send(200, (Path(__file__).parent / "web" / filename).read_bytes(), content_type)

        def send_page(self, code, title, message, link_text):
            self.send(code, message_page(title, message, link_text).encode("utf-8"),
                      "text/html; charset=utf-8")

        def wants_page(self):
            """A browser asks for HTML; Sensor Logger and scripts do not."""
            return "text/html" in self.headers.get("Accept", "")

        def query_room(self):
            return parse_qs(urlsplit(self.path).query).get("room", [None])[0]

        def resolve(self, code, touch=True):
            """The live server a request talks to, or None if its room is gone."""
            return rooms.get(code, touch=touch) if hosted else live_server

        def do_GET(self):
            try:
                self.get_response()
            except RoomsFull:
                self.reply(503, {"error": "Motion Lab is full right now. Try again in a minute."})

        def get_response(self):
            path = urlsplit(self.path).path
            if hosted and path == "/":
                try:
                    code, _ = rooms.create()
                except RoomsFull:
                    self.send_page(503, "Motion Lab is full right now",
                                   f"Up to {rooms.max_active} people can use it at once. "
                                   "Try again in a minute.", "Try again")
                    return
                self.send(302, b"", "text/plain", [("Location", f"/r/{code}")])
                return
            if hosted and path.startswith("/r/"):
                # Loading the page does not claim a slot: link previews fetch it too.
                if rooms.get(path[len("/r/"):], touch=False) is None:
                    self.send_page(404, "This session ended", "Open the site again for a new link.",
                                   "Start a new session")
                else:
                    self.send_asset("/")
                return
            if path in ASSETS:
                self.send_asset(path)
                return
            if path == "/api/status":
                # A hidden tab polls with touch=0, so a forgotten tab does not hold a slot.
                touch = parse_qs(urlsplit(self.path).query).get("touch", ["1"])[0] != "0"
                target = self.resolve(self.query_room(), touch)
                if target is None:
                    self.reply(404, ended)
                    return
                self.reply(200, target.snapshot())
                return
            if path == "/api/setup":
                if hosted:
                    code = normalize_room_code(self.query_room())
                    if rooms.get(code) is None:
                        self.reply(404, ended)
                        return
                    push_url = f"{public_url}/data/{code}"
                    self.reply(200, {"mode": "hosted", "push_url": push_url, "push_urls": [push_url],
                                     "wifi_ip": None, "lan_ips": [], "phone_page_url": None,
                                     "port": None, "feedback_url": feedback_url})
                    return
                self.reply(200, {**laptop_setup(self.server.server_port),
                                 "feedback_url": feedback_url})
                return
            if path == "/api/qr":
                # The QR code holds the push URL: the phone's camera offers to copy it, and
                # tapping it opens the copy page below.
                if hosted:
                    code = normalize_room_code(self.query_room())
                    if rooms.get(code, touch=False) is None:
                        self.reply(404, ended)
                        return
                    url = f"{public_url}/data/{code}"
                else:
                    url = (laptop_setup(self.server.server_port).get("push_urls") or [None])[0]
                    if not url:
                        self.reply(404, {"error": "No Wi-Fi address found, so there is no QR code."})
                        return
                self.send(200, qr_svg(url).encode("utf-8"), "image/svg+xml")
                return
            if hosted:
                if path == "/health":
                    self.reply(200, {"status": "ready", "message": "Motion Lab is reachable."})
                elif path.rstrip("/") == "/data":
                    self.reply(404, {"error": "Open the site to get your personal push URL."})
                elif path.startswith("/data/") and rooms.get(path[len("/data/"):], touch=False):
                    if self.wants_page():
                        code = normalize_room_code(path[len("/data/"):])
                        self.send(200, copy_page(f"{public_url}/data/{code}").encode("utf-8"),
                                  "text/html; charset=utf-8")
                    else:
                        self.reply(200, {"status": "ready", "message": "This is your personal push URL. "
                                        "Paste it into HTTP Push in Sensor Logger."})
                elif path.startswith("/data/"):
                    if self.wants_page():
                        self.send_page(404, "This session ended", "Open the site again for a new link.",
                                       "Start a new session")
                    else:
                        self.reply(404, ended)
                else:
                    self.reply(404, {"error": "Page not found. Open the site's home page."})
                return
            if self.path not in ("/", "/health", "/data"):
                self.reply(404, {"error": "Use /data for Sensor Logger HTTP Push"})
                return
            if self.path == "/data" and self.wants_page():
                # The phone reached this address, so it is the push URL to copy.
                host = self.headers.get("Host") or f"localhost:{self.server.server_port}"
                self.send(200, copy_page(f"http://{host}/data").encode("utf-8"),
                          "text/html; charset=utf-8")
                return
            self.reply(200, {"status": "ready", "message": "Laptop server is reachable. "
                            "Set Sensor Logger HTTP Push to this server's /data URL."})

        def do_POST(self):
            path = urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > MAX_BODY:
                    self.reply(413, {"error": "Keep only motion sensors enabled; batch exceeds 2 MB"})
                    return
                raw = self.rfile.read(length)
                if path in ("/api/calibrate", "/api/model"):
                    payload = json.loads(raw) if raw.strip() else {}
                    if not isinstance(payload, dict):
                        raise ValueError("Body must be a JSON object")
                    target = self.resolve(payload.get("room"))
                    if target is None:
                        self.reply(404, ended)
                        return
                    if path == "/api/calibrate":
                        self.reply(200, target.calibrate(payload.get("device"), payload.get("recording")))
                        return
                    model_id = payload.get("id")
                    if not isinstance(model_id, str) or not model_id:
                        self.reply(400, {"error": "Body must include string field id"})
                        return
                    selected = target.set_active_model(model_id)
                    self.reply(200, {"active_model_id": selected["id"],
                                     "label": selected["label"]})
                    return
                if hosted:
                    if path.rstrip("/") == "/data":
                        self.reply(404, {"error": "Open the site to get your personal push URL."})
                        return
                    target = rooms.get(path[len("/data/"):]) if path.startswith("/data/") else None
                    if target is None:
                        self.reply(404, ended)
                        return
                else:
                    if path != "/data":
                        self.reply(404, {"error": "Push URL must end with /data"})
                        return
                    target = live_server
                # Accept empty connectivity probes without treating them as samples.
                message = json.loads(raw) if raw.strip() else {"payload": []}
                if message == {}:
                    message = {"payload": []}
                response = target.process(message)
                self.reply(200, response)
            except RoomsFull:
                self.reply(503, {"error": "Motion Lab is full right now. Try again in a minute."})
            except (ValueError, TypeError, UnicodeError) as exc:
                print(f"Rejected batch: {exc}", flush=True)
                self.reply(400, {"error": str(exc)})
            except (ConnectionError, TimeoutError):
                print("Phone request disconnected or timed out.", flush=True)

    return Handler


def laptop_setup(port):
    """Wi-Fi addresses the phone can reach this laptop on."""
    addresses = set()
    preferred = None
    try:
        # UDP connect selects the default-route interface without sending data.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            preferred = probe.getsockname()[0]
            addresses.add(preferred)
    except OSError:
        pass
    try:
        addresses.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    lan_ips = [ip for ip in sorted(addresses, key=lambda ip: (ip != preferred, ip))
               if not ip.startswith("127.")]
    wifi_ip = preferred if preferred and not preferred.startswith("127.") else (
        lan_ips[0] if lan_ips else None)
    urls = [f"http://{address}:{port}/data" for address in lan_ips]
    return {
        "mode": "laptop",
        "wifi_ip": wifi_ip,
        "port": port,
        "lan_ips": lan_ips,
        "phone_page_url": f"http://{wifi_ip}:{port}" if wifi_ip else None,
        "push_urls": urls,
    }


def make_room_factory(models, model_name, stride, vote_windows, dwell_windows):
    """Hosted mode: every room gets its own live server; all share the loaded models."""
    def factory():
        return LiveServer(models, stride, model_name, active_model_id="lstm_soft",
                            vote_windows=vote_windows, dwell_windows=dwell_windows, debug_dir=None)
    return factory


def load_live_models(ensemble_config=None, checkpoint=None):
    """Load one checkpoint, or the soft-average members of an ensemble config.

    Returns (models, model_id): "cnn" for a small CNN checkpoint, otherwise "lstm_soft".
    """
    if checkpoint:
        model, meta = load_model(checkpoint)
        print(f"Loaded single checkpoint: {checkpoint}", flush=True)
        return [model], "cnn" if meta["model_config"]["type"] == "small_cnn" else "lstm_soft"
    path = Path(ensemble_config)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    members = config.get("ensemble", {}).get("members") or []
    if len(members) < 2:
        raise ValueError(f"{path} must list at least two ensemble.members for soft-average live")
    models = []
    names = []
    for member in members:
        model, _ = load_model(member["checkpoint"])
        models.append(model)
        names.append(member.get("name", Path(member["checkpoint"]).parent.name))
        print(f"Loaded {names[-1]}: {member['checkpoint']}", flush=True)
    return models, "lstm_soft"


def build_live_registry(model_config, ensemble_config=None, checkpoint=None):
    """The deployment registry, with one entry swapped for --checkpoint / --ensemble-config.

    The swapped model becomes the default; the other model stays selectable.
    """
    registry = load_registry(model_config)
    if not (ensemble_config or checkpoint):
        return registry
    models, model_id = load_live_models(ensemble_config, checkpoint)
    entries = {name: {"label": entry["label"], "models": entry["models"]}
               for name, entry in registry.entries.items()}
    label = entries.get(model_id, {}).get("label", MODEL_LABELS.get(model_id, model_id))
    entries[model_id] = {"label": label, "models": models}
    return LiveModelRegistry(entries, model_id)


class BoundedHTTPServer(ThreadingHTTPServer):
    """Bound request threads and parsed sensor batches during traffic bursts."""
    daemon_threads = True

    def __init__(self, *args, max_requests=8, **kwargs):
        self.request_slots = threading.BoundedSemaphore(max_requests)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self.request_slots.acquire(blocking=False):
            try:
                request.settimeout(1)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                # Half-close before draining, so unread request bytes do not cause
                # a TCP reset that hides the 503 (notably on Windows).
                request.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + 0.25
                request.settimeout(0.05)
                while time.monotonic() < deadline and request.recv(8192):
                    pass
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.request_slots.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-config", default=DEFAULT_MODEL_CONFIG,
                        help="Registry of selectable deployment models")
    parser.add_argument("--ensemble-config", default=None,
                        help="Try other LSTM specialists: YAML with ensemble.members checkpoints. "
                             "Replaces the LSTM in the selector; the CNN stays")
    parser.add_argument("--checkpoint", default=None,
                        help="Try one checkpoint, e.g. a sweep winner. Replaces the CNN or LSTM "
                             "in the selector (by model type); the other stays")
    parser.add_argument("--stride", type=int, default=25,
                        help="Samples between predictions (25 = every 0.5 s at 50 Hz)")
    parser.add_argument("--vote-seconds", type=float, default=2.0,
                        help="Majority vote span for the shown label (0 = raw windows)")
    parser.add_argument("--dwell-seconds", type=float, default=1.0,
                        help="How long a new label must win the vote before it is shown (0 = immediate)")
    parser.add_argument("--debug-dir", default="outputs/live_debug",
                        help="Save one raw window every 5 s here for offline checks ('' to disable)")
    parser.add_argument("--public-url", default=os.environ.get("PUBLIC_URL", ""),
                        help="Hosted mode: the site's public address, e.g. https://motion-lab.fly.dev. "
                             "Gives each visitor a private room. Empty = laptop mode")
    parser.add_argument("--feedback-url", default=os.environ.get("FEEDBACK_URL", ""),
                        help="Form where people report issues; shown as 'Report an issue'. "
                             "Empty = no link")
    args = parser.parse_args()
    if args.stride < 1 or not 1 <= args.port <= 65535:
        parser.error("stride must be positive; port must be 1..65535")
    if min(args.vote_seconds, args.dwell_seconds) < 0:
        parser.error("vote and dwell seconds must be zero or positive")
    torch.set_num_threads(2)
    try:
        models = build_live_registry(args.model_config, args.ensemble_config, args.checkpoint)
        model_name = models.entries[models.default]["label"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Could not load model(s): {exc}\n")
    print("Sensor Logger: enable Accelerometer, Gravity, Gyroscope; set 50 Hz; "
          "turn Standardise Units & Frames ON. Use the default phone sensors (not Sensor Zoo).", flush=True)
    print("Prototype: phone placement and filtering require validation; scores are uncalibrated.", flush=True)
    print(f"Available models: {', '.join(models.entries)}", flush=True)
    vote_windows = seconds_to_windows(args.vote_seconds, args.stride)
    dwell_windows = seconds_to_windows(args.dwell_seconds, args.stride)
    public_url = args.public_url.strip().rstrip("/")
    live_server = LiveServer(models, args.stride, model_name, active_model_id="lstm_soft",
                             vote_windows=vote_windows, dwell_windows=dwell_windows,
                             debug_dir=None if public_url else (args.debug_dir or None))
    rooms = RoomRegistry(make_room_factory(models, model_name, args.stride, vote_windows,
                                           dwell_windows)) if public_url else None
    info = live_server.smoothing_info()
    print("Phone axes are remapped for the waist mount (front of the waist, screen out, "
          "cameras on your right). Calibrate while standing from the dashboard.", flush=True)
    print(f"Shown label: majority of last {info['vote_windows']} windows (~{info['vote_seconds']:g} s), "
          f"changes after {info['dwell_windows']} winning update(s) (~{info['dwell_seconds']:g} s). "
          f"Flat + still phone shows '{REST_LABEL}'.", flush=True)
    try:
        handler = (make_handler(None, rooms=rooms, public_url=public_url,
                                feedback_url=args.feedback_url) if rooms
                   else make_handler(live_server, feedback_url=args.feedback_url))
        with BoundedHTTPServer((args.host, args.port), handler) as server:
            if rooms:
                print(f"Hosted mode: open {public_url} (up to {rooms.max_active} people at once, "
                      f"each in a private room). Listening on port {args.port}.", flush=True)
            else:
                print(f"Listening on http://{args.host}:{args.port}/data", flush=True)
                print(f"Open dashboard: http://localhost:{args.port}", flush=True)
                print("On the phone use this laptop's Wi-Fi IPv4 address in place of 0.0.0.0. "
                      "Press Ctrl+C here to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    except OSError as exc:
        parser.exit(1, f"Could not start the server: {exc}\n")


if __name__ == "__main__":
    main()
