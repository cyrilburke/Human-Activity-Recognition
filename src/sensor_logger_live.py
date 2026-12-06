"""Local HTTP Push receiver and dashboard for Sensor Logger by Choi Tsz Hei.

Enable calibrated Accelerometer, Gravity, Gyroscope at 50 Hz and Standardise
Units & Frames in the phone app. This is a local test server, not deployment code.
"""
import argparse
from bisect import bisect_left
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np
import torch

from src.dataset import CLASS_NAMES, WINDOW_SIZE
from src.inference import load_model, predict_probabilities

SENSORS = ("accelerometer", "gravity", "gyroscope")
STEP_NS = 20_000_000
MAX_GAP_NS = 100_000_000
MAX_BODY = 2_000_000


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


class LiveReceiver:
    def __init__(self, model, stride=50, model_name="HAR model"):
        self.model = model
        self.model_name = model_name
        self.stride = stride
        self.sessions = {}
        self.lock = threading.Lock()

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
                self.sessions[key] = {"windows": AlignedWindows(self.stride), "id": -1, "seen": now}
                print("New phone recording connected. Filling 128-sample window...", flush=True)
            session = self.sessions[key]
            if message_id <= session["id"]:
                return {"status": "ignored", "message": "Duplicate or out-of-order batch"}
            if now - session["seen"] > 5:
                session["windows"] = AlignedWindows(self.stride)
                session.pop("prediction", None)
                print("Stream resumed after a pause; refilling window.", flush=True)
            session["seen"], session["id"] = now, message_id
            windows = session["windows"]
            resets_before = windows.resets
            ready = windows.add(groups)
            if windows.resets > resets_before:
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
                # Only show the newest complete window from this network batch.
                scores = predict_probabilities(self.model, ready[-1])[0]
                best = int(scores.argmax())
                response.update(activity=CLASS_NAMES[best], score=float(scores[best]),
                                probabilities={name: float(value) for name, value in zip(CLASS_NAMES, scores)})
                session["prediction"] = {key: response[key] for key in ("activity", "score", "probabilities")}
                session["prediction"]["predicted_at"] = time.time()
                session["prediction_seen"] = time.monotonic()
                session.setdefault("history", deque(maxlen=30)).append(
                    {"activity": CLASS_NAMES[best], "score": float(scores[best]), "time": time.time()})
                print(f"Activity: {CLASS_NAMES[best]} | model score {scores[best]:.3f}", flush=True)
            session["result"] = {**response, **session.get("prediction", {})}
            return response


def make_handler(receiver):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *args):
            pass

        def reply(self, code, data):
            content = json.dumps(data, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
                      "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8")}
            if path in assets:
                filename, content_type = assets[path]
                content = (Path(__file__).parent / "web" / filename).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
                return
            if path == "/api/status":
                self.reply(200, receiver.snapshot())
                return
            if path == "/api/setup":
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
                urls = [f"http://{address}:{self.server.server_port}/data"
                        for address in sorted(addresses, key=lambda ip: (ip != preferred, ip))
                        if not address.startswith("127.")]
                self.reply(200, {"push_urls": urls})
                return
            if self.path not in ("/", "/health", "/data"):
                self.reply(404, {"error": "Use /data for Sensor Logger HTTP Push"})
                return
            self.reply(200, {"status": "ready", "message": "Laptop receiver is reachable. "
                            "Set Sensor Logger HTTP Push to this server's /data URL."})

        def do_POST(self):
            if self.path != "/data":
                self.reply(404, {"error": "Push URL must end with /data"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > MAX_BODY:
                    self.reply(413, {"error": "Keep only motion sensors enabled; batch exceeds 2 MB"})
                    return
                raw = self.rfile.read(length)
                # Accept empty connectivity probes without treating them as samples.
                message = json.loads(raw) if raw.strip() else {"payload": []}
                if message == {}:
                    message = {"payload": []}
                response = receiver.process(message)
                self.reply(200, response)
            except (ValueError, TypeError, UnicodeError) as exc:
                print(f"Rejected batch: {exc}", flush=True)
                self.reply(400, {"error": str(exc)})
            except (ConnectionError, TimeoutError):
                print("Phone request disconnected or timed out.", flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default="outputs/lstm_s2_t37_seed444/best_model.pt")
    parser.add_argument("--stride", type=int, default=50)
    args = parser.parse_args()
    if args.stride < 1 or not 1 <= args.port <= 65535:
        parser.error("stride must be positive; port must be 1..65535")
    torch.set_num_threads(2)
    model, checkpoint = load_model(args.checkpoint)
    print(f"Loaded {checkpoint['model_config']['type']}: {args.checkpoint}", flush=True)
    print("Sensor Logger: enable Accelerometer, Gravity, Gyroscope; set 50 Hz; "
          "turn Standardise Units & Frames ON. Use the default phone sensors (not Sensor Zoo).", flush=True)
    print("Prototype: phone placement and filtering require validation; scores are uncalibrated.", flush=True)
    receiver = LiveReceiver(model, args.stride, f"{checkpoint['model_config']['type']} · {args.checkpoint}")
    try:
        with ThreadingHTTPServer((args.host, args.port), make_handler(receiver)) as server:
            print(f"Listening on http://{args.host}:{args.port}/data", flush=True)
            print(f"Open dashboard: http://localhost:{args.port}", flush=True)
            print("On the phone use this laptop's Wi-Fi IPv4 address in place of 0.0.0.0. "
                  "Press Ctrl+C here to stop.", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    except OSError as exc:
        parser.exit(1, f"Could not start receiver: {exc}\n")


if __name__ == "__main__":
    main()
