"""Legacy SensorLog TCP prototype, retained for reference.

The current project uses Sensor Logger by Choi Tsz Hei through HTTP Push.
Run src.sensor_logger_live for that app and the live dashboard. This older
adapter expects a different app's JSON protocol and is not used by the demo.

Prototype adapter: Apple Device Motion gravity separation is not UCI's filtering.
Axes remain in the phone coordinate frame; live accuracy requires validation.
"""
import argparse
import codecs
from collections import deque
import json
import socket
import time

import numpy as np
import torch

from src.dataset import CLASS_NAMES, WINDOW_SIZE
from src.inference import load_model, predict_probabilities


class JSONRecords:
    """Incrementally read objects, NDJSON, or an array of objects over TCP."""

    def __init__(self):
        self.buffer = ""
        self.utf8 = codecs.getincrementaldecoder("utf-8-sig")()
        self.decoder = json.JSONDecoder()

    def feed(self, chunk):
        self.buffer += self.utf8.decode(chunk)
        while True:
            self.buffer = self.buffer.lstrip(" \r\n\t[],")
            if not self.buffer:
                return
            if not self.buffer.startswith("{"):
                raise ValueError("Expected JSON objects. Select JSON format in SensorLog.")
            try:
                record, end = self.decoder.raw_decode(self.buffer)
            except json.JSONDecodeError:
                if len(self.buffer) > 1_000_000:
                    raise ValueError("Incomplete or invalid JSON exceeded 1 MB") from None
                return
            self.buffer = self.buffer[end:]
            yield record


def motion_sample(record):
    """Use a single Device Motion timestamp for all nine channels, in SI units."""
    timestamp = float(record["motionTimestamp_sinceReboot"])
    body = np.array([float(record[f"motionUserAcceleration{axis}"])
                     for axis in "XYZ"], dtype=np.float64)
    gravity = np.array([float(record[f"motionGravity{axis}"])
                        for axis in "XYZ"], dtype=np.float64)
    gyro = np.array([float(record[f"motionRotationRate{axis}"])
                     for axis in "XYZ"], dtype=np.float64)
    sample = np.concatenate(((body + gravity) * 9.80665, body * 9.80665, gyro))
    if not np.isfinite(timestamp) or timestamp <= 0 or not np.isfinite(sample).all():
        raise ValueError("Missing or non-finite Device Motion values")
    return timestamp, sample.astype(np.float32)


class MotionWindows:
    """Resample short timing jitter at 50 Hz; reset across gaps or clock resets."""

    def __init__(self, stride=25):
        if stride < 1:
            raise ValueError("stride must be positive")
        self.stride = stride
        self.reset()

    def reset(self):
        self.samples = deque(maxlen=WINDOW_SIZE)
        self.timestamps = deque(maxlen=101)
        self.previous = None
        self.next_time = None
        self.count = 0

    @property
    def source_hz(self):
        if len(self.timestamps) < 2:
            return 0.0
        return (len(self.timestamps) - 1) / (self.timestamps[-1] - self.timestamps[0])

    def add(self, timestamp, sample):
        if self.previous is not None:
            previous_time, previous_sample = self.previous
            if timestamp == previous_time:
                return []  # Filled-forward duplicate sensor reading.
            if timestamp < previous_time or timestamp - previous_time > 0.1:
                self.reset()
        self.timestamps.append(timestamp)
        windows = []
        if self.previous is None:
            self.next_time = timestamp
            previous_time, previous_sample = timestamp, sample
        else:
            previous_time, previous_sample = self.previous
        while self.next_time <= timestamp + 1e-8:
            weight = ((self.next_time - previous_time) / (timestamp - previous_time)
                      if timestamp > previous_time else 1.0)
            value = previous_sample + np.clip(weight, 0, 1) * (sample - previous_sample)
            self.samples.append(value.astype(np.float32))
            self.count += 1
            if self.count >= WINDOW_SIZE and (self.count - WINDOW_SIZE) % self.stride == 0:
                windows.append(np.asarray(self.samples, dtype=np.float32)[None, :, :])
            self.next_time += 0.02
        self.previous = timestamp, sample
        return windows


def receive(connection, model, stride=25):
    parser = JSONRecords()
    windows = MotionWindows(stride)
    last_status = 0.0
    last_valid = time.monotonic()
    last_issue = 0.0
    received_valid = False
    connection.settimeout(1.0)
    while True:
        try:
            chunk = connection.recv(65536)
        except socket.timeout:
            if time.monotonic() - last_valid >= 3:
                windows.reset()
                print("No fresh motion samples for 3 seconds; waiting and refilling buffer.", flush=True)
                last_valid = time.monotonic()
            continue
        if not chunk:
            print("Phone disconnected. Waiting for another connection.", flush=True)
            return
        for record in parser.feed(chunk):
            try:
                timestamp, sample = motion_sample(record)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                if time.monotonic() - last_issue > 3:
                    print(f"Cannot use record: {exc}. Enable Device Motion: user acceleration, "
                          "gravity, rotation rate, and timestamp.", flush=True)
                    last_issue = time.monotonic()
                continue
            if windows.previous is None or timestamp != windows.previous[0]:
                last_valid = time.monotonic()
            elif time.monotonic() - last_valid >= 3:
                windows.reset()
                print("Sensor timestamp stopped advancing; refilling buffer.", flush=True)
                last_valid = time.monotonic()
                continue
            if not received_valid:
                print("Receiving valid Device Motion samples. Filling 128-sample buffer...", flush=True)
                received_valid = True
            ready = windows.add(timestamp, sample)
            now = time.monotonic()
            if now - last_status >= 2:
                rate = windows.source_hz
                print(f"Motion rate: {rate:.1f} Hz | buffer: {len(windows.samples)}/128", flush=True)
                if len(windows.timestamps) >= 25 and not 45 <= rate <= 55:
                    print("Check SensorLog: set sampling to 50 Hz. Resampling does not "
                          "restore information missing from slow sampling.", flush=True)
                last_status = now
            for window in ready:
                if model is None:
                    continue
                scores = predict_probabilities(model, window)[0]
                best = int(scores.argmax())
                print(f"{CLASS_NAMES[best]:20s} | model score {scores[best]:.3f} "
                      f"| motion rate {windows.source_hz:.1f} Hz", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--checkpoint", help="Omit to check the stream without predictions")
    parser.add_argument("--stride", type=int, default=25, help="Predict every N resampled samples")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.stride < 1:
        parser.error("port must be 1..65535 and stride must be positive")
    torch.set_num_threads(2)
    model = None
    if args.checkpoint:
        model, checkpoint = load_model(args.checkpoint)
        print(f"Loaded {checkpoint['model_config']['type']}: {args.checkpoint}", flush=True)
        print("Prototype predictions: phone axes and Apple motion filtering need live validation. "
              "Scores are not calibrated confidence.", flush=True)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind((args.host, args.port))
            server.listen(1)
            print(f"Listening on {args.host}:{args.port} (TCP). In SensorLog choose Client, TCP, "
                  "JSON and 50 Hz; enter this computer's Wi-Fi IPv4 address.", flush=True)
            print("Keep SensorLog in the foreground. Press Ctrl+C here to stop.", flush=True)
            while True:
                connection, address = server.accept()
                print(f"Connected: {address[0]}", flush=True)
                with connection:
                    try:
                        receive(connection, model, args.stride)
                    except (ValueError, UnicodeError, OSError) as exc:
                        print(f"Stream stopped: {exc}. Waiting for reconnection.", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    except OSError as exc:
        parser.exit(1, f"Could not listen on {args.host}:{args.port}: {exc}\n")


if __name__ == "__main__":
    main()
