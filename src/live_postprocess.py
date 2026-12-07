"""App-level helpers for the live demo, applied around the unchanged model.

Before the model: rotate the phone's axes into the UCI layout (fixed remap for the
belt mount, plus an optional one-tap standing calibration).
After the model: majority vote + dwell for the shown label, a "Phone at rest" check,
and a plain-language mount check.
"""
from collections import Counter, deque

import numpy as np

# UCI phone axes, measured from the training data: x is up; y is forward (stairs lean
# and sitting tilt move gravity along it); z is sideways (walking sway, once per stride
# at ~0.8 Hz, is strongest there). So the UCI phone was worn on the side of the waist.
# Our belt mount (front of the belt, screen out, earpiece end on the wearer's right) has
# x up, y to the wearer's right, z forward. Remap: UCI x = x, UCI y = z, UCI z = -y.
# Without it the sit/stand hip tilt lands on an axis the model ignores, and UCI test
# windows fed through the front-mount layout drop to 54% standing / 44% walking recall.
UCI_FROM_BELT_MOUNT = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
# Mean gravity direction of UCI training "Standing" windows (in the UCI layout).
UCI_STANDING_DIRECTION = np.array([0.986, -0.166, -0.025]) / np.linalg.norm([0.986, -0.166, -0.025])
# Calibration needs a still window. UCI standing body-accel std is under 0.50 m/s^2 for
# 95% of windows and walking never drops below 1.16, so 0.5 rejects any walking.
CALIBRATE_MAX_BODY_STD = 0.5
CALIBRATE_MAX_GYRO_STD = 0.3

# Thresholds come from UCI HAR train/validation/test windows (m/s^2 and rad/s).
# Across ~10k UCI windows, including every lying window, the per-axis body-accel
# std never fell below 0.030 and gyro std never below 0.0028. A phone flat on a
# desk measured about 0.017 and 0.0015 at most, so the rest test sits in between.
REST_MAX_BODY_STD = 0.025
REST_MAX_GYRO_STD = 0.0025
REST_MIN_ABS_COS_Z = 0.9
# Fast path: the newest second alone, with stricter limits, so the label switches about
# 1 s after the phone is set down instead of 2.56 s. Over 1 s, UCI windows never go below
# 0.022 body and 0.0025 gyro together; desk seconds measured up to 0.020 and 0.0021.
REST_RECENT_SAMPLES = 50
REST_RECENT_MAX_BODY_STD = 0.02
REST_RECENT_MAX_GYRO_STD = 0.002
# UCI upright classes (walk/stairs/sit/stand) keep gravity within cos >= 0.66 of +X
# at the 5th percentile, so 0.7 flags clear mount mistakes without nagging while sitting.
MOUNT_MIN_COS_X = 0.7
MOUNT_MIN_COS_FLAT = 0.8
MOUNT_MIN_COS_PORTRAIT = 0.7
MIN_GRAVITY_NORM = 5.0

MOUNT_MESSAGES = {
    "upright": "Position OK.",
    "flipped": "Upside down. Turn it so the cameras are on your right.",
    "portrait": "Standing on its end. Turn it sideways, cameras on your right.",
    "flat": "Lying flat. Hold it upright at your waist, unless you are lying down.",
    "tilted": "Tilted. Straighten it: sideways at your waist, screen facing out.",
    "unknown": "Waiting for motion data.",
}


def window_motion_stats(window):
    """Mean gravity vector plus per-axis motion spread for one (128, 9) window."""
    window = np.asarray(window, dtype=np.float64).reshape(-1, 9)
    total, body, gyro = window[:, 0:3], window[:, 3:6], window[:, 6:9]
    gravity = (total - body).mean(axis=0)
    return {"gravity": gravity,
            "gravity_norm": float(np.linalg.norm(gravity)),
            "body_std": float(body.std(axis=0).max()),
            "gyro_std": float(gyro.std(axis=0).max())}


def classify_mount(gravity):
    """Name the phone orientation relative to the belt mount (phone +X up)."""
    gravity = np.asarray(gravity, dtype=np.float64)
    norm = float(np.linalg.norm(gravity))
    if norm < MIN_GRAVITY_NORM:
        return "unknown"
    cos_x, cos_y, cos_z = gravity / norm
    if cos_x >= MOUNT_MIN_COS_X:
        return "upright"
    if cos_x <= -MOUNT_MIN_COS_X:
        return "flipped"
    if abs(cos_z) >= MOUNT_MIN_COS_FLAT:
        return "flat"
    if abs(cos_y) >= MOUNT_MIN_COS_PORTRAIT:
        return "portrait"
    return "tilted"


def _flat_and_still(window, max_body_std, max_gyro_std):
    stats = window_motion_stats(window)
    if stats["gravity_norm"] < MIN_GRAVITY_NORM:
        return False
    cos_z = abs(stats["gravity"][2]) / stats["gravity_norm"]
    return (cos_z >= REST_MIN_ABS_COS_Z and stats["body_std"] < max_body_std
            and stats["gyro_std"] < max_gyro_std)


def is_phone_at_rest(window):
    """Flat and almost perfectly still: a phone set down, not a person lying."""
    window = np.asarray(window, dtype=np.float64).reshape(-1, 9)
    return (_flat_and_still(window, REST_MAX_BODY_STD, REST_MAX_GYRO_STD)
            or _flat_and_still(window[-REST_RECENT_SAMPLES:], REST_RECENT_MAX_BODY_STD,
                               REST_RECENT_MAX_GYRO_STD))


def rotation_between(source, target):
    """Smallest rotation matrix that turns direction source into direction target."""
    a = np.asarray(source, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        raise ValueError("Directions are opposite; no unique smallest rotation")
    skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + c)


def rotation_degrees(rotation):
    cos_angle = (np.trace(rotation) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def to_model_frame(windows, rotation):
    """Rotate total, body and gyro of (k, 128, 9) phone windows into the model's axes."""
    windows = np.asarray(windows, dtype=np.float32)
    rotation = np.asarray(rotation, dtype=np.float32)
    out = np.empty_like(windows)
    for start in (0, 3, 6):
        out[..., start:start + 3] = windows[..., start:start + 3] @ rotation.T
    return out


def standing_calibration(window):
    """Rotation (phone axes -> model axes) that makes this standing window match UCI standing.

    Returns (rotation, degrees of correction on top of the fixed belt remap).
    Raises ValueError with a user-facing reason when the window is not usable.
    """
    stats = window_motion_stats(window)
    if classify_mount(stats["gravity"]) != "upright":
        raise ValueError("Fix the phone position first. Calibrate once the position check says OK.")
    if stats["body_std"] > CALIBRATE_MAX_BODY_STD or stats["gyro_std"] > CALIBRATE_MAX_GYRO_STD:
        raise ValueError("Too much movement. Stand still for 3 seconds, then calibrate again.")
    measured = UCI_FROM_BELT_MOUNT @ stats["gravity"]
    correction = rotation_between(measured, UCI_STANDING_DIRECTION)
    return correction @ UCI_FROM_BELT_MOUNT, rotation_degrees(correction)


class LabelSmoother:
    """Majority vote over recent windows, then a dwell before the shown label changes.

    Voting on argmax labels (not averaged probabilities) keeps one overconfident
    window, typically Lying down at 0.99, from outvoting several moderate ones.
    """

    def __init__(self, vote_windows=4, dwell_windows=2):
        self.vote_windows = max(1, int(vote_windows))
        self.dwell_windows = max(1, int(dwell_windows))
        self.reset()

    def reset(self):
        self.recent = deque(maxlen=self.vote_windows)
        self.stable = None
        self.pending = None
        self.pending_count = 0

    def update(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        self.recent.append((int(probabilities.argmax()), probabilities))
        counts = Counter(label for label, _ in self.recent)
        top = max(counts.values())
        tied = {label for label, count in counts.items() if count == top}
        if self.stable in tied:
            candidate = self.stable  # A tie never dislodges the shown label.
        else:
            candidate = next(label for label, _ in reversed(self.recent) if label in tied)
        if self.stable is None:
            self.stable = candidate
        elif candidate == self.stable:
            self.pending, self.pending_count = None, 0
        else:
            if candidate == self.pending:
                self.pending_count += 1
            else:
                self.pending, self.pending_count = candidate, 1
            if self.pending_count >= self.dwell_windows:
                self.stable = candidate
                self.pending, self.pending_count = None, 0
        return {"index": self.stable,
                "votes": counts.get(self.stable, 0),
                "window": len(self.recent),
                "score": float(np.mean([probs[self.stable] for _, probs in self.recent])),
                "pending": self.pending}
