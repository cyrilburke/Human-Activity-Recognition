"""Live demo post-processing: axis remap, calibration, smoothing, rest detection, mount check."""
import unittest
from unittest.mock import patch

import numpy as np

from src.dataset import CLASS_NAMES
from src.live_postprocess import (UCI_FROM_BELT_MOUNT, UCI_STANDING_DIRECTION, LabelSmoother,
                                  classify_mount, is_phone_at_rest, rotation_between,
                                  standing_calibration, to_model_frame, window_motion_stats)
from src.sensor_logger_live import LiveServer, seconds_to_windows

WALK, UP, SIT, STAND, LIE = 0, 1, 3, 4, 5
EPOCH = 1_790_000_000_000_000_000


def one_hot(index, value=0.9):
    probs = np.full(6, (1 - value) / 5)
    probs[index] = value
    return probs


def make_window(gravity, body_noise=0.0, gyro_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    body = rng.normal(0, body_noise, (128, 3)) if body_noise else np.zeros((128, 3))
    gyro = rng.normal(0, gyro_noise, (128, 3)) if gyro_noise else np.zeros((128, 3))
    return np.concatenate((body + np.asarray(gravity), body, gyro), axis=1).astype(np.float32)


def moving_batch(start, count, message_id, gravity=(9.8, 0.0, 0.0)):
    """Sensor Logger batch with upright gravity and human-level jitter (never 'at rest')."""
    rng = np.random.default_rng(start)
    payload = []
    for index in range(start, start + count):
        time = EPOCH + index * 20_000_000
        for name, values in (("accelerometer", rng.normal(0, 0.3, 3)),
                             ("gravity", gravity),
                             ("gyroscope", rng.normal(0, 0.1, 3))):
            payload.append({"name": name, "time": time,
                            "values": dict(zip("xyz", map(float, values)))})
    return {"deviceId": "phone", "sessionId": "s", "messageId": message_id, "payload": payload}


class LabelSmootherTests(unittest.TestCase):
    def test_single_outlier_does_not_change_label(self):
        smoother = LabelSmoother(vote_windows=4, dwell_windows=2)
        for _ in range(3):
            result = smoother.update(one_hot(STAND, 0.6))
        result = smoother.update(one_hot(LIE, 0.99))  # Overconfident one-off
        self.assertEqual(result["index"], STAND)
        self.assertEqual(result["votes"], 3)

    def test_sustained_change_switches_after_dwell(self):
        smoother = LabelSmoother(vote_windows=4, dwell_windows=2)
        for _ in range(4):
            smoother.update(one_hot(STAND))
        shown = [smoother.update(one_hot(WALK))["index"] for _ in range(4)]
        # 2 walk vs 2 stand ties keep Standing; walk wins the vote at the 3rd
        # window and must keep winning one more update (dwell 2) before it shows.
        self.assertEqual(shown, [STAND, STAND, STAND, WALK])

    def test_alternating_pair_stays_put(self):
        smoother = LabelSmoother(vote_windows=4, dwell_windows=2)
        shown = [smoother.update(one_hot(SIT if i % 2 else STAND))["index"] for i in range(10)]
        self.assertEqual(set(shown), {STAND})

    def test_first_window_shows_immediately_and_reset_clears(self):
        smoother = LabelSmoother(vote_windows=4, dwell_windows=2)
        self.assertEqual(smoother.update(one_hot(WALK))["index"], WALK)
        smoother.reset()
        self.assertEqual(smoother.update(one_hot(SIT))["index"], SIT)

    def test_vote_one_dwell_one_is_raw(self):
        smoother = LabelSmoother(vote_windows=1, dwell_windows=1)
        for label in (WALK, LIE, SIT, UP):
            self.assertEqual(smoother.update(one_hot(label))["index"], label)

    def test_score_is_mean_probability_of_shown_label(self):
        smoother = LabelSmoother(vote_windows=2, dwell_windows=1)
        smoother.update(one_hot(STAND, 0.6))
        result = smoother.update(one_hot(STAND, 0.8))
        self.assertAlmostEqual(result["score"], 0.7)

    def test_lying_uses_the_same_dwell_as_every_label(self):
        smoother = LabelSmoother(vote_windows=1, dwell_windows=2)
        smoother.update(one_hot(STAND))
        shown = [smoother.update(one_hot(LIE))["index"] for _ in range(2)]
        self.assertEqual(shown, [STAND, LIE])

    def test_seconds_to_windows(self):
        self.assertEqual(seconds_to_windows(2.0, 25), 4)
        self.assertEqual(seconds_to_windows(1.0, 25), 2)
        self.assertEqual(seconds_to_windows(0, 25), 1)
        self.assertEqual(seconds_to_windows(2.0, 50), 2)


class RestAndMountTests(unittest.TestCase):
    def test_flat_still_phone_is_at_rest(self):
        # Matches the desk dumps: grav* ~(0.2, 0, 9.8), body std <0.02, gyro std ~0.001.
        self.assertTrue(is_phone_at_rest(make_window((0.2, 0.0, 9.8), 0.008, 0.0008)))

    def test_person_level_motion_is_not_rest(self):
        # UCI lying windows never drop below ~0.03 body std / ~0.003 gyro std.
        self.assertFalse(is_phone_at_rest(make_window((0.2, 0.0, 9.8), 0.035, 0.004)))

    def test_still_but_upright_is_not_rest(self):
        self.assertFalse(is_phone_at_rest(make_window((9.8, 0.0, 0.3), 0.005, 0.0005)))

    def test_rest_after_one_still_second(self):
        # Carried upright, then set flat on a desk for the newest 1.2 s of the window.
        moving = make_window((9.8, 0.0, 0.3), 0.8, 0.3, seed=1)[:68]
        desk = make_window((0.2, 0.0, 9.8), 0.006, 0.0007, seed=2)[:60]
        self.assertTrue(is_phone_at_rest(np.concatenate((moving, desk))))

    def test_mount_states_from_live_debug_gravity(self):
        self.assertEqual(classify_mount((9.8, 0.2, 0.5)), "upright")
        self.assertEqual(classify_mount((-9.7, 0.2, 0.5)), "flipped")
        self.assertEqual(classify_mount((0.2, 0.0, 9.8)), "flat")
        self.assertEqual(classify_mount((0.1, 9.6, 1.5)), "portrait")
        self.assertEqual(classify_mount((1.1, 5.9, 7.8)), "tilted")
        self.assertEqual(classify_mount((0.0, 0.0, 0.0)), "unknown")


class AxisRemapTests(unittest.TestCase):
    def test_belt_remap_is_a_proper_rotation(self):
        self.assertTrue(np.allclose(UCI_FROM_BELT_MOUNT @ UCI_FROM_BELT_MOUNT.T, np.eye(3)))
        self.assertAlmostEqual(np.linalg.det(UCI_FROM_BELT_MOUNT), 1.0)

    def test_belt_axes_land_on_uci_axes(self):
        up, right, forward = np.eye(3)  # Belt mount: x up, y to the wearer's right, z forward
        self.assertTrue(np.allclose(UCI_FROM_BELT_MOUNT @ up, [1, 0, 0]))
        self.assertTrue(np.allclose(UCI_FROM_BELT_MOUNT @ forward, [0, 1, 0]))  # UCI y = forward
        self.assertTrue(np.allclose(UCI_FROM_BELT_MOUNT @ -right, [0, 0, 1]))  # UCI z = wearer's left

    def test_to_model_frame_rotates_all_three_sensors(self):
        window = make_window((9.8, 0.0, 1.0), 0.1, 0.1)[None]
        out = to_model_frame(window, UCI_FROM_BELT_MOUNT)
        for start in (0, 3, 6):
            self.assertTrue(np.allclose(out[0, :, start + 1], window[0, :, start + 2], atol=1e-6))
            self.assertTrue(np.allclose(out[0, :, start + 2], -window[0, :, start + 1], atol=1e-6))

    def test_rotation_between_maps_source_to_target(self):
        rotation = rotation_between((1.0, 0.2, -0.3), UCI_STANDING_DIRECTION)
        mapped = rotation @ np.array([1.0, 0.2, -0.3])
        self.assertTrue(np.allclose(mapped / np.linalg.norm(mapped), UCI_STANDING_DIRECTION))
        self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3)))


class CalibrationTests(unittest.TestCase):
    def test_still_upright_window_maps_to_uci_standing(self):
        # Belt mount standing with the screen tilted 8 degrees: gravity leaks onto phone z.
        gravity = 9.8 * np.array([np.cos(np.radians(8)), 0.0, np.sin(np.radians(8))])
        rotation, degrees = standing_calibration(make_window(gravity, 0.05, 0.02))
        mapped = rotation @ gravity
        self.assertTrue(np.allclose(mapped / np.linalg.norm(mapped), UCI_STANDING_DIRECTION))
        self.assertTrue(np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9))
        self.assertGreater(degrees, 5)
        self.assertLess(degrees, 25)

    def test_refuses_while_moving(self):
        with self.assertRaisesRegex(ValueError, "Stand still"):
            standing_calibration(make_window((9.8, 0.0, 0.5), 1.5, 0.5))

    def test_refuses_wrong_mount(self):
        with self.assertRaisesRegex(ValueError, "position"):
            standing_calibration(make_window((0.2, 0.0, 9.8), 0.01, 0.001))


class ServerSmoothingTests(unittest.TestCase):
    def test_every_ready_window_votes_and_display_is_smoothed(self):
        live_server = LiveServer(None, stride=25, vote_windows=4, dwell_windows=2)
        sequence = [one_hot(STAND)] * 4 + [one_hot(LIE, 0.99)]

        def fake_predict(_model, windows):
            rows = [sequence.pop(0) for _ in range(len(windows))]
            return np.asarray(rows, dtype=np.float32)

        with patch("src.sensor_logger_live.predict_probabilities", side_effect=fake_predict) as predict:
            # 203 samples -> windows end at 128, 153, 178, 203: four windows, one batched call.
            live_server.process(moving_batch(0, 203, 0))
            self.assertEqual(predict.call_count, 1)
            live_server.process(moving_batch(203, 25, 1))
        session = live_server.snapshot()["sessions"][0]
        self.assertEqual(session["activity"], "Lying down")  # Raw newest window
        self.assertEqual(session["display"]["activity"], "Standing")  # Shown label held
        self.assertEqual(session["display"]["state"], "model")
        self.assertEqual(session["mount"]["state"], "upright")
        self.assertEqual(len(session["history"]), 5)
        self.assertEqual(session["history"][-1]["display"], "Standing")
        self.assertEqual(live_server.snapshot()["smoothing"]["vote_windows"], 4)

    def test_model_sees_remapped_axes(self):
        live_server = LiveServer(None)
        seen = []

        def fake_predict(_model, windows):
            seen.append(windows.copy())
            return np.asarray([one_hot(STAND)] * len(windows), dtype=np.float32)

        message = moving_batch(0, 150, 0, gravity=(9.0, 1.0, 3.0))
        with patch("src.sensor_logger_live.predict_probabilities", side_effect=fake_predict):
            live_server.process(message)
        gravity = (seen[0][0, :, 0:3] - seen[0][0, :, 3:6]).mean(axis=0)
        self.assertTrue(np.allclose(gravity, [9.0, 3.0, -1.0], atol=1e-4))

    def test_calibrate_uses_live_window_and_resets_votes(self):
        live_server = LiveServer(None)
        with self.assertRaisesRegex(ValueError, "No live phone data"):
            live_server.calibrate()
        lying = np.asarray([one_hot(STAND)], dtype=np.float32)
        message = moving_batch(0, 150, 0, gravity=(9.7, 0.0, 1.4))
        for record in message["payload"]:
            if record["name"] != "gravity":
                record["values"] = dict.fromkeys("xyz", 0.01)
        with patch("src.sensor_logger_live.predict_probabilities", return_value=lying):
            live_server.process(message)
        info = live_server.calibrate()
        self.assertTrue(info["calibrated"])
        self.assertTrue(live_server.snapshot()["calibration"]["calibrated"])
        mapped = live_server.rotation @ np.array([9.7, 0.0, 1.4])
        self.assertTrue(np.allclose(mapped / np.linalg.norm(mapped), UCI_STANDING_DIRECTION, atol=1e-4))
        session = next(iter(live_server.sessions.values()))
        self.assertEqual(len(session["smoother"].recent), 0)

    def test_flat_still_phone_overrides_lying(self):
        live_server = LiveServer(None)
        lying = np.asarray([one_hot(LIE, 0.99)], dtype=np.float32)
        message = moving_batch(0, 150, 0, gravity=(0.2, 0.0, 9.8))
        for record in message["payload"]:
            if record["name"] != "gravity":
                record["values"] = dict.fromkeys("xyz", 0.0)
        with patch("src.sensor_logger_live.predict_probabilities", return_value=lying):
            response = live_server.process(message)
        self.assertEqual(response["activity"], "Lying down")
        self.assertEqual(response["display"]["activity"], "Phone at rest")
        self.assertEqual(response["display"]["state"], "rest")
        self.assertIsNone(response["display"]["score"])
        self.assertEqual(response["mount"]["state"], "flat")
        self.assertNotIn(response["display"]["activity"], CLASS_NAMES)


if __name__ == "__main__":
    unittest.main()
