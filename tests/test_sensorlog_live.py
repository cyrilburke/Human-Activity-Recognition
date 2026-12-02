"""Regression checks for the legacy SensorLog TCP prototype, not the current demo."""
import json
import unittest

import numpy as np

from src.sensorlog_live import JSONRecords, MotionWindows, motion_sample


class SensorLogTests(unittest.TestCase):
    def record(self):
        record = {"motionTimestamp_sinceReboot": "100.0"}
        for prefix, values in (("motionUserAcceleration", (1, 2, 3)),
                               ("motionGravity", (0, 0, -1)),
                               ("motionRotationRate", (4, 5, 6))):
            record.update({prefix + axis: str(value) for axis, value in zip("XYZ", values)})
        return record

    def test_tcp_fragmentation_and_json_formats(self):
        record = self.record()
        record["ignored"] = "brackets ] [, and café"
        for payload in (json.dumps([record, record], ensure_ascii=False, indent=2),
                        json.dumps(record) + "\n" + json.dumps(record),
                        json.dumps(record) + json.dumps(record)):
            parser = JSONRecords()
            actual = []
            for byte in payload.encode("utf-8"):
                actual.extend(parser.feed(bytes([byte])))
            self.assertEqual(actual, [record, record])
        with self.assertRaisesRegex(ValueError, "JSON"):
            list(JSONRecords().feed(b"csv,header\n"))

    def test_units_order_and_invalid_values(self):
        timestamp, sample = motion_sample(self.record())
        self.assertEqual(timestamp, 100)
        np.testing.assert_allclose(sample, np.array([1, 2, 2, 1, 2, 3, 4, 5, 6]) *
                                   np.array([9.80665] * 6 + [1] * 3), rtol=1e-6)
        for value in ("nan", "inf", None):
            record = self.record()
            record["motionGravityX"] = value
            with self.assertRaises((ValueError, TypeError)):
                motion_sample(record)

    def test_window_size_stride_duplicates_and_gaps(self):
        buffer = MotionWindows()
        sample = np.arange(9, dtype=np.float32)
        ready = []
        for i in range(153):
            ready.extend(buffer.add(100 + i / 50, sample))
            self.assertEqual(buffer.add(100 + i / 50, sample), [])
        self.assertEqual(len(ready), 2)
        self.assertEqual(ready[0].shape, (1, 128, 9))
        self.assertAlmostEqual(buffer.source_hz, 50)
        self.assertEqual(buffer.add(110, sample), [])
        self.assertEqual(len(buffer.samples), 1)
        self.assertEqual(buffer.add(10, sample), [])
        self.assertEqual(len(buffer.samples), 1)

    def test_short_gap_interpolation(self):
        buffer = MotionWindows()
        buffer.add(100, np.zeros(9, dtype=np.float32))
        buffer.add(100.04, np.full(9, 2, dtype=np.float32))
        self.assertEqual(len(buffer.samples), 3)
        np.testing.assert_allclose(buffer.samples[1], np.ones(9), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
