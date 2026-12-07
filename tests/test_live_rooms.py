"""Private rooms for the hosted live demo."""
import unittest

from src.live_rooms import (ROOM_ALPHABET, RoomRegistry, RoomsFull, new_room_code,
                            normalize_room_code)


def registry(now, **options):
    return RoomRegistry(object, clock=lambda: now[0], **options)


class RoomCodeTests(unittest.TestCase):
    def test_codes_use_alphabet_and_length(self):
        for _ in range(200):
            code = new_room_code()
            self.assertEqual(len(code), 8)
            self.assertLessEqual(set(code), set(ROOM_ALPHABET))

    def test_normalize(self):
        self.assertEqual(normalize_room_code(" /ABCD2345/ "), "abcd2345")
        for bad in ("abc", "abcd234!", "abcd2340", None):
            self.assertIsNone(normalize_room_code(bad))


class RoomRegistryTests(unittest.TestCase):
    def test_create_and_get_return_same_room(self):
        now = [0.0]
        rooms = registry(now)
        code, room = rooms.create()
        self.assertIs(rooms.get(code.upper()), room)

    def test_cap_at_five_active(self):
        now = [0.0]
        rooms = registry(now)
        for _ in range(5):
            code, _ = rooms.create()
            rooms.get(code)  # the page polls or the phone pushes: the room is in use
        with self.assertRaises(RoomsFull):
            rooms.create()
        now[0] = 121.0
        rooms.create()

    def test_unused_rooms_do_not_take_slots(self):
        """Link previews and abandoned visits create rooms that never poll or stream."""
        now = [0.0]
        rooms = registry(now)
        for _ in range(20):
            rooms.create()
        self.assertEqual(rooms.active_count(), 0)

    def test_get_without_touch_does_not_take_a_slot(self):
        now = [0.0]
        rooms = registry(now)
        for _ in range(5):
            code, _ = rooms.create()
            rooms.get(code, touch=False)  # page load or a hidden tab's poll
        self.assertEqual(rooms.active_count(), 0)
        rooms.create()

    def test_room_total_is_bounded(self):
        now = [0.0]
        rooms = registry(now, max_rooms=10)
        used, _ = rooms.create()
        rooms.get(used)
        for _ in range(30):
            now[0] += 1
            rooms.create()
        self.assertLessEqual(len(rooms.rooms), 10)
        self.assertIsNotNone(rooms.get(used))  # rooms in use are never evicted

    def test_get_keeps_room_active(self):
        now = [0.0]
        rooms = registry(now)
        codes = [rooms.create()[0] for _ in range(5)]
        for _ in range(10):
            now[0] += 60
            for code in codes:
                self.assertIsNotNone(rooms.get(code))
        with self.assertRaises(RoomsFull):
            rooms.create()

    def test_idle_rooms_deleted(self):
        now = [0.0]
        rooms = registry(now)
        code, _ = rooms.create()
        now[0] = 1801.0
        self.assertIsNone(rooms.get(code))

    def test_touch_false_does_not_extend(self):
        now = [0.0]
        rooms = registry(now)
        code, _ = rooms.create()
        now[0] = 1000.0
        self.assertIsNotNone(rooms.get(code, touch=False))
        now[0] = 1801.0
        self.assertIsNone(rooms.get(code))

    def test_each_create_calls_factory(self):
        now = [0.0]
        rooms = registry(now)
        (first, room_a), (_, room_b) = rooms.create(), rooms.create()
        self.assertIsNot(room_a, room_b)
        rooms.get(first)
        self.assertEqual(rooms.active_count(), 1)


if __name__ == "__main__":
    unittest.main()
