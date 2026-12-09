"""Private rooms for the hosted live demo.

Each visitor gets a room: a random code naming their own live server, so their
calibration, model choice, votes and timeline never touch anyone else's.
Rooms that stop seeing phone data or dashboard polls are deleted, which frees
their slot for the next visitor.
"""
import secrets
import threading
import time

# No 0/o, 1/i/l: codes are easy to read aloud and copy by hand.
ROOM_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
ROOM_CODE_LENGTH = 8


def new_room_code():
    return "".join(secrets.choice(ROOM_ALPHABET) for _ in range(ROOM_CODE_LENGTH))


def normalize_room_code(raw):
    """Lowercase, trim spaces and slashes; None unless it is a valid code."""
    if not isinstance(raw, str):
        return None
    code = raw.strip().strip("/").lower()
    if len(code) != ROOM_CODE_LENGTH or not set(code) <= set(ROOM_ALPHABET):
        return None
    return code


class RoomsFull(Exception):
    """Every room slot is in use."""


class RoomRegistry:
    """Rooms by code. A room takes one of the max_active slots only while in use:
    its dashboard polled (visible tab) or its phone pushed within active_seconds.
    Creating a room or loading its page does not count, so link previews and
    abandoned visits never fill the site."""

    def __init__(self, factory, max_active=5, active_seconds=120, idle_seconds=1800,
                 max_rooms=100, clock=time.monotonic):
        self.factory = factory
        self.max_active = max_active
        self.active_seconds = active_seconds
        self.idle_seconds = idle_seconds
        self.max_rooms = max_rooms
        self.clock = clock
        self.rooms = {}  # code -> [room, created, last_used or None]
        self.lock = threading.Lock()

    def _is_active(self, entry, now):
        return entry[2] is not None and now - entry[2] <= self.active_seconds

    def _prune(self, now):
        for code in [code for code, (_, created, used) in self.rooms.items()
                     if now - (used if used is not None else created) > self.idle_seconds]:
            del self.rooms[code]

    def _make_space(self, now):
        """Keep the total bounded: drop rooms not in use, never-used and oldest first."""
        idle = sorted((code for code, entry in self.rooms.items() if not self._is_active(entry, now)),
                      key=lambda code: (self.rooms[code][2] is not None,
                                        self.rooms[code][2] or self.rooms[code][1]))
        while len(self.rooms) >= self.max_rooms and idle:
            del self.rooms[idle.pop(0)]

    def create(self):
        with self.lock:
            now = self.clock()
            self._prune(now)
            if sum(self._is_active(entry, now) for entry in self.rooms.values()) >= self.max_active:
                raise RoomsFull()
            self._make_space(now)
            code = new_room_code()
            while code in self.rooms:
                code = new_room_code()
            room = self.factory()
            self.rooms[code] = [room, now, None]
            return code, room

    def get(self, code, touch=True):
        code = normalize_room_code(code)
        with self.lock:
            now = self.clock()
            self._prune(now)
            entry = self.rooms.get(code) if code else None
            if entry is None:
                return None
            if touch:
                if not self._is_active(entry, now) and sum(
                        self._is_active(item, now) for item in self.rooms.values()) >= self.max_active:
                    raise RoomsFull()
                entry[2] = now
            return entry[0]

    def active_count(self):
        with self.lock:
            now = self.clock()
            self._prune(now)
            return sum(self._is_active(entry, now) for entry in self.rooms.values())
