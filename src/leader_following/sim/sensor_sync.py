"""Exact-frame delivery from a bounded, nonblocking CARLA callback."""

import math
import threading
import time
from collections import deque


class FrameSynchronizer:
    def __init__(self, capacity: int = 4):
        if capacity < 1:
            raise ValueError("Frame capacity must be positive")
        self._frames = deque(maxlen=capacity)
        self._condition = threading.Condition()
        self._closed = False

    def push(self, image):
        with self._condition:
            if not self._closed:
                self._frames.append(image)
                self._condition.notify()

    def read(self, frame: int, timeout: float):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Frame timeout must be positive")
        deadline = time.monotonic() + timeout
        with self._condition:
            while not self._closed:
                while self._frames and self._frames[0].frame < frame:
                    self._frames.popleft()
                if self._frames:
                    if self._frames[0].frame != frame:
                        raise ValueError(
                            "RGB frame {} missing before {}".format(
                                frame, self._frames[0].frame
                            )
                        )
                    return self._frames.popleft()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("RGB frame {} timed out".format(frame))
                self._condition.wait(remaining)
        raise RuntimeError("Frame synchronizer is closed")

    def close(self):
        with self._condition:
            self._closed = True
            self._frames.clear()
            self._condition.notify_all()
