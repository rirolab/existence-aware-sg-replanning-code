"""A bounded queue that prefers fresh sensor data over accumulated latency."""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Lock
from typing import Generic, Optional, TypeVar


Value = TypeVar("Value")


@dataclass(frozen=True)
class LatestQueueStats:
    submitted: int
    dropped: int
    consumed: int


class LatestValueQueue(Generic[Value]):
    """Keep at most the newest unconsumed value for a real-time worker."""

    def __init__(self) -> None:
        self._queue: Queue[Value] = Queue(maxsize=1)
        self._lock = Lock()
        self._submitted = 0
        self._dropped = 0
        self._consumed = 0

    def put_latest(self, value: Value) -> None:
        with self._lock:
            self._submitted += 1
            try:
                self._queue.put_nowait(value)
                return
            except Full:
                pass
            try:
                self._queue.get_nowait()
                self._dropped += 1
            except Empty:
                pass
            self._queue.put_nowait(value)

    def get(self, timeout_s: Optional[float] = None) -> Value:
        value = self._queue.get(timeout=timeout_s)
        with self._lock:
            self._consumed += 1
        return value

    def stats(self) -> LatestQueueStats:
        with self._lock:
            return LatestQueueStats(
                submitted=self._submitted,
                dropped=self._dropped,
                consumed=self._consumed,
            )
