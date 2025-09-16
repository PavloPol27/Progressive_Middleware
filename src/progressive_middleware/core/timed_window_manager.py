import logging
import time
from collections import defaultdict
from typing import List

from pyarrow import RecordBatch

from .buffer_strategy import BufferStrategy, Record

logger = logging.getLogger(__name__)


class TimedWindowManager(BufferStrategy):
    """
    Manages window timing and buffering using (t0, delta_t),
    where first window duration is t0 (time to first results);
    after the first window expires, every next window duration is delta_t.
    """

    def __init__(
        self,
        t0: float,
        delta_t: float
    ) -> None:
        """
        Args:
            t0: time to first results (seconds) for the initial window.
            delta_t: update period (seconds) for all subsequent windows.
        """
        self.t0 = t0
        self.delta_t = delta_t

        self.window_start: float | None = None
        self.first_window_done: bool = False
        self.window_counter: int = 0

        self.buffer: List[Record] = []
        self.reader_counts = defaultdict(int)

    @property
    def last_window_size(self) -> int:
        return len(self.buffer)

    def _current_duration(self) -> float:
        return self.delta_t if self.first_window_done else self.t0

    def get_current_timeout(self) -> float | None:
        """
        Returns time remaining before the current window should expire,
        or None if no window is active.
        """
        if self.window_start is None:
            return None
        elapsed = time.perf_counter() - self.window_start
        return max(0.0, self._current_duration() - elapsed)

    async def add_batch(self, reader_id: int, batch: RecordBatch) -> None:
        """
        Adds a batch to the current window buffer.
        Starts a new window if none is active.
        """
        if self.window_start is None:
            self.window_start = time.perf_counter()
            self.window_counter += 1
            # logger.info(f"\n[Window {self.window_counter} START]")
        self.buffer.append((reader_id, batch))
        self.reader_counts[reader_id] += 1

    def check_window_is_expired(self) -> bool:
        """
        True if elapsed time >= current window duration (t0 for the first, delta_t afterwards).
        """
        if self.window_start is None:
            return False
        return (time.perf_counter() - self.window_start) >= self._current_duration()

    def check_window_has_batches(self) -> bool:
        """
        True if there are any batches in the current window buffer.
        """
        return bool(self.buffer)

    async def on_window_expire(self) -> List[Record]:
        """
        Called when a window expires. Returns the window's buffered batches
        and resets state for the next window. After the first expiration,
        we switch to delta_t windows.
        """
        # logger.info(
        #     f"\n[Window {self.window_counter} EXPIRE] " +
        #     f"emitting {len(self.buffer)} chunks…"
        # )
        # logger.info("[STREAM] --- Window Stats ---")
        # for rid, cnt in sorted(self.reader_counts.items()):
        #     logger.info(f"\n[STREAM]   Reader #{rid} : {cnt} chunks")
        # logger.info("\n[STREAM] ----------------------")
        old_buf = self.buffer
        self.buffer = []
        self.reader_counts.clear()
        self.window_start = None
        # the next window (if any) will run with delta_t
        if not self.first_window_done:
            self.first_window_done = True
            # logger.info(f"Changing to delta_t={self.delta_t}s windows")
        return old_buf
