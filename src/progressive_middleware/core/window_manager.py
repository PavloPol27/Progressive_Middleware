import logging
import time
from collections import defaultdict
from typing import List, Optional, Tuple

from pyarrow import RecordBatch

logger = logging.getLogger(__name__)


class WindowManager:
    """
    Handles window timing, buffering, and expiration stats.
    """

    def __init__(
        self,
        latency: float,
        short_latency: Optional[float] = None
    ) -> None:
        """
        Initializes the WindowManager with specified latencies.
        Args:
            latency (float): standard window duration in seconds.
            short_latency (Optional[float]): shorter duration in seconds.
        """
        self.latency = latency
        self.short_latency = short_latency
        self.using_short = False
        self.window_start: float | None = None
        self.window_counter = 0
        self.buffer: List[Tuple[int, RecordBatch]] = []
        self.reader_counts = defaultdict(int)

    @property
    def last_window_size(self) -> int:
        return len(self.buffer)

    def get_current_timeout(self) -> float | None:
        """
        Returns the current timeout based on the latency settings.
        """
        if self.window_start is None:
            return None
        elapsed = time.perf_counter() - self.window_start
        if self.using_short and self.short_latency is not None:
            curr_lat = self.short_latency
        else:
            curr_lat = self.latency
        return max(0, curr_lat - elapsed)

    def set_shorter_latency(
        self, first_chunks: set[int], expected: int
    ) -> None:
        """
        Switches to shorter latency if
        all readers have sent their first chunks.
        """
        if not self.using_short and len(first_chunks) >= expected:
            self.using_short = True
            # logger.info(
            #     "\n[STREAM] All readers sent first chunks. " +
            #     "Switching to shorter window latency."
            # )

    def add_batch_to_buffer(self, reader_id: int, batch: RecordBatch) -> None:
        """
        Adds a batch to the current window buffer,
        initializing the window if necessary.
        """
        if self.window_start is None:
            self.window_start = time.perf_counter()
            self.window_counter += 1
            # logger.info(f"\n[Window {self.window_counter} START]")
        self.buffer.append((reader_id, batch))
        self.reader_counts[reader_id] += 1

    def check_window_is_expired(self) -> bool:
        """
        Checks if the current window has expired based on the set latency.
        """
        if self.window_start is None:
            return False
        elapsed = time.perf_counter() - self.window_start
        if self.using_short and self.short_latency is not None:
            limit = self.short_latency
        else:
            limit = self.latency
        return elapsed >= limit

    def check_window_has_batches(self) -> bool:
        """
        Checks if there are any batches in the current window buffer.
        """
        return bool(self.buffer)

    def on_window_expire(self) -> List[Tuple[int, RecordBatch]]:
        """
        Called when the window expires,
        returns the current buffer and clears it.
        """
        # logger.info(
        #     f"\n[Window {self.window_counter} EXPIRE] " +
        #     f"emitting {len(self.buffer)} chunks…"
        # )
        # logger.info("[STREAM] --- Window Stats ---")
        # for rid, cnt in sorted(self.reader_counts.items()):
        #     logger.info(f"\n[STREAM]   Reader #{rid} : {cnt} chunks")
        # logger.info("\n[STREAM] ----------------------")

        old_buf = self.buffer.copy()
        size = len(self.buffer)
        self._last_window_size = size
        self.buffer.clear()
        self.reader_counts.clear()
        self.window_start = None
        return old_buf
