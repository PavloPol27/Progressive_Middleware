import logging
import random
import time
import asyncio
from typing import List, Optional, Dict, Any

import pyarrow as pa

from .buffer_strategy import BufferStrategy, Record

logger = logging.getLogger(__name__)

class RowSlidingBufferManager(BufferStrategy):
    """
    Row-level sliding buffer with a fixed target size B chosen at t0.

    - During fill (before t0) we append all incoming rows to a reservoir R (Python list).
    - At t0 we freeze B = len(R), and start periodic emissions every delta_t.
    - On each delta_t we emit exactly the additional rows k = max(0, len(R) - B),
    sampled uniformly by swapping and popping, rebuilding a RecordBatch, and returning it.
    - At the end of the stream we drain all remaining rows as one final batch.
    """

    def __init__(
        self,
        *,
        t0: float,
        delta_t: float,
        schema: pa.Schema,
        seed: Optional[int] = None,
        max_reservoir_rows: Optional[int] = None 
    ) -> None:
        assert t0 > 0.0, "t0 must be > 0"
        assert delta_t > 0.0, "delta_t must be > 0"
        self.t0 = float(t0)
        self.delta_t = float(delta_t)
        self._schema = schema
        self._rng = random.Random(seed)

        # state variables
        self._reservoir: List[Dict[str, Any]] = []  # list of Python rows (dicts)
        self._B: Optional[int] = None
        self._first_arrival_at: Optional[float] = None
        self._chunks_in_buffer_at_t0: int = 0
        self._sliding_active: bool = False
        self._next_emit_at: Optional[float] = None

        # metrics
        self._arrival_count_rows = 0
        self._emitted_rows = 0
        self._emitted_batches = 0

        self._to_pylist_calls = 0
        self._build_batch_calls = 0
        self._k_total = 0

        self._t_to_pylist = 0.0
        self._t_append = 0.0
        self._t_sample_pop = 0.0
        self._t_build_batch = 0.0
        

    def get_current_timeout(self) -> Optional[float]:
        """
        Returns time remaining before the next emission,
        or None if not in sliding mode.
        """
        if not self._sliding_active or self._next_emit_at is None:
            return None
        remaining = self._next_emit_at - time.perf_counter()
        return max(0.0, remaining)

    async def add_batch(self, reader_id: int, batch: pa.RecordBatch) -> None:
        """
        Adds a batch of rows to the sliding buffer.
        """
        now = time.perf_counter()
        if self._first_arrival_at is None:
            self._first_arrival_at = now

        # converting to Python rows 
        t = time.perf_counter()
        rows = await asyncio.to_thread(batch.to_pylist)
        self._t_to_pylist += time.perf_counter() - t
        self._to_pylist_calls += 1
        if not self._sliding_active:
            self._chunks_in_buffer_at_t0 += 1

        # appending rows to reservoir
        t = time.perf_counter()
        self._reservoir.extend(rows)
        self._t_append += time.perf_counter() - t
        self._arrival_count_rows += len(rows)

        # here we enter sliding after t0 or defined B
        if (not self._sliding_active) and (now - self._first_arrival_at >= self.t0):
            self._sliding_active = True
            self._B = len(self._reservoir)
            self._next_emit_at = now + self.delta_t
            logger.info(
                f"[RowSlidingBuffer] t0 reached: B={self._B} rows in reservoir " 
                f"from {self._chunks_in_buffer_at_t0} chunks, starting sliding."
            )

    def check_window_is_expired(self) -> bool:
        """
        Checks if the sliding window is expired if we are in sliding mode.
        """
        if not self._sliding_active or self._next_emit_at is None:
            return False
        return time.perf_counter() >= self._next_emit_at

    def check_window_has_batches(self) -> bool:
        """
        Check if the sliding window has any batches.
        This is used to determine if there is anything to emit
        when the window expires or at the end of the stream.
        """
        # used by the streamer after EOS
        # True if anything to flush
        return bool(self._reservoir)

    async def on_window_expire(self) -> List[Record]:
        """
        Called when the sliding window expires
        to emit the next sampled batch of rows.
        """
        if not self._sliding_active or self._B is None or self._next_emit_at is None:
            # nothing to emit
            return []

        # here we emit exactly the additional rows
        # that have been added to the reservoir with respect to B
        n = len(self._reservoir)
        k = max(0, n - self._B)
        self._k_total += k
        now = time.perf_counter()

        if k == 0:
            # if nothing to emit this time
            # we schedule the next emission
            self._next_emit_at = now + self.delta_t
            return []

        # sampling uniformly by swapping and popping
        # like in Fisher-Yates
        t = time.perf_counter()
        out_rows: List[Dict[str, Any]] = []
        for _ in range(k):
            # random index in reservoir
            i = self._rng.randrange(len(self._reservoir))
            # swapping with last element from additional rows
            self._reservoir[i], self._reservoir[-1] = self._reservoir[-1], self._reservoir[i]
            # popping from reservoir and add to output
            out_rows.append(self._reservoir.pop())
        self._t_sample_pop += time.perf_counter() - t

        # rebuilding Arrow batch to emit it
        t = time.perf_counter()
        out_batch = await asyncio.to_thread(
            pa.RecordBatch.from_pylist, 
            out_rows, 
            schema=self._schema
        )
        self._t_build_batch += time.perf_counter() - t
        self._build_batch_calls += 1

        self._emitted_rows += k
        self._emitted_batches += 1
        self._next_emit_at = now + self.delta_t

        # we return a single sampled record with reader_id = -1
        return [(-1, out_batch)]


    async def drain_all(self) -> List[Record]:
        """
        Called at the end of the stream
        to flush all remaining rows and clear the buffer.
        """
        if not self._reservoir:
            return []
        t = time.perf_counter()
        out_batch = await asyncio.to_thread(
            pa.RecordBatch.from_pylist, 
            self._reservoir, 
            schema=self._schema
        )
        self._t_build_batch += time.perf_counter() - t
        self._build_batch_calls += 1
        rows = len(self._reservoir)
        self._reservoir.clear()
        self._emitted_rows += rows
        self._emitted_batches += 1
        return [(-1, out_batch)]

    @property
    def metrics(self) -> dict:
        """
        Returns the current metrics of the sliding buffer.
        """
        return {
            "arrival_rows": self._arrival_count_rows,
            "emitted_rows": self._emitted_rows,
            "emitted_batches": self._emitted_batches,
            "avg_k": (self._k_total / self._emitted_batches) if self._emitted_batches else 0,
            "t_to_pylist_total": self._t_to_pylist,
            "t_to_pylist_avg": (self._t_to_pylist / self._to_pylist_calls) if self._to_pylist_calls else 0,
            "t_build_batch_total": self._t_build_batch,
            "t_build_batch_avg": (self._t_build_batch / self._build_batch_calls) if self._build_batch_calls else 0,
            "t_append_total": self._t_append,
            "t_sample_pop_total": self._t_sample_pop,
            "B": self._B,
            "reservoir_rows_now": len(self._reservoir),
        }