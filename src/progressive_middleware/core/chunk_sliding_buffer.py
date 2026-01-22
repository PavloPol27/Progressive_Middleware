import logging
import random
import time
from typing import List, Optional

import pyarrow as pa

from .buffer_strategy import BufferStrategy, Record

logger = logging.getLogger(__name__)


class ChunkSlidingBufferManager(BufferStrategy):
    """
    Chunk-wise sliding buffer:
    1) Fill phase (before t0):
        - Appends every arriving (reader_id, RecordBatch)
        into an in-memory buffer.
        - The buffer size (in chunks) is whatever arrives
        during [first_arrival, first_arrival + t0].

    2) Sliding phase (after t0):
        - For each new arriving chunk:
            1) picks a random existing buffer index,
            2) stages the chunk currently stored there,
            3) replaces that position with the new arriving chunk.
        - Emits the staged chunks when delta_t has elapsed since
        the first staged chunk.
    """

    def __init__(
        self, 
        *, 
        t0: float,
        delta_t: Optional[float] = None, 
        seed: Optional[int] = None
    ) -> None:
        assert t0 > 0.0, "t0 must be > 0"
        self.t0 = float(t0)
        self.delta_t = float(delta_t) if delta_t is not None else 0.0
        self._rng = random.Random(seed)

        # buffer of (reader_id, RecordBatch)
        self._buf: List[Record] = []

        # fill-phase timing
        self._first_arrival_at: Optional[float] = None
        self._sliding_active: bool = False

        # staging for micro-batch emission
        self._staged: List[Record] = []  # chunks waiting to emit
        self._staged_start_at: Optional[float] = None
        self._emit_ready: bool = False
        self._pending_emit: Optional[List[Record]] = None

        # for statistics
        self._emission_count = 0
        self._arrival_count = 0
        self._arrived_chunk_ids: set[int] = set()
        self._initial_chunk_ids: set[int] = set()

    def get_current_timeout(self) -> Optional[float]:
        """
        If we have staged chunks and defined delta_t,
        we return remaining time so the streamer fires
        even when arrivals pause.
        """
        if not self._sliding_active:
            return None
        if not self._staged or self._staged_start_at is None:
            return None
        if self.delta_t is None:
            return None
        elapsed = time.perf_counter() - self._staged_start_at
        remaining = self.delta_t - elapsed
        return max(0.0, remaining)

    def check_window_is_expired(self) -> bool:
        """
        Returns True when staged chunks have been promoted
        to pending emit (typically after delta_t).
        """
        return self._emit_ready

    def check_window_has_batches(self) -> bool:
        """
        True if there is anything to emit in the end of stream.
        """
        return bool(self._buf) or bool(self._staged) or bool(self._pending_emit)

    async def add_batch(self, reader_id: int, batch: pa.RecordBatch) -> None:
        """
        Adds a new batch to the buffer.
        """
        now = time.perf_counter()
        if self._first_arrival_at is None:
            # starting timer right after first ever arrival
            self._first_arrival_at = now

        # update arrival stats
        self._arrival_count += 1
        self._arrived_chunk_ids.add(id(batch))

        if not self._sliding_active:
            if (now - self._first_arrival_at) < self.t0:
                # in fill phase we only append chunk in the buffer
                self._buf.append((reader_id, batch))
                self._emit_ready = False
                self._pending_emit = None
                # to track initial buffer contents
                self._initial_chunk_ids.add(id(batch))
                return
            else:
                # we switch to sliding phase
                self._sliding_active = True
                logger.info(
                    f"[ChunkSlidingBuffer] Buffer filled at t0={self.t0:.2f}s "
                    f"with {len(self._buf)} chunks"
                )

        # in sliding phase we take one chunk from the buffer,
        # stage it for emission, and replace it with the new one.
        if not self._buf:
            self._buf.append((reader_id, batch))
            return

        idx = self._rng.randrange(len(self._buf))
        retrieved_chunk = self._buf[idx]
        self._buf[idx] = (reader_id, batch)

        self._stage(retrieved_chunk)

        # track stats
        # self._emission_count += 1
        # if self._emission_count % 100 == 0:
        #     logger.info(
        #         f"[ChunkSlidingBuffer] Emissions={self._emission_count}, "
        #         f"BufferSize={len(self._buf)}"
        #     )

        # # preparing chunk for emission
        # self._pending_emit = chunk_to_emit
        # self._emit_ready = True

    def _stage(self, retrieved_chunk: Record) -> None:
        """
        Stages a chunk for emission.
        """
        if not self._staged:
            self._staged_start_at = time.perf_counter()
        self._staged.append(retrieved_chunk)

    def _emit_from_staged(self) -> None:
        """
        Moves staged chunks into the pending emit window.
        """
        if not self._staged:
            return
        self._pending_emit = self._staged
        self._staged = []
        self._staged_start_at = None
        self._emit_ready = True

    async def on_window_expire(self) -> List[Record]:
        """
        Return pending micro-batch if:
            - delta_t timeout has come and we have staged chunks to emit.
        """
        # we check if we need to emit from staged
        if not self._emit_ready and self._staged and self._staged_start_at is not None:
            if self.delta_t is not None:
                elapsed = time.perf_counter() - self._staged_start_at
                if elapsed >= self.delta_t:
                    self._emit_from_staged()

        if not self._emit_ready or not self._pending_emit:
            return []

        out = self._pending_emit
        self._pending_emit = []
        self._emit_ready = False

        # count per chunk emitted
        self._emission_count += len(out)

        # return (rid, batch) pairs
        return out

    async def drain_all(self) -> List[Record]:
        """
        Pops all remaining chunks in random order so the buffer ends empty.
        """
        out: List[Record] = []
        # emit staged
        if self._staged:
            out.extend(self._staged)
            self._emission_count += len(self._staged)
            self._staged = []
            self._staged_start_at = None
        while self._buf:
            idx = self._rng.randrange(len(self._buf))
            retrieved_chunk = self._buf.pop(idx)
            out.append(retrieved_chunk)
            self._emission_count += 1
        return out

    @property
    def arrival_count(self) -> int: return self._arrival_count
    @property
    def emission_count(self) -> int: return self._emission_count
    @property
    def arrived_ids(self) -> set[int]: return self._arrived_chunk_ids
