import asyncio
import io
import logging
import sys
import time
import traceback
from collections import defaultdict
from typing import AsyncIterator, Callable, List, Literal, Optional, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc
from pyarrow import RecordBatch

from .buffer_strategy import BufferStrategy
from .chunk_sliding_buffer import ChunkSlidingBufferManager
from .row_sliding_buffer import RowSlidingBufferManager
from .middleware import Middleware
from .timed_window_manager import TimedWindowManager
from .utils import shuffle_arrow_rows

logger = logging.getLogger(__name__)

# FOR TESTING PURPOSES
# This dictionary will store the number of times each sample
# has been "landed" in a window across all runs.
landing_counts = defaultdict(lambda: defaultdict(int))


class ProgressiveStreamer:
    """
    Responsible for streaming, by gathering together
    reader init, windowing, and serialization.
    """

    def __init__(
        self,
        url: str,
        files_mix_seed: Optional[int] = None,
        t0: float = 0.5,
        delta_t: Optional[float] = None,
        chunk_size: int = 100_000,
        strategy: Literal[
            "windowed",
            "row_sliding_buffer", 
            "chunk_sliding_buffer"
        ] = "windowed",
        write_mode: Literal["merge_shuffle", "direct"] = "merge_shuffle",
        # FOR TESTING PURPOSES
        window_callback: Callable[
            [int, List[Tuple[int, RecordBatch]]], None
        ] | None = None,
        sample_ids: set[int] = None
        # ---------------------
    ) -> None:
        self.url = url
        self.files_mix_seed = files_mix_seed
        self.t0 = t0
        self.delta_t = delta_t
        self.chunk_size = chunk_size
        self.strategy_name = strategy
        self.write_mode = write_mode
        # FOR TESTING PURPOSES
        # self._window_callback = window_callback
        # self.sample_ids = sample_ids or set()
        # ---------------------

        # Metrics
        self.total_rows = 0
        self.reader_chunks_total = defaultdict(int)
        self.reader_rows_total = defaultdict(int)
        self.total_chunks = 0
        self.window_chunks_counts: List[int] = []
        self.window_rows_counts: List[int] = []
        self.window_processing_times: List[float] = []

    def _start_background_streaming_task(
        self, middleware, readers, queue: asyncio.Queue
    ) -> asyncio.Task:
        """
        Starts the background task for streaming next chunks.
        Logs any exception or cancellation that occurs inside the task.
        """
        task = asyncio.create_task(
            middleware.stream_next_chunks(readers, queue)
        )

        def on_producer_done(t: asyncio.Task):
            try:
                exc = t.exception()
                if exc:
                    logger.error(
                        "\n[STREAM] Background task failed with exception: %s",
                        exc,
                    )
                    # logs the traceback
                    traceback.print_exception(type(exc), exc, exc.__traceback__)
                    sys.exit(1)
            except asyncio.CancelledError:
                logger.warning("\n[STREAM] Background task was cancelled.")

        task.add_done_callback(on_producer_done)
        return task

    async def _init_stream(self):
        """
        Initialize queue, middleware, window manager,
        readers, schema, and background task.
        """
        middleware = Middleware(
            self.url,
            self.files_mix_seed,
            self.chunk_size
        )
        queue = asyncio.Queue()
        # initialization of all readers (number of readers + first chunks)
        expected_readers, unified_schema = await middleware.create_readers(
            queue
        )

        # choosing buffering strategy
        if self.strategy_name == "windowed":
            strategy: BufferStrategy = TimedWindowManager(self.t0, self.delta_t)
        elif self.strategy_name == "chunk_sliding_buffer":
            strategy = ChunkSlidingBufferManager(
                t0=self.t0,
                delta_t=self.delta_t,
                seed=self.files_mix_seed
            )
        elif self.strategy_name == "row_sliding_buffer":
            strategy = RowSlidingBufferManager(
                t0=self.t0,
                delta_t=self.delta_t,
                schema=unified_schema,
                seed=self.files_mix_seed,
            )
        else:
            raise ValueError(f"Unknown strategy: {self.strategy_name}")

        # FOR TESTING PURPOSES
        # self.reader_id_to_file_id = middleware.reader_id_to_file_id
        # id_field = field("__id__", pa.int64())
        # unified_schema = schema([id_field] + list(unified_schema))
        # ---------------------
        bg_task = self._start_background_streaming_task(
            middleware, expected_readers, queue
        )
        return queue, middleware, strategy,\
            expected_readers, unified_schema, bg_task

    async def _process_window_to_batches(
        self,
        strategy: BufferStrategy,
        unified_schema: pa.Schema,
    ) -> list[pa.RecordBatch]:
        """
        Shuffles & serializes the current buffer,
        measures per-reader and per-window metrics,
        and returns the serialized byte chunks.
        """
        # Increment the call counter
        if not hasattr(self, '_process_window_call_count'):
            self._process_window_call_count = 0
        self._process_window_call_count += 1

        buffer = await strategy.on_window_expire() # List[(reader_id, RecordBatch)]
        self.total_chunks += len(buffer)
        if not buffer:
            return []

        if isinstance(strategy, (ChunkSlidingBufferManager, RowSlidingBufferManager))\
            and self.write_mode == "direct":
            record_batches = [batch for (_rid, batch) in buffer]
            return record_batches

        # computing window-level metrics
        t0 = time.perf_counter()
        window_size = len(buffer)
        total_rows_buffer = sum(batch.num_rows for _, batch in buffer)
        self.window_chunks_counts.append(window_size)
        self.window_rows_counts.append(total_rows_buffer)
        self.total_rows += total_rows_buffer
    

        # per-reader metrics
        record_batches = []
        for reader_id, batch in buffer:
            self.reader_chunks_total[reader_id] += 1
            self.reader_rows_total[reader_id] += batch.num_rows
            record_batches.append(batch)

        # merges batches
        table = pa.Table.from_batches(
            record_batches,
            schema=unified_schema
        )
        if not table.schema.equals(unified_schema):
            table = table.cast(unified_schema)

        # shuffles rows and serialize entire table
        shuffled = shuffle_arrow_rows(table)

        # ---------- FOR TESTING PURPOSES -----------------
        # cumulative rows _before_ this window:
        # window_start = sum(self.window_rows_counts) - total_rows_buffer

        # extracts the shuffled list of IDs:
        # st = time.perf_counter()
        # id_col = shuffled_table.column("__id__")
        # mask = pc.is_in(id_col, value_set=pa.array(list(self.sample_ids)))
        # # converts mask and IDs to NumPy arrays
        # id_np = id_col.to_numpy(zero_copy_only=False)
        # mask_np = mask.to_numpy(zero_copy_only=False)
        # # finds positions and matching IDs
        # hits = np.nonzero(mask_np)[0]
        # hit_ids = id_np[mask_np]
        # # loops over only the hits
        # for rel_pos, oid in zip(hits, hit_ids):
        #     final_pos = window_start + int(rel_pos)
        #     landing_counts[oid][final_pos] += 1
        # dt = time.perf_counter() - t0
        # self.window_processing_times.append(dt)
        # -------------------------------------------------

        return shuffled.to_batches()

    async def _write_and_yield(
        self,
        batches: list[pa.RecordBatch],
        writer: pa.ipc.RecordBatchStreamWriter,
        sink_io: io.BytesIO,
        last_pos: int,
    ) -> tuple[int, bytes] | None:
        """
        Writes batches to the Arrow stream and yields only newly written bytes.

        Returns:
            (new_last_pos, data_bytes) if anything was written, else None.
        """
        if not batches:
            return None

        for b in batches:
            writer.write_batch(b)

        data_all = sink_io.getvalue()
        now_pos = len(data_all)
        if now_pos == last_pos:
            return None
        return now_pos, data_all[last_pos:now_pos]

    def _final_stats_for_windows(self) -> None:
        """
        Logs per-reader totals and overall window averages.
        """
        # logger.info("\n[STREAM] ****** FINAL TOTALS ******")
        for rid in sorted(self.reader_chunks_total):
            file_id = self.reader_id_to_file_id.get(rid, f"#{rid}")
            chunks = self.reader_chunks_total[rid]
            rows = self.reader_rows_total[rid]
            logger.info(
                f"\n[STREAM] Reader #{rid} (file: {file_id}): " +
                f"{chunks} chunks, {rows} rows"
            )

        total_windows = len(self.window_chunks_counts)
        if total_windows > 0:
            avg_rows = sum(self.window_rows_counts) / total_windows
            min_chunks = min(self.window_chunks_counts)
            max_chunks = max(self.window_chunks_counts)
            min_rows = min(self.window_rows_counts)
            max_rows = max(self.window_rows_counts)

            avg_proc = sum(self.window_processing_times) / total_windows
            min_proc = min(self.window_processing_times)
            max_proc = max(self.window_processing_times)
            logger.info(
                "\n[STREAM] Total rows streamed: " +
                f"{self.total_rows:,} rows"
            )
            logger.info(
                f"\n[STREAM] Average rows per window:   {avg_rows:.0f}"
            )
            logger.info(
                "\n[STREAM] Window chunks: " +
                f"min={min_chunks}  max={max_chunks}"
            )
            logger.info(
                "\n[STREAM] Window rows: " +
                f"min={min_rows}  max={max_rows}"
            )
            logger.info(
                f"\n[STREAM] Win. proc. time: avg={avg_proc:.3f}s  "+
                f"min={min_proc:.3f}s  max={max_proc:.3f}s"
            )
        logger.info("\n[STREAM] *******************************")

    async def stream(self) -> AsyncIterator[bytes]:
        """
        Streams shuffled Arrow IPC bytes
        from remote CSV in time-windowed buffers.

        Yields:
            List[bytes]: serialized Arrow RecordBatch chunks per window.
        """
        (
            queue,
            middleware,
            strategy,
            expected_readers,
            unified_schema,
            bg_task,
        ) = await self._init_stream()

        # throughput measurement
        start_time = time.perf_counter()
        last_report = start_time
        rows_seen = 0

        # single Arrow IPC stream
        sink_io = io.BytesIO()
        arrow_out = pa.output_stream(sink_io)
        writer = ipc.new_stream(arrow_out, unified_schema)
        last_pos = 0

        try:
            # first_chunks = set()
            while True:
                # attempts to get next item or timeout
                timeout = strategy.get_current_timeout()
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    batches = await self._process_window_to_batches(
                        strategy, unified_schema
                    )
                    result = await self._write_and_yield(batches, writer, sink_io, last_pos)
                    if result:
                        last_pos, data = result
                        yield data
                    continue

                # EOS (end-of-stream) signal
                if item is None:
                    break

                tag, body = item
                if tag == "__metadata__":  # metadata message
                    expected_readers = body["num_readers"]
                    continue

                reader_id, chunk = tag, body
                # first_chunks.add(reader_id)
                # strategy changes latency once all first chunks arrive
                await strategy.add_batch(reader_id, chunk)

                rows_seen += chunk.num_rows

                now = time.perf_counter()
                if now - last_report >= 5:
                    elapsed = now - start_time
                    rps = rows_seen / elapsed
                    logger.info(f"[THROUGHPUT] {rows_seen:,} rows in {elapsed:.2f}s = {rps:,.0f} rows/sec")
                    last_report = now

                # if window expired, emits the buffer immediately
                if strategy.check_window_is_expired():
                    batches = await self._process_window_to_batches(
                        strategy, unified_schema
                    )
                    result = await self._write_and_yield(
                        batches,
                        writer,
                        sink_io,
                        last_pos
                    )
                    if result is not None:
                        last_pos, data = result
                        yield data

            # final emit after EOS
            if strategy.check_window_has_batches():
                batches = await self._process_window_to_batches(
                    strategy, unified_schema
                )
                result = await self._write_and_yield(
                    batches,
                    writer,
                    sink_io,
                    last_pos
                )
                if result is not None:
                    last_pos, data = result
                    yield data
        finally:
            if isinstance(
                strategy, (ChunkSlidingBufferManager, RowSlidingBufferManager)
            ):
                drained = await strategy.drain_all()
                self.total_chunks += len(drained)
                if drained:
                    record_batches = [b for _, b in drained]
                    table = pa.Table.from_batches(
                        record_batches,
                        schema=unified_schema
                    )
                    if not table.schema.equals(unified_schema):
                        table = table.cast(unified_schema)
                    if isinstance(strategy, RowSlidingBufferManager)\
                        and self.write_mode == "direct":
                        # row strategy already randomizes so we write directly
                        for b in table.to_batches():
                            writer.write_batch(b)
                    else:
                        # in chunk-sliding we still want to shuffle
                        # when not in direct mode
                        shuffled = shuffle_arrow_rows(table)
                        for b in shuffled.to_batches():
                            writer.write_batch(b)

            try:
                writer.close()
            except Exception:
                pass

            data_all = sink_io.getvalue()
            if len(data_all) > last_pos:
                yield data_all[last_pos:]

            logger.info(
                f"[EOS] Total chunks emitted={self.total_chunks}"
            )

            logger.info(
                f"[EOS] Total process window calls={self._process_window_call_count}")

            end_time = time.perf_counter()
            total_elapsed = end_time - start_time
            overall_rps = rows_seen / total_elapsed if total_elapsed > 0 else 0
            logger.info(f"[THROUGHPUT FINAL] {rows_seen:,} rows in {total_elapsed:.2f}s = {overall_rps:,.0f} rows/sec")
            await bg_task

            if isinstance(strategy, ChunkSlidingBufferManager):
                logger.info(
                    f"[EOS] Total emissions={strategy.emission_count}, \n"
                    f"Final buffer size=0 (drained), \n"
                    f"Total arrivals={strategy.arrival_count}\n"
                )

            if isinstance(strategy, RowSlidingBufferManager):
                m = strategy.metrics
                logger.info(
                    "[RowSlidingBuffer][EOS] "
                    f"B={m['B']}, arrival_rows={m['arrival_rows']}, \n"
                    f"emitted_rows={m['emitted_rows']}, emitted_batches={m['emitted_batches']}, \n"
                    f"avg_k={m['avg_k']:.3f}, \n"
                    f"t_to_pylist_total={m['t_to_pylist_total']:.3f}s (total), "
                    f"t_to_pylist_avg={m['t_to_pylist_avg']:.3f}s (avg), \n"
                    f"t_append_total={m['t_append_total']:.3f}s (total), \n"
                    f"t_sample_pop_total={m['t_sample_pop_total']:.3f}s (total), \n"
                    f"t_build_batch_total={m['t_build_batch_total']:.3f}s (total), "
                    f"t_build_batch_avg={m['t_build_batch_avg']:.3f}s (avg)"
                )

        # final aggregated statistics
        # self._final_stats_for_windows()
