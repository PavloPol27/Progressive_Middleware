import asyncio
import logging
from collections import defaultdict
from typing import AsyncIterator, Optional

from .buffer_processor import BufferProcessor
from .middleware import Middleware
from .window_manager import WindowManager

logger = logging.getLogger(__name__)


class ProgressiveStreamer:
    """
    Responsible for streaming, by gathering together
    reader init, windowing, and serialization.
    """

    def __init__(
        self,
        url: str,
        seed: Optional[int] = None,
        latency: float = 0.5,
        short_latency: float = 0.05,
        target_bytes: int = 1_000_000,
    ) -> None:
        self.url = url
        self.seed = seed
        self.latency = latency
        self.short_latency = short_latency
        self.target_bytes = target_bytes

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
            except asyncio.CancelledError:
                logger.warning("\n[STREAM] Background task was cancelled.")

        task.add_done_callback(on_producer_done)
        return task

    async def stream(self) -> AsyncIterator[bytes]:
        """
        Streams shuffled Arrow IPC bytes
        from remote CSV in time-windowed buffers.

        Args:
            url (HttpUrl): CSV file URL.
            seed (Optional[int]): seed for reproducibility.
            latency (float): window duration in seconds.

        Yields:
            bytes: serialized Arrow RecordBatch.
        """
        queue = asyncio.Queue(maxsize=10)  # possible size to test
        middleware = Middleware(self.url, self.seed)
        buffer_processor = BufferProcessor(self.target_bytes)
        window_manager = WindowManager(self.latency, self.short_latency)

        # initialization of all readers (number of readers + first chunks)
        expected_readers, unified_schema = await middleware.create_readers(
            queue
        )
        self._start_background_streaming_task(
            middleware, expected_readers, queue
        )
        first_chunks: set[int] = set()
        reader_chunks_total = defaultdict(int)

        while True:
            timeout = window_manager.current_timeout()
            # attempts to get next item or timeout
            try:
                item = await asyncio.wait_for(queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                # window expired
                # shuffles the buffer and yield serialized chunks
                batch_window = window_manager.on_window_expire()
                shuffled_and_serialized_table = await buffer_processor\
                .process_buffer(
                    batch_window, unified_schema
                )
                yield shuffled_and_serialized_table
                continue

            # EOS (end-of-stream) signal
            if item is None:
                break

            tag, payload = item
            if tag == "__metadata__":
                expected_readers = payload["num_readers"]
                logger.info(f"\n{expected_readers} readers expected.")
                continue

            reader_id, chunk = tag, payload
            first_chunks.add(reader_id)

            # window_manager changes latency once all first chunks arrive
            window_manager.set_shorter_latency(first_chunks, expected_readers)

            # buffers this chunk in the current window
            window_manager.add_batch_to_buffer(reader_id, chunk)
            reader_chunks_total[reader_id] += 1

            # if window expired, emits the buffer immediately
            if window_manager.is_expired():
                batch_window = window_manager.on_window_expire()
                shuffled_and_serialized_table = await buffer_processor\
                .process_buffer(
                    batch_window, unified_schema
                )
                yield shuffled_and_serialized_table

        # final emit after EOS
        if window_manager.has_batches():
            batch_window = window_manager.on_window_expire()
            shuffled_and_serialized_table = await buffer_processor\
            .process_buffer(
                batch_window, unified_schema
            )
            yield shuffled_and_serialized_table

        logger.info("\n[STREAM] === FINAL TOTALS ===")
        for rid, count in sorted(reader_chunks_total.items()):
            logger.info(f"\n[STREAM] Reader #{rid} : {count} total chunks")
        logger.info("\n[STREAM] =====================")
