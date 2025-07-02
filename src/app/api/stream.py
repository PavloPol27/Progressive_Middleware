from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import Optional
from fastapi.responses import StreamingResponse
from src.app.core.progressive_middleware import ProgressiveMiddleware
import pyarrow as pa
import pyarrow.ipc as ipc
from collections import defaultdict, deque
import io
import time
import logging
import asyncio
import random

router = APIRouter()

# logger for tracking the flow
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class StreamRequest(BaseModel):
    """
    Request model to validate client input URL.
    Accepts only valid HTTP/HTTPS URLs.
    """
    url: HttpUrl
    seed: Optional[int] = None

def _serialize(batch: pa.RecordBatch) -> bytes:
    """Serialize a RecordBatch into Arrow-IPC bytes."""
    sink = io.BytesIO()
    with ipc.RecordBatchStreamWriter(sink, batch.schema) as w:
        w.write_batch(batch)
    return sink.getvalue()

def balanced_shuffle(
        buffer: list[tuple[int, pa.RecordBatch]]
    ) -> list[tuple[int, pa.RecordBatch]]:
    """
    Balances batches from multiple readers in a fair order.
    """
    by_reader = defaultdict(deque)
    for rid, batch in buffer:
        by_reader[rid].append(batch)

    ordered = []
    while True:
        any_left = False
        for rid in list(by_reader):
            if by_reader[rid]:
                ordered.append((rid, by_reader[rid].popleft()))
                any_left = True
        if not any_left:
            break

    # random.shuffle(ordered)
    return ordered

async def stream_arrow_chunks(url: HttpUrl, seed: Optional[int] = None, latency: float = 20.0):
    """
    Streams shuffled Arrow IPC bytes from remote CSV in time-windowed buffers.

    Args:
        url (HttpUrl): CSV file URL.
        seed (Optional[int]): seed for reproducibility.
        latency (float): window duration in seconds.

    Yields:
        bytes: serialized Arrow RecordBatch.
    """
    try:
        middleware = ProgressiveMiddleware(str(url), seed=seed)
        queue = asyncio.Queue(maxsize=10)
        producer_task = asyncio.create_task(middleware.stream_chunks_async(queue))

        buffer = []
        reader_chunks_in_window = defaultdict(int)
        reader_chunks_total = defaultdict(int)
        window_start = None         # when the current window began
        first_chunk_sent = False    # for logging TTFB 
        start_time = time.perf_counter()
        window_counter = 0

        expected_reader_count = 0
        first_chunks_received = set()
        short_latency = 5.0
        using_short_latency = False

        while True:
            # deciding timeout for this window:
            if using_short_latency:
                current_latency = short_latency
            else:
                current_latency = latency

            if window_start is None:
                timeout = None 
            else:
                elapsed = time.perf_counter() - window_start
                timeout = max(0, latency - elapsed)

            try:
                item = await asyncio.wait_for(queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                logger.info(f"[Window {window_counter} EXPIRE] flushing {len(buffer)} chunks…")                
                ordered = balanced_shuffle(buffer)
                
                for i, (rid, batch) in enumerate(ordered, 1):
                    yield _serialize(batch)

                logger.info(f"[STREAM] --- Window {window_counter} STATS ---")
                for rid, count in sorted(reader_chunks_in_window.items()):
                    logger.info(f"[STREAM]   Reader #{rid} : {count} chunks")
                logger.info(f"[STREAM] ----------------------")

                buffer.clear()
                reader_chunks_in_window.clear()
                window_start = None
                continue

            # producer signals end-of-stream
            if item is None:
                logger.info("No more chunks to send.")
                break

            if item[0] == "__metadata__":
                expected_reader_count = item[1]["num_readers"]
                logger.info(f"[STREAM] Producer reports {expected_reader_count} readers expected.")
                continue

            reader_id, batch = item

            first_chunks_received.add(reader_id)

            if not using_short_latency and expected_reader_count and len(first_chunks_received) >= expected_reader_count:
                using_short_latency = True
                logger.info("[STREAM] All readers sent first chunks. Switching to shorter window latency.")

            # starting a new window if needed
            if window_start is None:
                window_start = time.perf_counter()
                window_counter += 1
                logger.info(f"[Window {window_counter} START] at {window_start - start_time:.2f}s")
                if not first_chunk_sent:
                    ttfb = window_start - start_time
                    logger.info(f"Time to First Block: {ttfb:.3f}s")
                    first_chunk_sent = True

            # buffering it
            logger.info(f"[Window {window_counter}] Buffering: reader #{reader_id}, {batch.num_rows} rows, queue size={queue.qsize()}")
            buffer.append((reader_id, batch))
            reader_chunks_in_window[reader_id] += 1
            reader_chunks_total[reader_id] += 1

        # final flushing if anything remains
        if buffer:
            logger.info(f"[FINAL FLUSH] Remaining {len(buffer)} chunks before end-of-stream")
            ordered = balanced_shuffle(buffer)
            for i, (reader_id, batch) in enumerate(ordered, 1):
                logger.info(f"  -> Final [{i}]: reader #{reader_id}, {batch.num_rows} rows")
                yield _serialize(batch)
        
        logger.info("[STREAM] === FINAL TOTALS ===")
        for rid, count in sorted(reader_chunks_total.items()):
            logger.info(f"[STREAM]   Reader #{rid} : {count} total chunks")
        logger.info("[STREAM] =====================")

        await producer_task

    except Exception as e:
        logger.error(f"Failed to stream chunks: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Failed to access or process the remote file at {url}"
        )


@router.post("/stream")
async def stream_chunks(request: StreamRequest):
    """
    API endpoint to stream shuffled Arrow chunks from a given csv URL.

    Client sends a JSON with two fields:
        {
            "url": "https://path.com/data.csv.bz2",
            "seed": 42
        }

    Returns:
        StreamingResponse: yields Arrow-formatted bytes progressively.
    """
    logger.info(f"Received streaming request for URL: {request.url}")
    return StreamingResponse( # sends arrow-encoded byte chunks, not arrow objects
        stream_arrow_chunks(request.url, request.seed),
        media_type="application/vnd.apache.arrow.stream"
    )