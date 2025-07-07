from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import Optional
from fastapi.responses import StreamingResponse
from src.app.core.progressive_middleware import ProgressiveMiddleware
import pyarrow as pa
import pyarrow.ipc as ipc
from collections import defaultdict
import io
import time
import logging
import asyncio
import numpy as np
import random

router = APIRouter()

# logger for tracking the flow
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

TARGET_BYTES = 1_000_000


class StreamRequest(BaseModel):
    """
    Request model to validate client input URL.
    Accepts only valid HTTP/HTTPS URLs.
    """
    url: HttpUrl
    seed: Optional[int] = None

# def _serialize_table(table: pa.Table) -> bytes:
#     """
#     Serialize an entire Arrow Table into one IPC byte stream.
#     """
#     sink = io.BytesIO()
#     # opens a stream writer that can write whole tables
#     with ipc.new_stream(sink, table.schema) as writer:
#         writer.write_table(table)
#     return sink.getvalue()

def _serialize(batch: pa.RecordBatch) -> bytes:
    """Serialize a RecordBatch into Arrow-IPC bytes."""
    sink = io.BytesIO()
    with ipc.RecordBatchStreamWriter(sink, batch.schema) as w:
        w.write_batch(batch)
    return sink.getvalue()


# def emit_window_bytes(
#     buffer: list[tuple[int, pa.RecordBatch]],
#     target_chunk_bytes: int
# ) -> list[bytes]:
#     """
#     1) Concatenates all RecordBatches in buffer into one Table
#     2) Permutes all rows
#     3) Serializes entire Table into IPC bytes
#     4) Splits that byte stream into slices of up to target_chunk_bytes
#     """
#     # picking the schema of the very first batch in this window
#     ref_schema = buffer[0][1].schema

#     # casts all batches in the buffer to that schema
#     batches = [(rid, (batch if batch.schema.equals(ref_schema) else batch.cast(ref_schema)))
#             for rid, batch in buffer]

#     # building combined Table from RecordBatches
#     table = pa.Table.from_batches([b for _, b in batches], schema=ref_schema)

#     # shuffling rows inside the Table
#     total_rows = table.num_rows
#     perm = pa.array(np.random.permutation(total_rows), type=pa.int64())
#     shuffled = table.take(perm)

#     # serializing whole shuffled Table
#     raw_byte_stream = _serialize_table(shuffled)

#     # choping into byte-sized chunks
#     chunks = [
#         raw_byte_stream[i : i + target_chunk_bytes]
#         for i in range(0, len(raw_byte_stream), target_chunk_bytes)
#     ]
#     return chunks


async def stream_arrow_chunks(url: HttpUrl, seed: Optional[int] = None, latency: float = 2.0):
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
        in_q = asyncio.Queue(maxsize=10) # what's the best size: to test 
        out_q = asyncio.Queue()
        producer_task = asyncio.create_task(middleware.stream_chunks_async(in_q))

        buffer = []
        reader_chunks_in_window = defaultdict(int)
        reader_chunks_total = defaultdict(int)
        window_start: float | None = None # when the current window began
        first_chunk_received = False # for logging TTFB 
        start_time = time.perf_counter()
        window_counter = 0

        expected_reader_count = 0
        first_chunks_received = set()
        short_latency = 1.0
        using_short_latency = False


        async def schedule_emit(buf_copy: list[tuple[int, pa.RecordBatch]]):
            """
            Runs in background: does a fair shuffle of buffered batches,
            serializes each to IPC bytes, and pushes them to out_q.
            """
            # chunks = await asyncio.to_thread(emit_window_bytes, buf_copy, TARGET_BYTES)
            # for chunk in chunks:
            #     await out_q.put(chunk)
            # 1) shuffle in a thread
            await asyncio.to_thread(random.shuffle, buf_copy)

            # 2) serialize and push
            for rid, batch in buf_copy:
                data = _serialize(batch)        # turn RecordBatch -> bytes
                await out_q.put(data)

        while True:
            # getting out anything ready in the out_q
            while not out_q.empty():
                yield await out_q.get()

            # deciding timeout for this window
            current_latency = short_latency if using_short_latency else latency

            if window_start is None:
                timeout = None 
            else:
                elapsed = time.perf_counter() - window_start
                timeout = max(0, current_latency - elapsed)

            try:
                item = await asyncio.wait_for(in_q.get(), timeout=timeout)
            except asyncio.TimeoutError:
                # when window expires, copies and clears buffer immediately, then schedule the emit 
                logger.info(
                    f"[Window {window_counter} EXPIRE] emitting {len(buffer)} chunks…"
                )
                old_buffer = buffer.copy()
                buffer.clear()

                logger.info(f"[STREAM] --- Window {window_counter} STATS ---")
                for rid, count in sorted(reader_chunks_in_window.items()):
                    logger.info(f"[STREAM]   Reader #{rid} : {count} chunks")
                logger.info(f"[STREAM] ----------------------")

                reader_chunks_in_window.clear()
                window_start = None
                asyncio.create_task(schedule_emit(old_buffer))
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
                if not first_chunk_received:
                    ttfb = window_start - start_time
                    logger.info(f"Time to First Block: {ttfb:.3f}s")
                    first_chunk_received = True

            # buffering item
            buffer.append((reader_id, batch))
            reader_chunks_in_window[reader_id] += 1
            reader_chunks_total[reader_id] += 1

        # final emitting if anything remains
        if buffer:
            logger.info(
                f"[FINAL EMIT] Remaining {len(buffer)} chunks before end-of-stream"
            )
            old_buffer = buffer
            buffer = []
            await schedule_emit(old_buffer)
            while not out_q.empty():
                yield await out_q.get()
        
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
