from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import Optional
from fastapi.responses import StreamingResponse
from src.app.core.progressive_middleware import ProgressiveMiddleware
import pyarrow as pa
import pyarrow.ipc as ipc
import io
import time
import logging
import asyncio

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

async def stream_arrow_chunks(url: HttpUrl, seed: Optional[int] = None):
    """
        Streams shuffled chunks of a remote CSV file as Apache Arrow IPC byte streams.
        Current version works only with one remote CSV file

        Args:
        url (HttpUrl): remote dataset URL to stream.

        Yields:
            bytes: serialized Apache Arrow table
    """
    try:
        middleware = ProgressiveMiddleware(str(url), seed=seed)
        queue = asyncio.Queue(maxsize=10)

        # launches producer in the background
        producer_task = asyncio.create_task(middleware.stream_chunks_async(queue))
        start_time = time.perf_counter()
        first_chunk_sent = False

        while True: # processes chunks from the queue one by one
            chunk = await queue.get()
            if chunk is None:
                logger.info("No more chunks to send.")
                break

            try:
                table = pa.Table.from_pandas(chunk) # converts df to Arrow Table
                sink = io.BytesIO() # in-memory byte buffer for Arrow streaming
                with ipc.RecordBatchStreamWriter(sink, table.schema) as writer:
                    writer.write_table(table)
                sink.seek(0) # resets the internal pointer back to the beginning of the buffer

                if not first_chunk_sent:
                    ttfb = time.perf_counter() - start_time
                    logger.info(f"Time to First Block: {ttfb:.2f} seconds")
                    first_chunk_sent = True

                logger.info(f"Sending chunk with {chunk.shape[0]} rows")
                yield sink.read()
            except Exception as e:
                logger.error(f"Failed to process chunk: {e}")
                continue

        await producer_task # make sure that the producer finishes before function exits.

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

    Client sends a JSON with a single field:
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