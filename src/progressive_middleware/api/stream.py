import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, HttpUrl

from progressive_middleware.core.progressive_streamer import (
    ProgressiveStreamer,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()


class StreamRequest(BaseModel):
    """
    Requests model to validate client input URL.
    Accepts only valid HTTP/HTTPS URLs.
    """

    url: HttpUrl
    seed: Optional[int] = None


@router.post("/stream")
async def stream_chunks(request: StreamRequest):
    """
    Streams shuffled Arrow-IPC bytes from the given CSV URL
    """
    try:
        logger.info(f"Received streaming request for URL: {request.url}")
        streamer = ProgressiveStreamer(
            url=str(request.url),
            seed=request.seed,
            latency=0.5,
            short_latency=0.05,
            target_bytes=1_000_000,
        )
        # TO DO:
        # replace StreamingResponse with web socket to handle real-time updates
        return StreamingResponse(
            streamer.stream(), media_type="application/vnd.apache.arrow.stream"
        )
    except Exception as e:
        logger.exception("Unhandled exception in stream_chunks")
        raise HTTPException(status_code=500, detail=str(e))
