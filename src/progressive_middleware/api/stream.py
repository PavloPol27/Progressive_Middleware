import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, HttpUrl

from progressive_middleware.core.progressive_streamer import (
    ProgressiveStreamer,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class StreamRequest(BaseModel):
    """
    Request model: dataset URL and timing constraints.
    - url: HTTP/HTTPS URL or glob pattern of remote CSV file(s)
    - t0: desired time to first results (seconds)
    - delta_t: desired update period between subsequent windows (seconds)
    """

    url: HttpUrl
    t0: float = Field(..., gt=0, description="Time to first results (seconds).")
    delta_t: float = Field(..., gt=0, description="Update period (seconds).")
    strategy: Literal[
        "windowed", "row_sliding_buffer", "chunk_sliding_buffer"
    ] = "row_sliding_buffer"


@router.post("/stream")
async def stream_chunks(request: StreamRequest):
    """
    Streams a single continuous Arrow IPC stream
    where the first window lasts t0,
    then windows repeat every delta_t seconds.
    """
    try:
        logger.info(
            f"Received streaming request for {request.url} " +
            f"with {request.t0} time to first results, " +
            f"{request.delta_t} update period, and {request.strategy} strategy"
        )
        streamer = ProgressiveStreamer(
            url=str(request.url),
            files_mix_seed=42,
            t0=request.t0,
            delta_t=request.delta_t,
            strategy=request.strategy
        )
        return StreamingResponse(
            streamer.stream(), media_type="application/vnd.apache.arrow.stream"
        )
    except Exception as e:
        logger.exception("Unhandled exception in stream_chunks")
        raise HTTPException(status_code=500, detail=str(e))
