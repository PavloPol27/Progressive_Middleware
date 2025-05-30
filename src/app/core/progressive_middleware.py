import fsspec
import pandas as pd
from typing import Optional
import random
import asyncio
import logging

# logger for tracking the flow
logger = logging.getLogger(__name__)


class ProgressiveMiddleware:
    """
    Middleware for progressive remote CSV streaming.

    This class:
    - Downloads and decompresses a remote .bz2 CSV file
    - Reads it in chunks (streaming)
    - Shuffles each chunk asynchronously (to avoid blocking the event loop)
    - Sends each chunk into an asyncio queue for consumption

    Attributes:
        base_url (str): URL of the remote CSV file(s).
        fs (fsspec.AbstractFileSystem): filesystem object to open remote resources.
    """

    def __init__(self, base_url: str, seed: Optional[int] = None) -> None:
        """
        Initializes the ProgressiveMiddleware with a remote URL.

        Args:
            base_url (str): HTTP/HTTPS link to a CSV file(s)
        """
        self.base_url = base_url
        self.fs = fsspec.filesystem("http")
        self.seed = seed

    def __repr__(self) -> str:
        """
        Returns a string representation of the middleware instance.

        Returns:
            str: A string showing the base URL
        """
        return f"<ProgressiveMiddleware url={self.base_url}>"

    async def stream_chunks_async(self, queue: asyncio.Queue, chunk_size: int = 20000):
        """
        Asynchronously reads and streams CSV chunks from a remote source.

        Args:
            queue (asyncio.Queue): Queue to put shuffled chunks into.
            chunk_size (int): Number of rows per chunk read from the file.
        """
        chunk_id = 1

        try:
            glob_files = self.fs.glob(self.base_url)
            if self.seed is not None:
                random.seed(self.seed)
            random.shuffle(glob_files)
            for file in glob_files:
                logger.info(file)

            # with self.fs.open(self.base_url, mode="rb") as f:
            #     for chunk_df in pd.read_csv(
            #         f,
            #         compression='bz2',
            #         chunksize=chunk_size,
            #         dtype=str
            #     ):
            #         # async shuffle (numpy.random.permutation, which is based on Fisher–Yates) using separated thread
            #         shuffled = await asyncio.to_thread(lambda df: df.sample(frac=1.0, random_state=self.seed + chunk_id), chunk_df)
            #
            #         # puts the shuffled chunk in the queue
            #         await queue.put(shuffled)
            #
            #         logger.info(f"Chunk {chunk_id} with {len(shuffled)} rows is put in the queue")
            #         chunk_id += 1
        except Exception as e:
            logger.error(f"Error in stream_chunks_async: {e}")
        finally:
            # signal that no more chunks to process
            await queue.put(None)
            logger.info("Producer finished the work")