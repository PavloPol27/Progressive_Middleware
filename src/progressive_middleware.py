from progressive_middleware_config import ProgressiveMiddlewareConfig
import os
import fsspec
import pandas as pd
import asyncio
import time


class ProgressiveMiddleware:
    """
    Middleware service for progressive data access and streaming.

    This class uses configuration from `ProgressiveMiddlewareConfig`
    to initialize necessary resources such as the HTTP file system,
    and provides access to the cache directory for shuffled chunks.

    It is designed to support progressive loading, shuffling, and
    serving of large datasets from remote sources.

    Attributes:
        config (ProgressiveMiddlewareConfig): Configuration settings.
        fs (fsspec.AbstractFileSystem): HTTP file system interface for remote access.
        shuffle_cache_path (Path): Path to the local directory used to store shuffled chunks.
    """

    def __init__(self, config: ProgressiveMiddlewareConfig) -> None:
        """
        Initializes the middleware with the given configuration.

        Args:
            config (ProgressiveMiddlewareConfig): A validated configuration instance.
        """
        self.config = config
        self.fs = fsspec.filesystem("http")
        self.shuffle_cache_path = config.shuffle_cache_path

    def __repr__(self) -> str:
        """
        Returns a string representation of the middleware instance.

        Returns:
            str: A string showing the base URL and the cache path.
        """
        return f"<FileManager url={self.config.base_url}, cache={self.shuffle_cache_path}>"

    async def stream_chunks_async(
            self,
            queue: asyncio.Queue,
            chunk_size: int = 1000,
            max_rows: int = 20000
        ) -> None:
        """
        Asynchronously streams, shuffles, caches, and queues CSV chunks.

        This function:
        - Downloads the file from a URL without saving it entirely to disk.
        - Reads it in small chunks, each with a set number of rows.
        - Randomly shuffles each chunk.
        - Saves each shuffled chunk as a Parquet file in a local cache folder.
        - Puts each chunk into a queue to pass them to the consumer.

        At the end, it puts `None` in the queue to signal that all data has been sent.
        """
        start_fs = time.perf_counter()
        f = self.fs.open(self.config.base_url, mode="rb")
        end_fs = time.perf_counter()
        print(f"\nFS open time: {end_fs - start_fs:.2f}s")

        total_rows = 0
        chunk_id = 1
        start = time.perf_counter()
        try:
            for chunk_df in pd.read_csv(
                f,
                compression='bz2',
                chunksize=chunk_size,
                dtype=str
            ):
                # async shuffle (numpy.random.permutation, which is based on Fisher–Yates) using threads
                shuffled = await asyncio.to_thread(lambda df: df.sample(frac=1.0), chunk_df)

                # caching shuffled chunk
                shuffle_path = os.path.join(
                    self.config.shuffle_cache,
                    f"shuffled_{chunk_id}.parquet"
                )
                shuffled.to_parquet(shuffle_path, index=False)

                # putting in the queue shuffled DataFrame for consumer
                await queue.put(shuffled)

                # tracking
                print(f"Chunk {chunk_id} shuffled and enqueued, rows={len(shuffled)}")
                print(f"Queue size: {queue.qsize()}")

                total_rows += len(shuffled)
                if total_rows >= max_rows:
                    break
                chunk_id += 1
        finally:
            f.close()

        # final signal
        await queue.put(None)
        end = time.perf_counter()
        print(f"\nTotal processing time: {end - start:.2f} seconds")
        print(f"Finished after {chunk_id} chunks.")