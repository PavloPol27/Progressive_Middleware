import os
import fsspec
import pandas as pd
import asyncio
import time
from pydantic import BaseModel

# A) The compressed file (11mb) given by url firstly downloaded locally on the cached storage (by default), then is processed by chunks
# It takes 12.74s to access the filesystem and download the compressed file on the cached storage
# Chunks are processed in batches (queue of size 5) to reduce memory overhead
# The time of processing 20000 rows (20 chunks each 1000 rows) is around 0.50s
# B) If file is in cache, obviously, the access time is immediate: 0.0s
# The time of chunk processing is the same as in (A)
# C) If the compressed file is processed directly from url, the time of access is ~ 0.07s
# However the direct chunks processing (20 chunks each 1000 rows) (without shuffling) takes around 1.35s
# D) Case C) but chunks are shuffled: time 1.45s

#TO DO
# 1. Since asynchronous chunk processing is somehow not supported with pandas read_csv(), find other ways to do it
# 2. Is there any way to integrate polars read_csv to reduce time and memory overhead.

class FileManager:
    def __init__(self, base_url:str, shuffle_cache: str='shuffled_cache') -> None:
        self.base_url = base_url
        # Base script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))

        # shuffled chunk cache directory
        self.shuffle_cache = os.path.join(script_dir, shuffle_cache)

        # HTTP filesystem (streaming, no raw caching)
        self.fs = fsspec.filesystem("http")

    def __repr__(self) -> str:
        return (
            f"<FileManager url={self.base_url}, "
            f"shuffle_cache={self.shuffle_cache} "
        )

    async def _stream_chunks_async(self, queue:asyncio.Queue, chunk_size:int=1000, max_rows:int=20000) -> None:
        start_fs = time.perf_counter()
        f = self.fs.open(self.base_url, mode="rb")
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
                    self.shuffle_cache,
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