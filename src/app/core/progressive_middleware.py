import logging
import concurrent.futures
import fsspec
from typing import Optional
import random
import asyncio
import pyarrow.csv as pa_csv
import pyarrow as pa
import numpy as np
import time
from collections import defaultdict

# logger for tracking the flow
logger = logging.getLogger(__name__)


def shuffle_arrow_batch(batch: pa.RecordBatch) -> pa.RecordBatch:
    """
    Shuffles the rows of a PyArrow RecordBatch using a random permutation.

    Args:
        batch (pa.RecordBatch): Input Arrow batch to be shuffled.

    Returns:
        pa.RecordBatch: Shuffled RecordBatch.
    """
    num_rows = batch.num_rows
    perm = np.random.permutation(num_rows)
    return batch.take(pa.array(perm, type=pa.int32()))


class ProgressiveMiddleware:
    """
    Middleware for progressively streaming and shuffling remote CSV files.

    This class:
    - Streams compressed CSV files from remote HTTP/HTTPS sources using fsspec.
    - Decompresses `.bz2`-compressed files in memory.
    - Reads the files in Arrow-compatible format chunks (RecordBatches).
    - Shuffles each chunk locally.
    - Sends each chunk to an asynchronous consumer using an asyncio.Queue.

    Attributes:
        base_url (str): HTTP/HTTPS URL or glob pattern of remote CSV file(s).
        fs (fsspec.AbstractFileSystem): Filesystem for remote access.
        executor (ThreadPoolExecutor): Thread pool for blocking I/O and Arrow parsing.
        seed (Optional[int]): For reproducibility.
    """

    def __init__(self, base_url: str, seed: Optional[int] = None) -> None:
        """
        Initializes the ProgressiveMiddleware with the target remote URL pattern.

        Args:
            base_url (str): Remote URL or glob pattern to locate one or more CSV files.
            seed (Optional[int]): Seed for shuffling, if specified.
        """
        self.base_url = base_url
        self.fs = fsspec.filesystem("http")
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=20)
        self.seed = seed

    def __repr__(self) -> str:
        """
        Returns a string representation of the middleware instance.

        Returns:
            str: A string showing the base URL
        """
        return f"<ProgressiveMiddleware url={self.base_url}>"

    async def stream_chunks_async(self, queue: asyncio.Queue):
        """
        Asynchronously streams Arrow chunks from remote CSV files, shuffles them,
        and sends them into an asyncio queue for consumer to process.

        Args:
            queue (asyncio.Queue): Queue to push shuffled Arrow RecordBatches to.
        """
        try:
            # access all the files that match the glob pattern
            glob_files = self.fs.glob(self.base_url)
            chunk_counter = defaultdict(int)
            # setting seed for reproducibility
            if self.seed is not None:
                random.seed(self.seed)
            # shuffling files globally right after accessing them remotely
            random.shuffle(glob_files)

            # opening all files lazily (do not actually open it) into OpenFile bytes streaming format
            # for example: <OpenFile url='https://...csv.bz2'> and this occurs for each file
            t2 = time.perf_counter()
            file_objs = fsspec.open_files(
                glob_files,
                mode="rb",
                compression="bz2",
            )
            t3 = time.perf_counter()
            logger.info(f"Created {len(file_objs)} OpenFile objects in {t3 - t2:.3f} sec")

            start_time = time.perf_counter()
            first_file = file_objs[0]
            url_1 = str(first_file)
            loop = asyncio.get_event_loop()
            f = await loop.run_in_executor(self.executor, first_file.open)
            read_params = pa_csv.ReadOptions(
                use_threads=True,  # Enable multi-threading for PyArrow
                block_size=1024 * 1024  # Larger block size for better performance
            )

            parse_opts = pa_csv.ParseOptions(
                delimiter=",",
                quote_char='"',
                double_quote=True,
                newlines_in_values=False
            )

            # first reader in thread pool to avoid blocking
            reader = await loop.run_in_executor(
                self.executor,
                lambda: pa_csv.open_csv(f, read_options=read_params, parse_options=parse_opts)
            )
            batch = await asyncio.to_thread(reader.read_next_batch)
            schema = batch.schema
            end_time = time.perf_counter()
            logger.info(f"Reader created in {end_time - start_time:.3f}s: {url_1}")

            convert_opts = pa_csv.ConvertOptions(column_types=schema)

            # init the rest readers in parallel
            reader_tasks = [
                asyncio.create_task(self.initialize_reader(file_obj, convert_opts))
                for file_obj in file_objs
            ]
            t4 = time.perf_counter()
            reader_id = 0
            readers = []
            for idx, task in enumerate(asyncio.as_completed(reader_tasks)):
                try:
                    reader = await task
                    readers.append(reader)
                    async def read_chunks_loop(r, file_idx):
                        while True:
                            chunk = await asyncio.to_thread(r.read_next_batch)
                            if batch.num_rows == 0:
                                break
                            chunk_counter[file_idx] += 1
                            await queue.put(batch)
                            logger.info(f"File {file_idx}: sent chunk #{chunk_counter[file_idx]}")
                    asyncio.create_task(read_chunks_loop(reader, idx))
                except Exception as e:
                    logger.error(f"Failed to initialize reader {idx}: {e}")
                reader_id += 1
            t5 = time.perf_counter()
            logger.info(f"Initialized {len(readers)} Arrow readers in {t5 - t4:.3f} sec")

            logger.info("Chunks passed to client before last reader finished:")
            for idx, count in chunk_counter.items():
                logger.info(f"File {idx}: {count} chunks")
        except Exception as e:
            logger.error(f"Error in stream_chunks_async: {e}")
        finally:
            # signal that no more chunks to process
            await queue.put(None)
            self.executor.shutdown(wait=False)
            logger.info("Producer finished the work")

    async def initialize_reader(self, file_obj, convert_opts):
        """
        Initializes a PyArrow CSV reader for a single remote compressed file.

        Args:
            file_obj: A single fsspec OpenFile object that represents the .bz2 CSV file.
            convert_opts (ConvertOptions): Arrow options specifying the column schema to reduce the processing time.

        Returns:
            pa_csv.CSVReader: Initialized Arrow CSV reader instance.
        """
        url = str(file_obj)
        start_time = time.perf_counter()

        logger.info(f"Opening file: {url}")

        # custom thread pool instead of default asyncio.to_thread()
        loop = asyncio.get_event_loop()
        f = await loop.run_in_executor(self.executor, file_obj.open)

        open_time = time.perf_counter()
        logger.info(f"File opened in {open_time - start_time:.3f}s: {url}")

        read_params = pa_csv.ReadOptions(
            skip_rows=1,
            use_threads=True,
            block_size=1024 * 1024
        )

        parse_opts = pa_csv.ParseOptions(
            delimiter=",",
            quote_char='"',
            double_quote=True,
            newlines_in_values=False
        )

        reader = await loop.run_in_executor(
            self.executor,
            lambda: pa_csv.open_csv(
                f,
                read_options=read_params,
                parse_options=parse_opts,
                convert_options=convert_opts
            )
        )

        end_time = time.perf_counter()
        logger.info(f"Reader created in {end_time - open_time:.3f}s: {url}")

        return reader