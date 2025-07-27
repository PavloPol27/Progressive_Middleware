import asyncio
import logging
import random
import time
from collections import deque
from typing import Dict, Optional

import fsspec
import pyarrow as pa
import pyarrow.csv as pa_csv

from .schema_inferer import SchemaInferer
from .utils import (
    select_schema_sample,
    build_parse_options,
    build_read_options,
    shuffle_arrow_rows,
)

logger = logging.getLogger(__name__)


class Middleware:
    """
    Middleware for managing the initialization
    of readers and sending chunks to Streamer.
    This class:
        - discovers and opens multiple remote CSV files matching a URL pattern;
        - initializes readers for each file;
        - shuffles the chunks locally if a seed is provided;
        - sends the first chunks to the queue for processing.
    Attributes:
        - base_url (str): HTTP/HTTPS URL or glob pattern of remote CSV file(s).
        - seed (Optional[int]): for reproducibility of shuffling.
        - fs (fsspec.AbstractFileSystem): filesystem for remote access.
    """

    def __init__(self, base_url: str, seed: Optional[int] = None) -> None:
        """
        Initializes the Middleware with URL pattern and optional seed.

        Args:
            - base_url (str): remote URL or glob pattern
                to locate one or more CSV files.
            - seed (Optional[int]): seed for shuffling, if specified.
        """
        self.base_url = base_url
        self.seed = seed
        self.fs = fsspec.filesystem("http")

    async def create_readers(
        self, queue: asyncio.Queue
    ) -> Dict[int, pa_csv.CSVStreamingReader]:
        """
        Access remote files, initializes readers, and puts the first batches
        from all readers in the Queue
        .
        Args:
            queue (asyncio.Queue): Queue to put the initial batches.
        Returns:
            Dict[int, pa_csv.CSVStreamingReader]: mapping of reader IDs to
                initialized readers.
        """
        # ---STEP 1---
        # access all the files that match the glob pattern
        glob_files = self.fs.glob(self.base_url)
        logger.info(
            f"\n[Middleware] Found {len(glob_files)} files matching " +
            f"the pattern: {self.base_url}"
        )
        valid_files = [
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-07.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-08.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-09.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-10.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-11.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-12.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-01.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-02.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-03.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-04.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-05.csv.bz2",
            "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-06.csv.bz2",
        ]
        # setting seed for reproducibility
        if self.seed is not None:
            random.seed(self.seed)
        # shuffling files globally right after accessing them remotely
        random.shuffle(valid_files)
        sample = valid_files[:8]

        # sends to the ProgressiveStreamer the total number of files
        # (required for latency picking)
        await queue.put(("__metadata__", {"num_readers": len(sample)}))

        # ---STEP 2---
        # processing first n files to obtain the unified schema
        processor = SchemaInferer(
            urls=select_schema_sample(valid_files), block_size=50_000
        )
        unified_schema, convert_opts = await processor.process()

        # ---STEP 3---
        # opening the rest files and reading the first chunk from each file
        # with the unified schema
        start_time = time.perf_counter()
        readers: Dict[int, pa_csv.CSVStreamingReader] = {}
        tasks = []
        logger.info(
            "\n[Middleware] Starting reader initialization for " +
            f"{len(sample)} readers with unified schema..."
        )
        for idx, url in enumerate(sample):
            tasks.append(
                asyncio.create_task(
                    self._open_and_read_first(
                        idx,
                        url,
                        convert_opts,
                        skip_header=0,
                    )
                )
            )

        for task in asyncio.as_completed(tasks):
            rid, reader, chunk = await task
            readers[rid] = reader
            # shuffle locally the chunk
            await queue.put((rid, shuffle_arrow_rows(chunk)))
            logger.info(f"\n[Middleware] Reader#{rid} first chunk enqueued")
        duration = time.perf_counter() - start_time
        logger.info(
            f"\n[Middleware] Initialized {len(readers)} " +
            f"readers in {duration:.3f}s"
        )
        return readers, unified_schema

    async def _open_and_read_first(
        self,
        rid: int,
        url: str,
        convert_opts: pa_csv.ConvertOptions,
        skip_header: int = 1,
    ) -> tuple[int, pa_csv.CSVStreamingReader, pa.RecordBatch]:
        """
        Opens a CSVStreamingReader with unified convert options
        and reads the first chunk.
        """
        start = time.perf_counter()
        wrapper = fsspec.open(url, mode="rb", compression="bz2")
        f = await asyncio.to_thread(wrapper.open)
        reader = pa_csv.open_csv(
            f,
            build_read_options(50_000, skip_rows=skip_header),
            build_parse_options(),
            convert_options=convert_opts,
        )
        chunk = await asyncio.to_thread(reader.read_next_batch)
        logger.info(
            f"\n[Middleware] Initialized reader {rid} ({url}) " +
            f"in {time.perf_counter() - start:.3f}s"
        )
        return rid, reader, chunk

    async def stream_next_chunks(
        self,
        readers: Dict[int, pa_csv.CSVStreamingReader],
        queue: asyncio.Queue,
        deadline: float = 5.0,
    ) -> None:
        """
        Streams next chunks from all readers, until either:
        - all readers are exhausted, or
        - the deadline is reached.
        """
        ids = deque(sorted(readers))
        reader_done = set()
        start_time = time.perf_counter()
        while time.perf_counter() - start_time < deadline:
            if len(reader_done) == len(readers):
                logger.info("\n[STREAM] All readers exhausted.")
                break
            rid = ids.popleft()
            reader = readers[rid]
            try:
                # read_next_batch() is a blocking operation
                # and needs to be put in another thread
                chunk = await asyncio.to_thread(reader.read_next_batch)
            except StopIteration:
                reader_done.add(rid)
                continue
            if chunk.num_rows:
                await queue.put((rid, shuffle_arrow_rows(chunk)))
                ids.append(rid)
            # await asyncio.sleep(0)

        # sending EOS signal to the queue
        await queue.put(None)
        logger.info("\n[STREAM] End of stream signal sent to the queue.")
