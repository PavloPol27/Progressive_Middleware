import random
import asyncio
import fsspec
import time
from typing import Optional
import pyarrow.csv as pa_csv
from collections import deque, defaultdict
from typing import Dict, Tuple
from .schema_inferer import SchemaInferer
from .utils import shuffle_arrow_batch, set_read_options, set_parse_options
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Middleware:
    """
    Middleware for managing the initialization of readers and sending chunks to Streamer.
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
            base_url (str): remote URL or glob pattern to locate one or more CSV files.
            seed (Optional[int]): seed for shuffling, if specified.
        """
        self.base_url = base_url
        self.seed = seed
        self.fs = fsspec.filesystem("http")

    async def create_readers(
            self,
            queue: asyncio.Queue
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
        # setting seed for reproducibility
        if self.seed is not None:
            random.seed(self.seed)
        # shuffling files globally right after accessing them remotely
        random.shuffle(glob_files)
        sample = glob_files[:6]

        # sends to the Streamer the total number of files (required for latency picking)
        await queue.put(("__metadata__", {"num_readers": len(sample)}))

        # ---STEP 2---
        # processing first file to obtain the schema part and the first chunk
        processor = SchemaInferer(sample[0])
        schema, chunk, reader0 = await processor.process()
        await queue.put((0, shuffle_arrow_batch(chunk)))

        #---Step 3---
        # launches initialization tasks for all readers asynchronously
        async def init_and_enqueue(url, idx):
            rid, reader, chunk = await self.init_reader(url, idx)
            await queue.put((rid, shuffle_arrow_batch(chunk)))
            logger.info(f"Reader#{rid} first chunk enqueued")
            return rid, reader

        tasks = [
            asyncio.create_task(init_and_enqueue(url, idx))
            for idx, url in enumerate(sample[1:], start=1)
        ]

        # other readers join progressively the first one 
        readers = {0: reader0}
        for task in asyncio.as_completed(tasks):
            rid, reader = await task
            readers[rid] = reader

        return readers

    async def init_reader(self, url: str, rid: int):
        """
        Initializes a reader for a given URL and returns the reader ID, reader object,
        and the first chunk.
        """
        t0 = time.perf_counter()
        wrapper = fsspec.open(url, mode="rb", compression="bz2")
        f = await asyncio.to_thread(wrapper.open)
        reader = pa_csv.open_csv(f, set_read_options(1_000_000, skip_rows=1), set_parse_options())
        chunk = await asyncio.to_thread(reader.read_next_batch)
        logger.info(f"Initialized reader {rid} in {time.perf_counter()-t0:.3f}s")
        return rid, reader, chunk

    async def stream_next_chunks(self, readers: Dict[int, pa_csv.CSVStreamingReader], 
        queue: asyncio.Queue, deadline: float = 25.0) -> None:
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
                logger.info("[STREAM] All readers exhausted.")
                break
            rid = ids.popleft()
            reader = readers[rid]
            try:
                # read_next_batch() is a blocking operation and needs to be put in another thread
                chunk = await asyncio.to_thread(reader.read_next_batch)
            except StopIteration:
                reader_done.add(rid)
                continue
            if chunk.num_rows:
                await queue.put((rid, chunk))
                ids.append(rid)
            await asyncio.sleep(0)

        # sending EOS signal to the queue
        await queue.put(None)
        logger.info("End of stream signal sent to the queue.")