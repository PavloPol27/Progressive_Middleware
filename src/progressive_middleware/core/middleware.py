import asyncio
import logging
import random
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional

import fsspec
import pyarrow as pa
import pyarrow.types as pat
import pyarrow.csv as pa_csv
import pyarrow.compute as pc

from pyarrow import RecordBatch

from .schema_inferer import SchemaInferer
from .utils import (
    build_parse_options,
    build_read_options,
    build_convert_options,
    extract_file_id,
    select_schema_sample,
    shuffle_arrow_rows,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)   

class Middleware:
    """
    Middleware for managing the initialization
    of readers and sending chunks to Streamer.
    This class:
        - discovers and opens multiple remote CSV files matching a URL pattern;
        - initializes readers for each file;
        - shuffles the chunks locally if a seed is provided;
        - puts the chunks into the queue for processing;
        - streams the chunks to the Progressive_Streamer.
    Attributes:
        - base_url (str): HTTP/HTTPS URL or glob pattern of remote CSV file(s).
        - seed (Optional[int]): for reproducibility of shuffling.
        - fs (fsspec.AbstractFileSystem): filesystem for remote access.
    """
    
    def __init__(
        self,
        base_url: str,
        files_mix_seed: Optional[int] = None,
        chunk_size: int = 100_000
    ) -> None:
        """
        Initializes the Middleware with URL pattern and optional seed.

        Args:
            - base_url (str): remote URL or glob pattern
                to locate one or more CSV files.
            - seed (Optional[int]): seed for shuffling, if specified.
        """
        self.base_url = base_url
        self.files_mix_seed = files_mix_seed
        self.chunk_size = chunk_size

        # build read and parse options
        self._read_opts = build_read_options(
            self.chunk_size,
            skip_rows=0
        )
        self._parse_opts = build_parse_options()

        if base_url.startswith("https://storage.googleapis.com/"):
            self.protocol = "gcs"
            # strip the "https://storage.googleapis.com/" prefix for glob
            self.normalized_glob = base_url.replace(
                "https://storage.googleapis.com/", ""
            )
            self.fs = fsspec.filesystem(
                "gcs",
                token="anon",
                requester_pays=False
            )
        elif base_url.startswith("http://") or base_url.startswith("https://"):
            self.protocol = "http"
            self.normalized_glob = base_url
            self.fs = fsspec.filesystem("http")
        else:
            raise ValueError(f"Unsupported URL: {base_url}")

        # RNG for file‐ordering shuffle
        self._file_rng = (
            random.Random(files_mix_seed)
            if files_mix_seed is not None
            else random.Random()
        )

    async def create_readers(
        self, queue: asyncio.Queue
    ) -> Dict[int, pa_csv.CSVStreamingReader]:
        """
        Access remote files, initializes readers, and puts the first batches
        from all readers in the Queue.
        Args:
            queue (asyncio.Queue): Queue to put the initial batches.
        Returns:
            Dict[int, pa_csv.CSVStreamingReader]: mapping of reader IDs to
                initialized readers.
        """
        # accessing all the files that match the glob pattern
        raw_files = self.fs.glob(self.normalized_glob)
        logger.info(
            f"\n[Middleware] Found {len(raw_files)} files matching " +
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
        if self.protocol == "gcs":
            glob_files = [f"gs://{f}" for f in raw_files]
        else:
            glob_files = valid_files

        self._file_rng.shuffle(glob_files)
        sample = glob_files[:3]

        self.reader_id_to_file_id = {
            idx: extract_file_id(url)
            for idx, url in enumerate(sample)
        }
        logger.info(f"[Middleware] Reader ID to File ID mapping: {self.reader_id_to_file_id}")

        # sends to the ProgressiveStreamer the total number of files
        # (required for latency picking)
        await queue.put(("__metadata__", {"num_readers": len(sample)}))

        # processing first n files to obtain the unified schema
        inferer = SchemaInferer(
            urls=select_schema_sample(sample), chunk_size=50_000
        )
        unified_schema, convert_opts = await inferer.get_unified_schema()

        self._target_schema = unified_schema
        logger.info(
            f"\n[Middleware] Unified schema inferred: {self._target_schema}"
        )

        # opening the rest files and reading
        # the first chunk from each file
        # with the unified schema
        readers: Dict[int, pa_csv.CSVStreamingReader] = {}
        tasks = []
        start_time = time.perf_counter()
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
        Opens a CSVStreamingReader with unified convert options,
        reads the first chunk, and adds a unique ID to each row.
        """
        start = time.perf_counter()
        wrapper = fsspec.open(url, mode="rb", compression="bz2")
        file = await asyncio.to_thread(wrapper.open)
        reader = pa_csv.open_csv(
            file,
            self._read_opts,
            self._parse_opts,
            convert_options=convert_opts,
        )
        chunk = await asyncio.to_thread(reader.read_next_batch)

        logger.info(
            f"\n[Middleware] Initialized reader {rid} ({url}) " +
            f"in {time.perf_counter() - start:.3f}s"
        )
        return rid, reader, chunk

    def _safe_read(self, reader) -> Optional[RecordBatch]:
        """
        Safely reads the next batch from the reader,
        handling StopIteration if the reader is exhausted.
        Args:
            reader (pa_csv.CSVStreamingReader): The reader to read from.
        Returns:
            Optional[pa.RecordBatch]: The next batch, or None if exhausted.
        """
        try:
            return reader.read_next_batch()
        except StopIteration:
            return None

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
        while True:
            # all readers exhausted.
            if len(reader_done) == len(readers):
                logger.info("\n[STREAM] All readers exhausted.")
                break
            rid = ids.popleft()
            reader = readers[rid]
            # read_next_batch() runs in a thread,
            # but we catch StopIteration there
            chunk = await asyncio.to_thread(
                self._safe_read, 
                reader
            )
            # normal StopIteration handling
            if chunk is None:
                reader_done.add(rid)
                continue

            # puts the chunk in the queue
            if chunk.num_rows > 0:
                await queue.put((rid, shuffle_arrow_rows(chunk)))

            ids.append(rid)

        # sending EOS signal to the queue
        await queue.put(None)
        logger.info("\n[STREAM] End of stream signal sent to the queue.")
