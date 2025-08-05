import asyncio
import logging
import random
from collections import defaultdict, deque
from typing import Dict, List, Optional

import fsspec
import pyarrow as pa
import pyarrow.csv as pa_csv
from pyarrow import RecordBatch

from .schema_inferer import SchemaInferer
from .utils import (
    build_parse_options,
    build_read_options,
    extract_file_id,
    select_schema_sample,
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
    # FOR TESTING PURPOSES
    _cached_offsets = None
    _cached_row_counts = None
    _cached_url_order = None
    # ------------------------
    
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
        # FOR TESTING PURPOSES

        # local row counter (per reader)
        self._reader_row_counter = defaultdict(int)

        if Middleware._cached_offsets is None:
            if self.protocol == "gcs":
                raw = self.fs.glob(self.normalized_glob)
                urls = [f"gs://{path}" for path in raw]
            else:
                urls = [self.base_url]

            self._file_rng.shuffle(urls)
            Middleware._cached_url_order = urls

            counts_map = {
                "green_tripdata_2015-07(10).csv.bz2": 154167,
                "green_tripdata_2015-08(10).csv.bz2": 153234,
                "green_tripdata_2015-09(10).csv.bz2": 149492,
                "green_tripdata_2015-10(10).csv.bz2": 163053,
                "green_tripdata_2015-11(10).csv.bz2": 152998,
                "green_tripdata_2015-12(10).csv.bz2": 160829,
                "green_tripdata_2016-01(10).csv.bz2": 144528,
                "green_tripdata_2016-02(10).csv.bz2": 151072,
                "green_tripdata_2016-03(10).csv.bz2": 157639,
                "green_tripdata_2016-04(10).csv.bz2": 154392,
                "green_tripdata_2016-05(10).csv.bz2": 153698,
                "green_tripdata_2016-06(10).csv.bz2": 140472,
            }
            counts: List[int] = []
            for url in urls:
                filename = url.rsplit("/", 1)[-1]
                try:
                    counts.append(counts_map[filename])
                except KeyError:
                    raise ValueError(f"Unknown file in URL order: {filename}")

            Middleware._cached_row_counts = counts

            offsets: List[int] = []
            off = 0
            for cnt in counts:
                offsets.append(off)
                off += cnt
            Middleware._cached_offsets = offsets

        self.url_order = Middleware._cached_url_order
        self.file_row_counts = Middleware._cached_row_counts
        self.file_offsets = Middleware._cached_offsets
        # -----------------------------------------------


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

        # raw_files = self.fs.glob(self.normalized_glob)
        # sample = self.url_order
        # self.reader_id_to_file_id = {
        #     idx: extract_file_id(url) for idx, url in enumerate(sample)
        # }
        # logger.info(
        #     f"\n[Middleware] Found {len(sample)} files matching " +
        #     f"the pattern: {self.base_url}"
        # )

        # valid_files = [
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-07.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-08.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-09.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-10.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-11.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2015-12.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-01.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-02.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-03.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-04.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-05.csv.bz2",
        #     "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-06.csv.bz2",
        # ]
        # if self.protocol == "gcs":
        #     glob_files = [f"gs://{f}" for f in raw_files]
        # else:
        #     glob_files = valid_files

        # self._file_rng.shuffle(glob_files)
        # sample = glob_files
        sample = self.url_order

        self.reader_id_to_file_id = {
            idx: extract_file_id(url)
            for idx, url in enumerate(sample)
        }

        # sends to the ProgressiveStreamer the total number of files
        # (required for latency picking)
        await queue.put(("__metadata__", {"num_readers": len(sample)}))

        # ---STEP 2---
        # processing first n files to obtain the unified schema
        processor = SchemaInferer(
            urls=select_schema_sample(sample), chunk_size=50_000
        )
        unified_schema, convert_opts = await processor.process()

        # ---STEP 3---
        # opening the rest files and reading
        # the first chunk from each file
        # with the unified schema
        # start_time = time.perf_counter()
        readers: Dict[int, pa_csv.CSVStreamingReader] = {}
        tasks = []
        # logger.info(
        #     "\n[Middleware] Starting reader initialization for " +
        #     f"{len(sample)} readers with unified schema..."
        # )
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
            # logger.info(f"\n[Middleware] Reader#{rid} first chunk enqueued")
        # duration = time.perf_counter() - start_time
        # logger.info(
        #     f"\n[Middleware] Initialized {len(readers)} " +
        #     f"readers in {duration:.3f}s"
        # )
        return readers, unified_schema

    def _add_ids(self, rid: int, chunk: RecordBatch) -> RecordBatch:
        base = self.file_offsets[rid]
        start = self._reader_row_counter[rid]
        n = chunk.num_rows
        ids = pa.array(
            list(range(base + start, base + start + n)),
            type=pa.int64()
        )
        self._reader_row_counter[rid] += n
        return RecordBatch.from_arrays(
            [ids] + chunk.columns, names=['__id__'] + chunk.schema.names
        )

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
        # start = time.perf_counter()
        wrapper = fsspec.open(url, mode="rb", compression="bz2")
        f = await asyncio.to_thread(wrapper.open)
        reader = pa_csv.open_csv(
            f,
            build_read_options(self.chunk_size, skip_rows=skip_header),
            build_parse_options(),
            convert_options=convert_opts,
        )
        chunk = await asyncio.to_thread(reader.read_next_batch)

        # --- FOR TESTING PURPOSES ---
        chunk = self._add_ids(rid, chunk)
        # ----------------------------

        # logger.info(
        #     f"\n[Middleware] Initialized reader {rid} ({url}) " +
        #     f"in {time.perf_counter() - start:.3f}s"
        # )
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
            if len(reader_done) == len(readers):
                # logger.info("\n[STREAM] All readers exhausted.")
                break
            rid = ids.popleft()
            reader = readers[rid]
            # read_next_batch() runs in a thread,
            # but we catch StopIteration there
            chunk = await asyncio.to_thread(self._safe_read, reader)
            if chunk is None:
                reader_done.add(rid)
                # logger.info(f"[STREAM] Reader #{rid} fully exhausted.")
                continue

            # --- FOR TESTING PURPOSES ---
            chunk = self._add_ids(rid, chunk)
            # ----------------------------

            if chunk.num_rows > 0:
                await queue.put((rid, shuffle_arrow_rows(chunk)))
            ids.append(rid)

        # sending EOS signal to the queue
        await queue.put(None)
        # logger.info("\n[STREAM] End of stream signal sent to the queue.")
