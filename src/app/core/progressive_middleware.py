import logging
import fsspec
from typing import Optional
import random
import asyncio
import pyarrow.csv as pa_csv
import pyarrow as pa
import numpy as np
import time
from collections import defaultdict
from collections import deque

# logger for tracking the flow
logger = logging.getLogger(__name__)

COLUMN_TYPES = {
    "VendorID": pa.int64(),
    "lpep_pickup_datetime": pa.timestamp("s"),
    "Lpep_dropoff_datetime": pa.timestamp("s"),
    "store_and_fwd_flag": pa.string(),
    "RatecodeID": pa.int64(),
    "PULocationID": pa.int64(),
    "DOLocationID": pa.float64(),
    "passenger_count": pa.float64(),
    "trip_distance": pa.float64(),
    "fare_amount": pa.float64(),
    "extra": pa.float64(),
    "mta_tax": pa.float64(),
    "tip_amount": pa.float64(),
    "tolls_amount": pa.float64(),
    "ehail_fee": pa.float64(),
    "improvement_surcharge": pa.float64(),
    "total_amount": pa.float64(),
    "payment_type": pa.float64(),
    "trip_type": pa.float64(),
}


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
    - discovers and opens multiple remote CSV files matching a URL pattern.
    - opens and decompresses `.bz2`-compressed files.
    - reads data in Arrow RecordBatch chunks using PyArrow CSV reader.
    - infers schema from the first file and enforces it on others.
    - shuffles each chunk locally.
    - sends shuffled chunks asynchronously through an asyncio.Queue for consumption.

    Attributes:
        base_url (str): HTTP/HTTPS URL or glob pattern of remote CSV file(s).
        fs (fsspec.AbstractFileSystem): filesystem for remote access.
        seed (Optional[int]): for reproducibility.
    """

    def __init__(self, base_url: str, seed: Optional[int] = None) -> None:
        """
        Initializes the ProgressiveMiddleware with URL pattern and optional seed.

        Args:
            base_url (str): remote URL or glob pattern to locate one or more CSV files.
            seed (Optional[int]): seed for shuffling, if specified.
        """
        self.base_url = base_url
        self.fs = fsspec.filesystem("http")
        self.seed = seed

    def __repr__(self) -> str:
        """
        Returns a string representation of the middleware instance.
        """
        return f"<ProgressiveMiddleware url={self.base_url}>"

    def _make_read_options(self, block_size: int, skip_rows: int=0) -> pa_csv.ReadOptions:
        """
        Creates ReadOptions for the Arrow CSV reader with given block size and skip_rows.
        """
        return pa_csv.ReadOptions(
            use_threads=True,
            block_size=block_size,
            skip_rows=skip_rows,
            # skip_rows_after_names=skip_rows_after_names,
            # column_names=list(COLUMN_TYPES.keys()),
        )

    def _make_parse_options(self) -> pa_csv.ParseOptions:
        """
        Create ParseOptions for the Arrow CSV reader.
        """
        return pa_csv.ParseOptions(
            delimiter=",",
            quote_char='"',
            double_quote=True,
            newlines_in_values=False
        )

    async def process_first_file(
        self,
        file_url: str,
        block_size: int,
        # column_types: dict[str, pa.DataType] = COLUMN_TYPES
    ) -> tuple[pa.Schema, pa.RecordBatch, pa_csv.CSVStreamingReader]:
        """
        Processes the first file: opens, infers schema, and reads first batch.

        Args:
            file_url (str): URL of the first CSV file.
            block_size: size of the first chunk to infer the schema

        Returns:
            Tuple containing schema, first chunk and the CSV reader instance.
        """

        # ---STEP 1---
        # opening (synchronous) first file lazily (do not actually open it, just the info how to open it later)
        # into OpenFile bytes streaming format 
        # for example: <OpenFile url='https://...csv.bz2'>
        t1_start = time.perf_counter()
        first_file_wrapper = fsspec.open(
            file_url,
            mode="rb",
            compression="bz2",
        )
        t1_end = time.perf_counter()
        logger.info(f"Created first OpenFile object in {t1_end - t1_start:.3f} sec")

        # ---STEP 2---
        # initialization of TCP connection and sending an HTTP GET request to open the stream
        # moves the actual opening to the background thread in order not to stop the main event loop,
        # because first_file_wrapper.open is blocking operation
        t2_start = time.perf_counter()
        first_file_like_object = await asyncio.to_thread(first_file_wrapper.open)
        t2_end = time.perf_counter()
        logger.info(f"Opened the stream for the first file and established a TCP connection in {t2_end - t2_start:.3f} sec")

        # ---STEP 3---
        # set parameters to read the first block using pyarrow reader
        # convert_opts = pa_csv.ConvertOptions(column_types=column_types)
        read_opts_first_file = self._make_read_options(block_size)
        parse_opts_first_file = self._make_parse_options()

        # ---STEP 4---
        # initialization of first reader and retrieving schema + first chunk
        t_reader_start = time.perf_counter()
        reader = await asyncio.to_thread(
            pa_csv.open_csv,
            first_file_like_object,
            read_options=read_opts_first_file,
            parse_options=parse_opts_first_file,
        )

        first_chunk = await asyncio.to_thread(reader.read_next_batch)
        schema = reader.schema
        t_reader_end = time.perf_counter()
        logger.info(f"Reader created in {t_reader_end - t_reader_start:.3f}s for file: {file_url}")

        # not correct way because it is hardcoded
        # new_fields = []
        # for field in schema:
        #     if pa.types.is_integer(field.type) or (field.name == "Ehail_fee" and pa.types.is_null(field.type)):
        #         # replace integer type (or null Ehail_fee) → float64
        #         new_fields.append(pa.field(field.name, pa.float64()))
        #     else:
        #         new_fields.append(field)
        # new_schema = pa.schema(new_fields)
        # if new_schema != schema:
        #     first_chunk = first_chunk.cast(new_schema)
        #     schema = new_schema
        logger.info(f"Schema inferred: {schema}")
        return schema, first_chunk, reader

    async def stream_chunks_async(self, queue: asyncio.Queue) -> None:
        """
        This method:
        - discovers matching remote CSV files.
        - shuffles their order for initial load balancing.
        - opens the first file to infer schema and send its first chunk.
        - launches parallel tasks to open and send first chunks of other files.
        - after all readers are initialized, loops in a balanced way over them to
            read next batches without overloading any reader.
        - pushes each chunk into the given asyncio.Queue for the consumer.

        Args:
            queue (asyncio.Queue): Queue to push shuffled Arrow RecordBatches to.
        """
        try:
            # ---STEP 1--- 
            # access all the files that match the glob pattern
            glob_files = self.fs.glob(self.base_url)
            # setting seed for reproducibility
            if self.seed is not None:
                random.seed(self.seed)
            # shuffling files globally right after accessing them remotely
            random.shuffle(glob_files)
            sample_files = glob_files[:6]
            # send to the consumer the total number of files (required for latency picking)
            await queue.put(("__metadata__", {"num_readers": len(sample_files)}))

            # ---STEP 2---
            # processing first file to obtain the schema part and the first chunk
            block_size = 1_000_000  # big enough to infer the columns and corresponding types
            stream_start = time.perf_counter()
            schema, first_chunk, first_reader = await self.process_first_file(sample_files[0], block_size)
            await queue.put((0, shuffle_arrow_batch(first_chunk)))  # first reader’s chunk put in the queue
            reader_times = {0: 0.0}
            bytes_sent = defaultdict(int)
            bytes_sent[0] += first_chunk.nbytes
            # logger.info(f"Schema information {schema}, first chunk size: {len(first_chunk)}")
            
            # ---STEP 3---
            # wrap the remaining files
            t1_open_start = time.perf_counter()
            file_objs = fsspec.open_files(
                sample_files[1:],
                mode="rb",
                compression="bz2",
            )
            t1_open_end = time.perf_counter()
            logger.info(f"Created {len(file_objs)} OpenFile objects in {t1_open_end - t1_open_start:.3f} sec")
            
            
            #--- STEP 4---
            # preparing parameters that will be used in reader creation

            # ConvertOptions to prepare the schema for readers
            # after infered schema in process_first_file:
            # column_types = {}
            # for name, dtype in zip(schema.names, schema.types):
            #     column_types[name] = dtype

            schema_names = schema.names
            schema_types = schema.types

            column_types = {}
            for name, dtype in zip(schema_names, schema_types):
                if name == "Ehail_fee":
                    column_types[name] = pa.float64()
                elif pa.types.is_integer(dtype):
                    column_types[name] = pa.float64()
                else:
                    column_types[name] = dtype

            convert_opts = pa_csv.ConvertOptions(column_types=column_types)

            # convert_opts = pa_csv.ConvertOptions(column_types=COLUMN_TYPES)
            read_opts = self._make_read_options(block_size, skip_rows=1)
            parse_opts = self._make_parse_options()

            #---Step 5---
            # launches init+stream tasks for all readers in parallel
            # puts first chunks from all readers in the queue as soon as they are created
            # waits until all the readers send exactly one chunk

            readers = {0: first_reader}
            reader_times = {}
            chunk_counts = defaultdict(int)

            # function to start the reader for all the files (except the first one)
            async def _open_and_read_initial(file_obj, rid):
                f = await asyncio.to_thread(file_obj.open)
                reader = await asyncio.to_thread(pa_csv.open_csv, f, read_opts, parse_opts, convert_opts)
                t_ready = time.perf_counter() - stream_start
                chunk = await asyncio.to_thread(reader.read_next_batch)
                return rid, reader, chunk, t_ready

            # launching all tasks at once
            tasks = [
                asyncio.create_task(_open_and_read_initial(fo, rid))
                for rid, fo in enumerate(file_objs)
            ]

            # as soon as task is done for any reader, puts chunk in the queue
            def _on_first_ready(task: asyncio.Task):
                rid, reader, chunk, t_ready = task.result()
                readers[rid+1]      = reader
                reader_times[rid+1] = t_ready
                if chunk.num_rows:
                    chunk_counts[rid+1] += 1
                    bytes_sent[rid + 1] += chunk.nbytes
                    queue.put_nowait((rid+1, shuffle_arrow_batch(chunk)))
                logger.info(f"Reader#{rid+1} first-chunk ready at {t_ready:.3f}s")

            for t in tasks:
                t.add_done_callback(_on_first_ready)
            await asyncio.gather(*tasks)

            # ---Step 6---
            # when all the readers are created, continues sending chunks
            # from each reader in a balanced way so that no readers involved 
            # more than the others
            deadline = stream_start + 4.0
            rdr_ids = deque(sorted(readers.keys()))
            while rdr_ids and time.perf_counter() < deadline:
                rid = rdr_ids.popleft()
                chunk = await asyncio.to_thread(readers[rid].read_next_batch)
                if chunk.num_rows:
                    chunk_counts[rid] += 1
                    bytes_sent[rid]  += chunk.nbytes
                    await queue.put((rid, chunk))
                    rdr_ids.append(rid)

        except Exception as e:
            logger.error(f"Error in stream_chunks_async: {e}")
        finally:
            logger.info(f"Bytes sent so far: {bytes_sent}")
            total = time.perf_counter() - stream_start
            logger.info(f"Producer done in {total:.3f}s")
            await queue.put(None)