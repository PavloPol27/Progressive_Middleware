import logging
import fsspec
from typing import Optional
import random
import asyncio
import pyarrow.csv as pa_csv
import pyarrow as pa
import numpy as np
import time
import io
from collections import defaultdict
import bz2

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
        self.seed = seed

    def __repr__(self) -> str:
        """
        Returns a string representation of the middleware instance.

        Returns:
            str: A string showing the base URL
        """
        return f"<ProgressiveMiddleware url={self.base_url}>"
    
    async def measure_signal(self, file_object, sample_bytes: int = 64_000) -> float:
        """
        Function to measure the bandwidth. It includes
        1. Network fetching (I/O)
        2. File Decompression (CPU)
        3. CSV Parsing (CPU)
        Depending on the results, the block size will be dynamically altered.
        """
        # sample_bytes is 64 KB -> it is a common network and disk I/O buffer size (benchmark it)
        # large enough to estimate timing, small enough to read quickly on slow connections
        t_signal_start = time.perf_counter()
        # 1. fetchhing $sample_bytes compressed bytes across the wire (Network I/O)
        buffer = await asyncio.to_thread(file_object.read, sample_bytes)
        end_network_time = time.perf_counter()
        logger.info(f"(Network I/O) fetching of {sample_bytes} of data in {end_network_time - t_signal_start:.3f}s")

        # 2. decompression (CPU) by applying a BZ2 algorithm
        start_decompression_time = time.perf_counter()
        bytesIO = io.BytesIO(buffer)
        end_decompression_time = time.perf_counter()
        logger.info(f"(CPU) decompression the first chunk in {end_decompression_time - start_decompression_time:.3f}s")

        # 3. parsing csv (CPU) -> text lexing, spliting on delimiters, converting to Arrow arrays
        start_parsing_time = time.perf_counter()
        table = await asyncio.to_thread(
            pa_csv.read_csv,
            bytesIO,
            pa_csv.ReadOptions(use_threads=False),
            pa_csv.ParseOptions(delimiter=',')
        )
        end_parsing_time = time.perf_counter()
        logger.info(f"(CPU) parsing CSV in {end_parsing_time - start_parsing_time:.3f}s")

        t_signal_end = time.perf_counter()
        logger.info(f"Time to access one chunk from scratch is {t_signal_end - t_signal_start:.3f}s")
        return len(data)/t_signal_obtained # bytes downloaded / time taken in seconds

    async def first_file_processing(self, file_url: str, latency: float = 0.5) -> tuple:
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
        # because first_file_obj.open is blocking operation
        t2_start = time.perf_counter()
        first_file_like_object = await asyncio.to_thread(first_file_wrapper.open)
        t2_end = time.perf_counter()
        logger.info(f"Opened the stream for the first file and established a TCP connection in {t2_end - t2_start:.3f} sec")


        # ---STEP 3---
        # reading a small probe (32 KB) to get the optimal block size
        # (big enough to infer all the columns and their types),
        # that will be used to obtain the schema
        MIN_PROBE = 32 * 1024 # 32 KB
        MAX_PROBE =  1 * 1024**2 # 1 MB
        MIN_SAMPLE_ROWS = 10 # don't know about this
        SAFE_DEFAULT_BLOCK = 256 * 1024
        probe_bytes = MIN_PROBE
        total_probe_time = 0
        decompressor = bz2.BZ2Decompressor()

        while True:
            t3_sample_start = time.perf_counter()
            decompressed = await asyncio.to_thread(first_file_like_object.read, probe_bytes)
            t3_sample_end = time.perf_counter()
            total_probe_time += t3_sample_end - t3_sample_start
            logger.info(f"Fetched {probe_bytes} bytes in {t3_sample_end - t3_sample_start:.3f}s")

            # streaming decompression
            try:
                text = decompressed.decode("utf8", errors="ignore")
            except Exception as e:
                logger.warning(f"Decompression failed: {e}")
                text = ""
                break

            lines = text.split("\n")
            header, sample_rows = lines[0], lines[1:]

            # do not consider incomplete last line
            if not text.endswith("\n"):
                sample_rows = sample_rows[:-1]

            num_rows = len(sample_rows)

            if num_rows >= MIN_SAMPLE_ROWS or probe_bytes >= MAX_PROBE:
                logger.info(f"Got {num_rows} complete sample rows")
                break
            # doubling the probe and trying again
            probe_bytes = min(probe_bytes * 2, MAX_PROBE)
            logger.info(f"Retrying with probe size: {probe_bytes} bytes")

        # average row size
        avg_row_bytes = sum(len(r) for r in sample_rows) / max(num_rows, 1)

        # measure the signal of probe processing
        if total_probe_time > 0:
            measured_signal = len(decompressed) / total_probe_time  # bytes downloaded / time taken in seconds
        else:
            measured_signal = 1_000_000  # fallback to a large bandwidth to avoid division by zero

        block_size_latency = measured_signal * latency
        block_size_rows = avg_row_bytes * MIN_SAMPLE_ROWS

        def clamp(val, min_val, max_val):
            return max(min_val, min(val, max_val))

        final_block_size = int(clamp(max(block_size_latency, block_size_rows), MIN_PROBE, MAX_PROBE))
        logger.info(f"Final block size for first chunk: {final_block_size} bytes")

        # ---STEP 4---
        # rewind the stream to start reading with pyarrow reader from byte 0
        await asyncio.to_thread(first_file_like_object.seek, 0)

        # set parameters to read the first block using pyarrow reader
        read_params_first_file = pa_csv.ReadOptions(
            use_threads=True,
            block_size=final_block_size
        )
        parse_opts_first_file = pa_csv.ParseOptions(
            delimiter=",",
            quote_char='"',
            double_quote=True,
            newlines_in_values=False
        )

        # ---STEP 5---
        # initialize first reader and retrieve schema + first chunk
        t_reader_start = time.perf_counter()
        reader = await asyncio.to_thread(
            pa_csv.open_csv,
            first_file_like_object,
            read_options=read_params_first_file,
            parse_options=parse_opts_first_file,
        )
        first_chunk = await asyncio.to_thread(reader.read_next_batch)
        schema = first_chunk.schema
        t_reader_end = time.perf_counter()
        logger.info(f"Reader created in {t_reader_end - t_reader_start:.3f}s for file: {file_url}")
        logger.info("Inferred schema: ")
        logger.info(f"  Columns: {schema.names}")
        logger.info(f"  Types: {[t for t in schema.types]}")
        logger.debug(f"  Full schema:\n{schema}")

        return schema, first_chunk



        # # ---STEP 4---
        # # decompression and parsing in-memory to infer the schema

        # # ---STEP 3--- Question to the team: 
        # # 1) Should I do the following, or there can be another strategies to pick the initial block size?
        # # 2) What is the desired latency to pick the size of the block?
        # # Quick Probing (May take additional time and slow down the TTFB)
        # # measuring network signal to configure dynamic block size
        # bandwidth = await self.measure_signal(first_file_like_object)
        # # computing the average block size necessary to be processed during $latency seconds
        # block_size = int(bandwidth * latency)
        # logger.info(f"Block size optimal for the {latency} latency is: {block_size}")

        # # ---STEP 4--- Question to the team (continuation of the previous section): 
        # # 1) If I select, for instance, the block size of 32 kb, just to read the columns and first few lines
        # # I may lose important imformation, if a) the number of columns is large so it may not be sufficient to 
        # # read the rows; b) a small number of record samples to measure available types(some have int, other float);
        # # 2) If possible: fetch the metadata information to facilitate the reading process (if not available in url,
        # # we may use Croissant ML???) -> if metadata is available, it can accelerate the ttfb, because there will be
        # # no need reading the first chunk just to read the schema;

        # # set parameters to read the first block using pyarrow reader
        # read_params_first_file = pa_csv.ReadOptions(
        #     use_threads=True, # to accelerate reading 
        #     block_size=block_size # or set it by default 
        # )
        # parse_opts_first_file = pa_csv.ParseOptions(
        #     delimiter=",",
        #     quote_char='"',
        #     double_quote=True,
        #     newlines_in_values=False
        # )

        # # ---STEP 5---
        # # initialize first reader
        # reader = await asyncio.to_thread(
        #     pa_csv.open_csv,
        #     first_file_like_object,
        #     read_options=read_params_first_file,
        #     parse_options=parse_opts_first_file,
        # )
        # chunk = await asyncio.to_thread(reader.read_next_batch)
        # schema = chunk.schema
        # end_time = time.perf_counter()
        # logger.info(f"Reader created in {end_time - start_time:.3f}s: {str(first_file)}")
        # return schema, chunk

    async def stream_chunks_async(self, queue: asyncio.Queue):
        """
        Asynchronously streams Arrow chunks from remote CSV files, shuffles them,
        and sends them into an asyncio queue for consumer to process.

        Args:
            queue (asyncio.Queue): Queue to push shuffled Arrow RecordBatches to.
        """
        try:
            # ---STEP 1--- 
            # access all the files that match the glob pattern
            glob_files = self.fs.glob(self.base_url)
            chunk_counter = defaultdict(int)
            # setting seed for reproducibility
            if self.seed is not None:
                random.seed(self.seed)
            # shuffling files globally right after accessing them remotely
            random.shuffle(glob_files)
            sample_files = glob_files[:1]
            logger.info(sample_files)

            # ---STEP 2---
            # processing first file to obtain the schema part and the first chunk
            schema, first_chunk = await self.first_file_processing(sample_files[0])
            logger.info(f"Schema information {schema}, first chunk size: {len(first_chunk)}")
            
            # ---STEP 3---
            # applying infered schema to all other file readers 
            # t2 = time.perf_counter()
            # file_objs = fsspec.open_files(
            #     sample_files,
            #     mode="rb",
            #     compression="bz2",
            # )
            # t3 = time.perf_counter()
            # logger.info(f"Created {len(file_objs)} OpenFile objects in {t3 - t2:.3f} sec")
            
            # start_time = time.perf_counter()
            

            # convert_opts = pa_csv.ConvertOptions(column_types=schema)

            # # init the rest readers in parallel
            # reader_tasks = [
            #     asyncio.create_task(self.initialize_reader(file_obj, convert_opts))
            #     for file_obj in file_objs
            # ]
            # t4 = time.perf_counter()
            # reader_id = 0
            # readers = []
            # for idx, task in enumerate(asyncio.as_completed(reader_tasks)):
            #     try:
            #         reader = await task
            #         readers.append(reader)
            #         async def read_chunks_loop(r, file_idx):
            #             while True:
            #                 batch = await asyncio.to_thread(r.read_next_batch)
            #                 if batch.num_rows == 0:
            #                     break
            #                 chunk_counter[file_idx] += 1
            #                 await queue.put(batch)
            #                 logger.info(
            #                     f"File {file_idx}: sent chunk #{chunk_counter[file_idx]}"
            #                 )
            #         asyncio.create_task(read_chunks_loop(reader, idx))
            #     except Exception as e:
            #         logger.error(f"Failed to initialize reader {idx}: {e}")
            #     reader_id += 1
            # t5 = time.perf_counter()
            # logger.info(f"Initialized {len(readers)} Arrow readers in {t5 - t4:.3f} sec")

            # logger.info("Chunks passed to client before last reader finished:")
            # for idx, count in chunk_counter.items():
            #     logger.info(f"File {idx}: {count} chunks")
        except Exception as e:
            logger.error(f"Error in stream_chunks_async: {e}")
        finally:
            # signal that no more chunks to process
            # await queue.put(None)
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

        f = await asyncio.to_thread(file_obj.open)

        open_time = time.perf_counter()
        logger.info(f"File opened in {open_time - start_time:.3f}s: {url}")

        read_params = pa_csv.ReadOptions(
            skip_rows=1,
            use_threads=True,
            block_size=1024
        )

        parse_opts = pa_csv.ParseOptions(
            delimiter=",",
            quote_char='"',
            double_quote=True,
            newlines_in_values=False
        )

        reader = await asyncio.to_thread(
            pa_csv.open_csv,
            f,
            read_options=read_params,
            parse_options=parse_opts,
            convert_options=convert_opts,
        )

        end_time = time.perf_counter()
        logger.info(f"Reader created in {end_time - open_time:.3f}s: {url}")

        return reader