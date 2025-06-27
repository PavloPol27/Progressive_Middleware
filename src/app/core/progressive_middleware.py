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
from collections import deque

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
        # because first_file_wrapper.open is blocking operation
        t2_start = time.perf_counter()
        first_file_like_object = await asyncio.to_thread(first_file_wrapper.open)
        t2_end = time.perf_counter()
        logger.info(f"Opened the stream for the first file and established a TCP connection in {t2_end - t2_start:.3f} sec")


        # ---STEP 3--- Posible Solutions to Schema Inference
        # A) Getting Metadata (using same link, but searching for schema.json file)
        # B) If no schema.json, then use some API to look for the schema for a given dataset (may be time consuming) (???)
        # C) If no schema found in the API, read a small probe by picking the optimal block size (32 KB by default (decide the best size)) 
        # D) 32 KB may not be enough just to read the header and first few lines (NewYork Taxi -> 201 rows) because
        # I may lose important imformation: (a) the number of columns is large so it may not be sufficient to read the rows and infer the types;
        # (b) a small number of record samples to measure available types(some have type(int) after 10 rows and after 200 rows it changes to float);
        # (c) not enough rows to determine the type for the column (Ehail_fee even after 13000 rows is still of type 'None', but in other files it may appear earlier)

        # Questions to the team: 
        # 1) Should I focus on this now, or there are more important tasks to do? 
        # 2) Should I do the following, or there can be another strategies to pick the initial block size?
        # 3) What is the desired latency to pick the size of the block?

        MIN_PROBE = 32 * 1024 # 32 KB
        MAX_PROBE =  1 * 1024**2 # 1 MB
        MIN_SAMPLE_ROWS = 10 # don't know about this
        probe_bytes = MIN_PROBE
        total_probe_time = 0
        decompressor = bz2.BZ2Decompressor()

        # cycle to pick the optimal block size for the first chunk (to think if necessary)
        # there is no check if all the types are infered here, so what should be done instead?
        while True:
            t_sample_start = time.perf_counter()
            # reads sample bytes from the file
            decompressed = await asyncio.to_thread(first_file_like_object.read, probe_bytes)
            t_sample_end = time.perf_counter()
            total_probe_time += t_sample_end - t_sample_start
            logger.info(f"Fetched {probe_bytes} bytes in {t_sample_end - t_sample_start:.3f}s")

            # streaming decompression
            try:
                text = decompressed.decode("utf8", errors="ignore")
            except Exception as e:
                logger.warning(f"Decompression failed: {e}")
                text = ""
                break
            
            # get header and the remaining rows
            lines = text.split("\n")
            header, sample_rows = lines[0], lines[1:]

            # does not consider incomplete last line
            if not text.endswith("\n"):
                sample_rows = sample_rows[:-1]

            num_rows = len(sample_rows)

            # compares current values of number of rows and probe bytes with static variables
            if num_rows >= MIN_SAMPLE_ROWS or probe_bytes >= MAX_PROBE:
                logger.info(f"Got {num_rows} complete sample rows")
                break

            # doubling the probe and trying again if no break
            probe_bytes = min(probe_bytes * 2, MAX_PROBE)
            logger.info(f"Retrying with probe size: {probe_bytes} bytes")

        # average row size
        avg_row_bytes = sum(len(r) for r in sample_rows) / max(num_rows, 1)

        # measures the signal of probe processing
        if total_probe_time > 0:
            measured_signal = len(decompressed) / total_probe_time  # bytes downloaded / time taken in seconds
        else:
            measured_signal = 1_000_000  # fallback to a large bandwidth to avoid division by zero

        block_size_with_latency = measured_signal * latency
        block_size_rows = avg_row_bytes * MIN_SAMPLE_ROWS

        def clamp(val, min_val, max_val):
            return max(min_val, min(val, max_val))

        final_block_size = int(clamp(max(block_size_with_latency, block_size_rows), MIN_PROBE, MAX_PROBE))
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
        # initialization of first reader and retrieving schema + first chunk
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
        # logger.debug(f"Full schema:\n{schema}")
        return schema, first_chunk, final_block_size

    async def _open_reader_and_record_time(
        self, file_obj, idx, read_opts, parse_opts, convert_opts, reader_times, t0
    ):
        """Opens a reader, records its init time, and returns it."""
        f = await asyncio.to_thread(file_obj.open)
        reader = await asyncio.to_thread(
            pa_csv.open_csv, f, read_opts, parse_opts, convert_opts
        )
        reader_times[idx] = time.perf_counter() - self._stream_start
        return reader


    async def _init_and_start_reader(self, file_obj, idx, read_opts, parse_opts, convert_opts,
        queue, chunk_counter, reader_times):
        """Opens, builds reader, records init time, then loops fetching batches until 20s."""
        # 1) open + build reader
        f = await asyncio.to_thread(file_obj.open)
        reader = await asyncio.to_thread(
            pa_csv.open_csv, f, read_opts, parse_opts, convert_opts
        )
        # record init time
        reader_times[idx] = time.perf_counter() - self._stream_start

        # 2) now fetch batches until timeout or EOF
        current_block_size = initial_block_size
        target_latency = 0.5  # seconds you’d like each batch to take
        MIN_BLOCK = 4 * 1024   # 4 KB
        MAX_BLOCK = 1 * 1024**2  # 1 MB
        recent_tp = []  # sliding list of past throughputs

        while True:
            if time.perf_counter() - self._stream_start >= 20.0:
                break

            # 1) measure network + decompression + parse times together
            t0 = time.perf_counter()
            # read_next_batch does internal I/O+decompress+parse; we break it out:
            # (a) read raw bytes
            t_net0 = time.perf_counter()
            raw_bytes = await asyncio.to_thread(reader._source.read, current_block_size)
            t_net1 = time.perf_counter()

            # (b) decompress & parse via pyarrow
            t_cpu0 = time.perf_counter()
            table = await asyncio.to_thread(
                pa_csv.read_csv,
                io.BytesIO(raw_bytes),
                pa_csv.ReadOptions(use_threads=False),
                pa_csv.ParseOptions(delimiter=",")
            )
            t_cpu1 = time.perf_counter()

            # build a RecordBatch
            batch = table.to_batches()[0]
            if batch.num_rows == 0:
                break

            # 2) compute throughputs
            net_tp = len(raw_bytes) / (t_net1 - t_net0)              # bytes/sec
            cpu_tp = len(raw_bytes) / (t_cpu1 - t_cpu0)              # bytes/sec
            sustainable_tp = min(net_tp, cpu_tp)
            recent_tp.append(sustainable_tp)
            if len(recent_tp) > 5:
                recent_tp.pop(0)

            # 3) update block size for next iteration
            avg_tp = sum(recent_tp) / len(recent_tp)
            new_block = int(target_latency * avg_tp)
            current_block_size = max(MIN_BLOCK, min(MAX_BLOCK, new_block))

            # 4) enqueue and count
            chunk_counter[idx] += 1
            await queue.put(batch)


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
            # setting seed for reproducibility
            if self.seed is not None:
                random.seed(self.seed)
            # shuffling files globally right after accessing them remotely
            random.shuffle(glob_files)
            sample_files = glob_files[:5]

            # ---STEP 2---
            # processing first file to obtain the schema part and the first chunk
            stream_start = time.perf_counter()
            schema, first_chunk, block_size = await self.first_file_processing(sample_files[0])
            await queue.put(first_chunk) # first reader’s chunk put in the queue
            chunk_counter = defaultdict(int)
            reader_times  = {0: 0.0}
            chunk_counter[0] = 1
            logger.info(f"Schema information {schema}, first chunk size: {len(first_chunk)}")
            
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
            # after infered schema in first_file_processing:
            schema_names = schema.names
            schema_types = schema.types
            # not correct way because it is hardcoded
            column_types = {}
            for name, dtype in zip(schema_names, schema_types):
                if name == "Ehail_fee":
                    column_types[name] = pa.float64()
                elif isinstance(dtype, pa.IntegerType):
                    column_types[name] = pa.float64()
                else:
                    column_types[name] = dtype

            convert_opts = pa_csv.ConvertOptions(column_types=column_types)
            # ReadOptions using the same block_size as in the first block
            read_opts = pa_csv.ReadOptions(skip_rows=1, use_threads=True, block_size=block_size)
            # ParseOptions to determine the parsing details
            parse_opts = pa_csv.ParseOptions(
                delimiter=",", quote_char='"', double_quote=True, newlines_in_values=False
            )

            #---Step 5---
            # launches all init+stream tasks in parallel, pipelined
            # build readers in parallel and record init times
            readers = []
            init_tasks = []
            for idx, fo in enumerate(file_objs):
                t0 = time.perf_counter()
                init_tasks.append(
                    asyncio.create_task(
                        self._open_reader_and_record_time(
                            fo, idx, read_opts, parse_opts, convert_opts, reader_times, t0
                        )
                    )
                )
            # wait for all readers to finish opening
            readers = await asyncio.gather(*init_tasks)

            # now we have a list of readers [reader1, reader2, …]
            # build a deque of indices so we can round-robin
            rdr_ids = deque(range(len(readers)))   # 0 to N-1

            # fetch *one* batch per reader in turn, until 20s expire or none left
            while rdr_ids and (time.perf_counter() - self._stream_start < 20.0):
                i = rdr_ids.popleft()
                reader = readers[i]
                # fetch exactly one batch
                batch = await asyncio.to_thread(reader.read_next_batch)
                if batch.num_rows:
                    chunk_counter[i+1] += 1
                    await queue.put(batch)
                    # put this reader back at the end of the queue
                    rdr_ids.append(i)
                # else EOF for this reader → it simply drops out

            # signal that we’re done
            await queue.put(None)

            # log summary
            total = time.perf_counter() - self._stream_start
            logger.info(f"Streaming stopped after {total:.3f}s")
            for idx, t in sorted(reader_times.items()):
                logger.info(f"Reader #{idx} initialized at {t:.3f}s")
            for idx, cnt in sorted(chunk_counter.items()):
                logger.info(f"Reader #{idx} sent {cnt} batches")
            # t2_reader_start = time.perf_counter()
            # reader_tasks = [
            #     asyncio.create_task(self.initialize_reader(file_obj, convert_opts))
            #     for file_obj in file_objs
            # ]
            # t2_reader_end = time.perf_counter()
            # logger.info(f"Created {len(reader_tasks)} readers in {t2_reader_end - t2_reader_start:.3f} sec")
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