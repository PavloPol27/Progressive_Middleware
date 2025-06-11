import logging
from xml.etree.ElementInclude import include

import fsspec
from typing import Optional
import random
import asyncio
import pyarrow.csv as pa_csv
import time

# logger for tracking the flow
logger = logging.getLogger(__name__)


class ProgressiveMiddleware:
    """
    Middleware for progressive remote CSV streaming.

    This class:
    - Downloads and decompresses a remote .bz2 CSV file
    - Reads it in chunks (streaming)
    - Shuffles each chunk asynchronously (to avoid blocking the event loop)
    - Sends each chunk into an asyncio queue for consumption

    Attributes:
        base_url (str): URL of the remote CSV file(s).
        fs (fsspec.AbstractFileSystem): filesystem object to open remote resources.
    """

    def __init__(self, base_url: str, seed: Optional[int] = None) -> None:
        """
        Initializes the ProgressiveMiddleware with a remote URL.

        Args:
            base_url (str): HTTP/HTTPS link to a CSV file(s)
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

    async def stream_chunks_async(self, queue: asyncio.Queue, chunk_size: int = 20000):
        """
        Asynchronously reads and streams CSV chunks from a remote source.

        Args:
            queue (asyncio.Queue): Queue to put shuffled chunks into.
            chunk_size (int): Number of rows per chunk read from the file.
        """
        chunk_id = 1

        try:
            # access all the files that match the glob pattern
            glob_files = self.fs.glob(self.base_url)
            # setting seed for reproducibility
            if self.seed is not None:
                random.seed(self.seed)
            # shuffling files globally right after accessing them remotely
            random.shuffle(glob_files)

            # opening all files lazily (do not actually open it) into OpenFile bytes streaming format
            # for example: <OpenFile url='https://...csv.bz2'> and this occurs for each file
            t2 = time.perf_counter()
            file_objs = fsspec.open_files(glob_files, mode="rb", compression="bz2")
            t3 = time.perf_counter()
            logger.info(f"Created {len(file_objs)} OpenFile objects in {t3 - t2:.3f} sec")

            # semaphore to limit concurrent file opens
            semaphore = asyncio.Semaphore(5)

            # an async function to initialize one reader per file
            async def initialize_reader(file_obj):
                async with semaphore:
                    url = str(file_obj)
                    start_time = time.perf_counter()
                    logger.info(f"Opening file: {url}")
                    # since file_obj.OpenFile.open() is blocking method(blocks the main thread),
                    # -> we run the opening in the background (separate thread)
                    f = await asyncio.to_thread(file_obj.open)
                    open_time = time.perf_counter()
                    logger.info(f"File opened in {open_time - start_time:.3f}s: {url}")

                    # set the chunk size in bytes manually for the reading purposes
                    # TO DO: test different block sizes (check the number of rows in the chunk)
                    read_params = pa_csv.ReadOptions(
                        skip_rows=1,
                        use_threads=False,
                        block_size=1024 * 1024
                    )

                    parse_opts = pa_csv.ParseOptions(
                        delimiter=",",
                        quote_char='"',
                        double_quote=True,
                        newlines_in_values=False
                    )

                    reader = pa_csv.open_csv(f, read_options=read_params, parse_options=parse_opts,)
                    end_time = time.perf_counter()
                    logger.info(f"Reader created in {end_time - open_time:.3f}s: {url}")
                    return reader

            # init all readers in parallel
            t4 = time.perf_counter()
            readers = await asyncio.gather(*[initialize_reader(file) for file in file_objs])
            t5 = time.perf_counter()
            logger.info(f"Initialized {len(readers)} Arrow readers in {t5 - t4:.3f} sec")

            # an async function that reads first chunks of each files in parallel
            async def read_first_chunk(reader, idx):
                try:
                    return await asyncio.to_thread(reader.read_next_batch)
                except Exception as e:
                    logger.error(f"Error reading batch from reader {idx}: {e}")
                    raise

            # reads first batches from all readers in parallel
            t6 = time.perf_counter()
            first_chunks = await asyncio.gather(*[read_first_chunk(r, i) for i, r in enumerate(readers)])
            t7 = time.perf_counter()
            logger.info(f"Read first batches from all readers in {t7 - t6:.3f} sec")

            # for i, chunk in enumerate(first_chunks):
            #     print(f"\nFile {i + 1}:")
            #     print(f"Rows: {chunk.num_rows}, Columns: {chunk.num_columns}")
            #     print(chunk.to_pandas().tail(5))

            # # event loop creation to handle opening of multiple files asynchronously
            # loop = asyncio.get_event_loop()
            # # Open all files
            # files = fsspec.open_files(glob_files, mode='rb', compression='bz2')
            # open_files = [f.open() for f in files]  # important fix
            #
            # # Create PyArrow readers
            # readers = [pa_csv.open_csv(f) for f in open_files]
            #
            # # Read first batch from each file asynchronously
            # first_batches = await asyncio.gather(
            #     *(asyncio.to_thread(r.read_next_batch) for r in readers)
            # )
            #
            # for batch in first_batches:
            #     print(batch)
            # for file in glob_files:
            #     logger.info(file)


            # with self.fs.open(self.base_url, mode="rb") as f:
            #     for chunk_df in pd.read_csv(
            #         f,
            #         compression='bz2',
            #         chunksize=chunk_size,
            #         dtype=str
            #     ):
            #         # async shuffle (numpy.random.permutation, which is based on Fisher–Yates) using separated thread
            #         shuffled = await asyncio.to_thread(lambda df: df.sample(frac=1.0, random_state=self.seed + chunk_id), chunk_df)
            #
            #         # puts the shuffled chunk in the queue
            #         await queue.put(shuffled)
            #
            #         logger.info(f"Chunk {chunk_id} with {len(shuffled)} rows is put in the queue")
            #         chunk_id += 1
        except Exception as e:
            logger.error(f"Error in stream_chunks_async: {e}")
        finally:
            # signal that no more chunks to process
            await queue.put(None)
            logger.info("Producer finished the work")