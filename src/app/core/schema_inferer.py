import fsspec
import time
from typing import Optional, Tuple
import pyarrow.csv as pa_csv
import pyarrow as pa
from .utils import set_read_options, set_parse_options

import logging
logger = logging.getLogger(__name__)

class SchemaInferer:
    """
    Handles opening the first file, inferring schema, and reading initial RecordBatch.
    """
    def __init__(self, url: str, block_size: int = 1_000_000):
        """
        Initializes the SchemaInferer with the URL and block size.
        """
        self.url = url
        self.block_size = block_size

    async def process(self) -> Tuple[pa.Schema, pa.RecordBatch, pa_csv.CSVStreamingReader]:
        """
        Processes the first file: opens, infers schema, and reads first batch.

        Returns:
            Tuple containing schema, first chunk and the CSV reader instance.
        """
        # ---STEP 1---
        # opening (synchronous) first file lazily (do not actually open it, just the
        # info how to open it later) into OpenFile bytes streaming format 
        # for example: <OpenFile url='https://...csv.bz2'>
        t1 = time.perf_counter()
        wrapper = fsspec.open(self.url, mode="rb", compression="bz2")
        logger.info(f"Created OpenFile wrapper in {time.perf_counter() - t1:.3f}s")

        # ---STEP 2---
        # initialization of TCP connection and sending
        # an HTTP GET request to open the stream
        t2 = time.perf_counter()
        file_obj = await asyncio.to_thread(wrapper.open)
        logger.info(f"Opened HTTP stream in {time.perf_counter() - t2:.3f}s")

        # ---STEP 3---
        # set parameters to read the first block using pyarrow reader
        read_opts = set_read_options(self.block_size)
        parse_opts = set_parse_options()

        # ---STEP 4---
        # instantiation of first reader and retrieving schema + first chunk
        t3 = time.perf_counter()
        reader = pa_csv.open_csv(file_obj, read_opts, parse_opts)
        first_batch = reader.read_next_batch()
        schema = reader.schema
        logger.info(f"First reader ready in {time.perf_counter() - t3:.3f}s, schema: {schema}")

        return schema, first_batch, reader