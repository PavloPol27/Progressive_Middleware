import random
import asyncio
import numpy as np
from typing import List, Tuple
import pyarrow as pa
from pyarrow import RecordBatch

from .utils import serialize_table, shuffle_arrow_rows
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class BufferProcessor:
    """
    Handles serialization of RecordBatches into Arrow IPC bytes.
    It can shuffle the rows and split the serialized data into chunks.
    """
    def __init__(self, target_bytes: int):
        """
        Initializes the BufferProcessor with the target byte size for chunks.
        Args:
            target_bytes (int): The maximum size of each serialized chunk in bytes.
        """
        self.target_bytes = target_bytes

    async def process_buffer(
        self, 
        buffer: List[Tuple[int, RecordBatch]],
        ref_schema: pa.Schema
    ) -> List[bytes]:
        """
        Merges, shuffles, and serializes batches into IPC byte chunks.
        Returns:
            List[bytes]: List of serialized byte chunks up to target size.
        """
        if not buffer:
            return []

        await asyncio.sleep(0)

        logger.info(f"Processing window with {len(buffer)} batches")
        record_batches = [batch for _, batch in buffer]

        # combines batches into one Table
        table = pa.Table.from_batches(record_batches, schema=ref_schema)

        if not table.schema.equals(ref_schema):
            table = table.cast(ref_schema)

        # shuffles all rows in a table
        shuffled_table = shuffle_arrow_rows(table)

        # serializes the entire table into a byte stream
        raw_byte_stream = serialize_table(shuffled_table)

        # splits into chunks of up to target_bytes and returns the list
        chunks = [
            raw_byte_stream[i : i + self.target_bytes]
            for i in range(0, len(raw_byte_stream), self.target_bytes)
        ]
        return chunks