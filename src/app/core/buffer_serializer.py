import random
import asyncio
from typing import List, Tuple
from pyarrow import RecordBatch
from .utils import serialize_batch

class BufferSerializer:
    """
    Handles serialization of RecordBatches into Arrow IPC bytes.
    It can shuffle the rows and split the serialized data into chunks.
    """
    def __init__(self, target_bytes: int):
        """
        Initializes the WindowSerializer with the target byte size for chunks.
        Args:
            target_bytes (int): The maximum size of each serialized chunk in bytes.
        """
        self.target_bytes = target_bytes

    async def process_window(
        self, 
        window: List[Tuple[int, RecordBatch]]
    ) -> List[bytes]:
        """
        Does a shuffle of buffered batches,
        and serializes each to IPC bytes
        """
        random.shuffle(window)
        await asyncio.sleep(0)

        # serializing each batch
        chunks: List[bytes] = []
        for rid, batch in window:
            chunks.append(serialize_batch(batch))
        return chunks