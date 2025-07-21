import random
import numpy as np
import io
import pyarrow as pa
import pyarrow.ipc as ipc

# logger for tracking the flow
import logging
logger = logging.getLogger(__name__)


def set_read_options(
        block_size: int,
        skip_rows: int = 0
    ) -> pa.csv.ReadOptions:
    """
    Creates ReadOptions for the Arrow CSV reader
    with given block size and skip_rows parameters.
    """
    return pa.csv.ReadOptions(
        use_threads=True,
        block_size=block_size,
        skip_rows=skip_rows
    )

def set_parse_options() -> pa.csv.ParseOptions:
    """
    Create ParseOptions for the Arrow CSV reader.
    """
    return pa.csv.ParseOptions(
        delimiter=",",
        quote_char='"',
        double_quote=True,
        newlines_in_values=False
    )

def shuffle_arrow_batch(batch: pa.RecordBatch) -> pa.RecordBatch:
    """
    Shuffles the rows of a PyArrow RecordBatch using a random permutation.
    """
    num_rows = batch.num_rows
    perm = np.random.permutation(num_rows)
    return batch.take(pa.array(perm, type=pa.int32()))

def emit_window_bytes(
    buffer: list[tuple[int, pa.RecordBatch]],
    target_chunk_bytes: int
) -> list[bytes]:
    """
    1) Concatenates all RecordBatches in buffer into one Table
    2) Permutes all rows
    3) Serializes entire Table into IPC bytes
    4) Splits that byte stream into slices of up to target_chunk_bytes
    """
    # picking the schema of the very first batch in this window
    ref_schema = buffer[0][1].schema

    # casts all batches in the buffer to that schema
    batches = [(rid, (batch if batch.schema.equals(ref_schema) else batch.cast(ref_schema)))
            for rid, batch in buffer]

    # building combined Table from RecordBatches
    table = pa.Table.from_batches([b for _, b in batches], schema=ref_schema)

    # shuffling rows inside the Table
    total_rows = table.num_rows
    perm = pa.array(np.random.permutation(total_rows), type=pa.int64())
    shuffled = table.take(perm)

    # serializing whole shuffled Table
    raw_byte_stream = _serialize_table(shuffled)

    # choping into byte-sized chunks
    chunks = [
        raw_byte_stream[i : i + target_chunk_bytes]
        for i in range(0, len(raw_byte_stream), target_chunk_bytes)
    ]
    return chunks

def serialize_batch(batch: pa.RecordBatch) -> bytes:
    """Serialize a RecordBatch into Arrow-IPC bytes."""
    sink = io.BytesIO()
    with ipc.RecordBatchStreamWriter(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue()

def serialize_table(table: pa.Table) -> bytes:
    """
    Serialize an entire Arrow Table into one IPC byte stream.
    """
    sink = io.BytesIO()
    # opens a stream writer that can write whole tables
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()