import io
import re
from collections import defaultdict
from math import ceil
from typing import List, Tuple, Union
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.ipc as ipc


def select_schema_sample(urls: List[str]) -> List[str]:
    """
    Selects a sample of URLs for schema inference.
    Returns a list of URLs to be used for schema inference.
    Args:
        urls (List[str]): List of URLs to select from.
    Returns:
        List[str]: Sampled URLs.
    """
    n = len(urls)
    percentage = ceil(0.3 * n)  # 30% of total files
    minimum = min(n, 5)  # minimum of 5 files, or less if total < 5
    sample_size = max(percentage, minimum)
    return urls[:sample_size]

def extract_file_id(url: str) -> str:
    """Extracts file name ID from URL,
    e.g., '2016-06'.
    """
    filename = urlparse(url).path.split("/")[-1]
    match = re.search(r"\d{4}-\d{2}", filename)
    return match.group(0) if match else filename.replace(".csv.bz2", "")


def build_read_options(
    block_size: int, skip_rows: int = 0
) -> pa_csv.ReadOptions:
    """
    Builds ReadOptions for the Arrow CSV reader
    with given block size and skip_rows parameters.
    """
    return pa_csv.ReadOptions(
        use_threads=True,
        block_size=block_size,
        skip_rows=skip_rows
    )


def build_parse_options() -> pa_csv.ParseOptions:
    """
    Builds ParseOptions for the Arrow CSV reader.
    """
    return pa_csv.ParseOptions(
        delimiter=",",
        quote_char='"',
        double_quote=True,
        newlines_in_values=False,
    )


def build_convert_options(
        unified: pa.Schema
) -> pa_csv.ConvertOptions:
    """
    Builds ConvertOptions to enforce the unified schema during CSV read.
    """
    return pa_csv.ConvertOptions(
        column_types={field.name: field.type for field in unified},
        include_columns=list(unified.names),
    )


def find_null_only_columns(
    results: List[Tuple[int, str, pa.Schema, pa.RecordBatch]]
) -> List[str]:
        """
        Identifies columns that are null
        in every first chunk across all samples.
        """
        null_counts = defaultdict(int)
        total = len(results)
        for file_id, _url, _schema, chunk in results:
            for col in chunk.schema.names:
                arr = chunk.column(chunk.schema.get_field_index(col))
                if arr.null_count == chunk.num_rows:
                    null_counts[col] += 1
        return [col for col, cnt in null_counts.items() if cnt == total]


def shuffle_arrow_rows(
    batch_or_table: Union[pa.RecordBatch, pa.Table],
) -> Union[pa.RecordBatch, pa.Table]:
    """
    Shuffles the rows of a PyArrow RecordBatch
    or Table using a random permutation.

    Args:
        - batch_or_table (Union[pa.RecordBatch, pa.Table]):
            The data to be shuffled.

    Returns:
        Union[pa.RecordBatch, pa.Table]: The shuffled data of the same type.
    """
    num_rows = batch_or_table.num_rows
    perm = pa.array(np.random.permutation(num_rows), type=pa.int64())

    shuffled = pa.compute.take(batch_or_table, perm)

    # checks if return type matches input
    if isinstance(batch_or_table, pa.RecordBatch) and isinstance(
        shuffled, pa.Table
    ):
        return shuffled.to_batches()[0]  # converts back to RecordBatch
    return shuffled


def serialize_batch(batch: pa.RecordBatch) -> bytes:
    """
    Serializes a RecordBatch into Arrow-IPC bytes.
    """
    sink = io.BytesIO()
    with ipc.RecordBatchStreamWriter(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue()


def serialize_table(table: pa.Table) -> bytes:
    """
    Serializes an entire Arrow Table into one IPC byte stream.
    """
    sink = io.BytesIO()
    # opens a stream writer that can write whole tables
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()
