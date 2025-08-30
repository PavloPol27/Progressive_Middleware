import io
import re
from collections import defaultdict
import copy
from math import ceil
from typing import List, Tuple, Union
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.ipc as ipc
import pyarrow.types as pat
import pyarrow.compute as pc

import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  

# TESTS ARE DONE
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

# TESTS ARE DONE
def extract_file_id(url: str) -> str:
    """Extracts file name ID from URL,
    e.g., '2016-06'.
    """
    filename = urlparse(url).path.split("/")[-1]
    match = re.search(r"\d{4}-\d{2}", filename)
    if match:
        return match.group(0)
    
    # list of possible file extensions to remove
    extensions = [
        '.csv', '.csv.gz', '.csv.bz2', '.csv.xz', '.parquet', '.arrow'
    ]
    
    # removes extension from filename
    result = filename
    for ext in extensions:
        if filename.endswith(ext):
            result = filename.replace(ext, "")
            break
    
    return result

# TESTS ARE DONE
def align_types_for_schema(schemas: List[pa.Schema]) -> pa.Schema:
    """
    Aligns the types from all schemas to a common format.
    Follows the next hierarchy:
        string > timestamp > float > int
    """
    aligned_fields = []
    for field in schemas[0]:
        field_name = field.name
        field_type = field.type

        # checks if the field exists in all schemas
        if all(field_name in schema.names for schema in schemas):
            # gets the types from all schemas
            types = [schema.field(field_name).type for schema in schemas]
            # aligns types according to the hierarchy
            if any(pat.is_string(t) for t in types):
                aligned_fields.append(pa.field(field_name, pa.string()))
            elif any(pat.is_timestamp(t) for t in types):
                aligned_fields.append(pa.field(field_name, pa.timestamp("ms")))
            elif any(pat.is_floating(t) for t in types):
                aligned_fields.append(pa.field(field_name, pa.float64()))
            else:
                aligned_fields.append(pa.field(field_name, pa.int64()))
        else:
            aligned_fields.append(pa.field(field_name, field_type))

    return pa.schema(aligned_fields)


# TESTS ARE DONE
def find_and_drop_null_only_columns(
    results: List[Tuple[int, str, pa.Schema, pa.RecordBatch]],
    common_schema: pa.Schema
) -> pa.Schema:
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
        columns_to_drop = [col for col, cnt in null_counts.items() if cnt == total]
        kept_columns = [
            common_schema.field(name) for name in common_schema.names
            if name not in columns_to_drop
        ]
        return pa.schema(kept_columns)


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
        timestamp_parsers=[
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%f",
        ],
    )


# TESTS ARE DONE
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


# TESTS ARE DONE
def serialize_batch(batch: pa.RecordBatch) -> bytes:
    """
    Serializes a RecordBatch into Arrow-IPC bytes.
    """
    sink = io.BytesIO()
    with ipc.RecordBatchStreamWriter(sink, batch.schema) as writer:
        writer.write_batch(batch)
    return sink.getvalue()


# TESTS ARE DONE
def serialize_table(table: pa.Table) -> bytes:
    """
    Serializes an entire Arrow Table into one IPC byte stream.
    """
    sink = io.BytesIO()
    # opens a stream writer that can write whole tables
    with ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()
