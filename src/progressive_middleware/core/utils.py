import fsspec
import logging
import re
from collections import defaultdict
from math import ceil
from typing import List, Tuple, Union, Dict, Any
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.types as pat

from urllib.parse import urlparse
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def convert_https_to_gcs(url: str) -> str:
    """
    Converts Google Storage HTTPS URLs to gs://
    """
    if url.lower().startswith("https://storage.googleapis.com/"):
        return "gs://" + url.split("https://storage.googleapis.com/")[1]
    return url

def split_url(url: str) -> Tuple[str, str]:
    """
    Splits URL into (protocol, path_or_url).
    - For http(s): we keep full URL.
    - For cloud FS: we return protocol + bucket/key or netloc+path.
    - For file: we return protocol + plain path.
    """
    p = urlparse(url)
    protocol = (p.scheme or "file").lower()

    if protocol in ("http", "https"):
        return protocol, url
    if protocol in ("gs", "gcs"):
        return "gcs", f"{p.netloc}{p.path}"
    if protocol == "s3":
        return "s3", f"{p.netloc}{p.path}"
    if protocol in ("abfs", "abfss", "hdfs", "webhdfs"):
        return protocol, f"{p.netloc}{p.path}"
    if protocol == "file":
        return "file", p.path
    return "file", url

def create_filesystem(protocol: str, fs_kwargs: Dict[str, Any]) -> Tuple[fsspec.AbstractFileSystem, str]:
    """
    Creation of fsspec filesystem based on protocol.
    """
    if protocol in ("gcs", "gs"):
        return fsspec.filesystem("gcs", **fs_kwargs), "gcs"
    if protocol == "s3":
        return fsspec.filesystem("s3", **fs_kwargs), "s3"
    if protocol in ("abfs", "abfss"):
        return fsspec.filesystem("abfs", **fs_kwargs), protocol
    if protocol == "hdfs":
        return fsspec.filesystem("hdfs", **fs_kwargs), "hdfs"
    if protocol == "webhdfs":
        return fsspec.filesystem("webhdfs", **fs_kwargs), "webhdfs"
    if protocol in ("http", "https"):
        return fsspec.filesystem("http", **fs_kwargs), protocol
    return fsspec.filesystem("file"), "file"


def urls_to_list(
    protocol: str,
    path_or_url: str,
    fs: fsspec.AbstractFileSystem,
    *,
    allow_http_glob: bool,
    url_list: Optional[List[str]]
) -> List[str]:
    """
    Expands base url into list of file URLs, handling globbing and url lists.
    """
    has_wildcard = any(ch in path_or_url for ch in ["*", "?", "["])

    if protocol in ("http", "https"):
        # we can list file urls directly
        if url_list is not None:
            return list(url_list)
        # we try to use glob if allowed
        elif allow_http_glob:
            return fs.glob(path_or_url)
        else:
            # if a wildcard is not valid, we raise an error
            if has_wildcard:
                raise ValueError(
                    "HTTP/HTTPS globbing is typically unsupported. "
                    "Provide a manifest (list of URLs), enable allow_http_glob=True "
                    "(only if the server lists directories), or switch to a cloud FS."
                )
            return [path_or_url]

    # attaching specific system prefixes to urls
    urls = fs.glob(path_or_url)
    if protocol == "gcs":
        return [f"gs://{u}" for u in urls]
    if protocol == "s3":
        return [f"s3://{u}" for u in urls]
    if protocol in ("abfs", "abfss", "hdfs", "webhdfs"):
        return [f"{protocol}://{u}" for u in urls]
    return urls 


def build_filesystem_and_paths(
    base_url: str,
    *,
    allow_http_glob: bool = False,
    url_list: Optional[List[str]] = None,
    fs_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[fsspec.AbstractFileSystem, str, List[str]]:
    """
    Returns (fs, protocol, urls) for a base_url which may include globs.
    """
    fs_kwargs = fs_kwargs or {}

    base_url = convert_https_to_gcs(base_url)
    scheme, path_or_url = split_url(base_url)

    fs, protocol = create_filesystem(scheme, fs_kwargs)
    urls = urls_to_list(protocol, path_or_url, fs,
                        allow_http_glob=allow_http_glob,
                        url_list=url_list)
    return fs, protocol, urls


def sniff_csv_compression(url: str) -> Optional[str]:
    """
    Returns 'gzip' | 'bz2' | 'xz' | None (for raw CSV) based on file extension.
    """
    p = urlparse(url).path.lower()
    if p.endswith(".csv.gz"):
        return "gzip"
    if p.endswith(".csv.bz2"):
        return "bz2"
    if p.endswith(".csv.xz"):
        return "xz"
    if p.endswith(".csv"):
        return None
    return None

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
