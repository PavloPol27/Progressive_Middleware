import asyncio
import logging
import time
from collections import defaultdict
from typing import List, Tuple

import fsspec
import pyarrow as pa
import pyarrow.csv as pa_csv

from .utils import set_parse_options, set_read_options

logger = logging.getLogger(__name__)


class SchemaInferer:
    """
    Infers a unified schema across multiple CSV files,
    drops columns that are null in every sample, and
    prepares readers + first batches cast to that schema.
    """

    def __init__(self, urls: str, block_size: int = 1_000_000):
        """
        Initializes the SchemaInferer with the URL and block size.
        """
        self.urls = urls
        self.block_size = block_size

    async def _infer_for_one_file(
        self, url: str, file_id: int
    ) -> Tuple[int, str, pa.Schema, pa.RecordBatch]:
        """
        Infers schema and reads the first chunk from a single file.
        """
        # ---STEP 1---
        # opening (synchronous) first file lazily
        # (do not actually open it, just the info
        # how to open it later) into OpenFile bytes streaming format
        # for example: <OpenFile url='https://...csv.bz2'>
        t1 = time.perf_counter()
        wrapper = fsspec.open(url, mode="rb", compression="bz2")
        logger.info(
            f"Created OpenFile wrapper in {time.perf_counter() - t1:.3f}s"
        )

        # ---STEP 2---
        # initialization of TCP connection and sending
        # an HTTP GET request to open the stream
        t2 = time.perf_counter()
        f = await asyncio.to_thread(wrapper.open)
        logger.info(
            f"HTTP GET request for {url} in {time.perf_counter() - t2:.3f}s"
        )

        # ---STEP 4---
        # instantiating a reader and retrieving schema + first chunk
        try:
            reader = pa_csv.open_csv(
                f, set_read_options(self.block_size), set_parse_options()
            )
            logger.info(
                f"Number of columns in schema: {len(reader.schema)} " +
                f"for file {url}"
            )
            chunk = await asyncio.to_thread(reader.read_next_batch)
        except Exception as e:
            logger.error(f"[Infer][Error] file_id={file_id}, url={url}: {e!r}")
            raise RuntimeError(
                f"Failed to parse {url!r} (file_id={file_id})"
            ) from e
        duration = time.perf_counter() - t1
        schema = reader.schema
        # Log schema info
        fields_info = ", ".join(f"{f.name}:{f.type}" for f in schema)
        logger.info(
            f"[Infer] File {file_id} ({url}) schema ({len(schema)} fields):"
            f" {fields_info}; took {duration:.3f}s"
        )
        return file_id, url, reader.schema, chunk

    async def infer_schemas_and_batches(
        self,
    ) -> List[Tuple[int, str, pa.Schema, pa.RecordBatch]]:
        """
        Launches concurrent inference for each URL.
        """
        start = time.perf_counter()
        tasks = [
            asyncio.create_task(self._infer_for_one_file(url, file_id))
            for file_id, url in enumerate(self.urls)
        ]
        duration = time.perf_counter() - start
        logger.info(
            f"Inferred schemas and batches for {len(self.urls)} " +
            f"files in {duration:.3f}s"
        )
        return await asyncio.gather(*tasks)

    def find_null_only_columns(
        self, results: List[Tuple[int, str, pa.Schema, pa.RecordBatch]]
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

    def build_convert_options(
        self, unified: pa.Schema
    ) -> pa_csv.ConvertOptions:
        """
        Builds ConvertOptions to enforce the unified schema during CSV read.
        """
        return pa_csv.ConvertOptions(
            column_types={field.name: field.type for field in unified}
        )

    async def process(self) -> tuple[pa.Schema, pa_csv.ConvertOptions]:
        """
        Infers header-only schemas, unifies them, and returns
        the unified schema along with ConvertOptions.

        Returns:
            unified_schema: pa.Schema
            convert_options: pa_csv.ConvertOptions
        """
        total_start = time.perf_counter()
        logger.info("Starting schema inference and reader setup...")
        results = await self.infer_schemas_and_batches()
        schemas = [schema for (_id, _url, schema, _batch) in results]

        # unifying schemas
        unified_schema = pa.unify_schemas(schemas)
        # # drops null columns
        # to_drop = self.find_null_only_columns(results)
        # logger.info(f"Dropping null-only columns: {to_drop}")
        # keep_fields = [
        #     unified.field(name)
        #     for name in unified.names
        #     if name not in to_drop
        # ]
        # unified = pa.schema(keep_fields)

        logger.info(
            f"Unified schema from {len(schemas)}" +
            f" input schemas: \n{unified_schema}"
        )

        # ConvertOptions to apply to all readers
        convert_opts = self.build_convert_options(unified_schema)

        total_duration = time.perf_counter() - total_start
        logger.info(
            "Completed full schema inference and " +
            f"reader setup in {total_duration:.3f}s"
        )
        return unified_schema, convert_opts
