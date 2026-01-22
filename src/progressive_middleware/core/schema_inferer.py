import asyncio
import hashlib
import logging
import os
import pickle
from typing import List, Optional, Tuple

import fsspec
import pyarrow as pa
import pyarrow.csv as pa_csv

from .utils import (
    sniff_csv_compression,
    align_types_for_schema,
    build_convert_options,
    build_parse_options,
    build_read_options,
    find_and_drop_null_only_columns,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, force=True)


class SchemaInferer:
    """
    Infers (or loads from cache) a unified schema across multiple CSV files,
    and prepares readers + first chunks cast to that schema.
    """
    CACHE_DIR = ".schema_cache"

    def __init__(self, urls: str, chunk_size: int = 1_000_000):
        """
        Initializes the SchemaInferer with the URL and block size.
        """
        self.urls = urls
        self.chunk_size = chunk_size

    def _cache_path(self) -> str:
        """
        Computes the cache file path based on the URLs.
        """
        h = hashlib.md5("||".join(self.urls).encode()).hexdigest()
        return os.path.join(self.CACHE_DIR, f"{h}.bin")

    def _load_cached_schema(self) -> Optional[pa.Schema]:
        """
        Loads a previously cached schema from disk, if available.

        Returns:
            pa.Schema or None: The cached schema, or None if not found.
        """
        cache_file = self._cache_path()
        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                schema = pickle.load(f)
            # logger.info(
            #     f"\n[SchemaInferer] Loaded schema from cache: {cache_file}"
            # )
            return schema
        return None

    def _save_schema_cache(self, schema: pa.Schema) -> None:
        """
        Serializes and saves the unified schema to disk for future runs.

        Args:
            schema (pa.Schema): The schema to cache.
        """
        cache_file = self._cache_path()
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(schema, f)
        # logger.info(
        #     f"\n[SchemaInferer] Saved schema to cache: {cache_file}"
        # )

    async def _infer_schema_for_one_file(
        self, url: str, file_id: int
    ) -> Tuple[int, str, pa.Schema, pa.RecordBatch]:
        """
        Infers schema and reads the first chunk from a single file.
        """
        comp = sniff_csv_compression(url)
        wrapper = fsspec.open(url, mode="rb", compression=comp)
        file = await asyncio.to_thread(wrapper.open)

        # instantiating a reader and retrieving schema + first chunk
        try:
            reader = pa_csv.open_csv(
                file, build_read_options(self.chunk_size), build_parse_options()
            )
            chunk = await asyncio.to_thread(reader.read_next_batch)
        except Exception as e:
            logger.error(
                f"\n[Infer][Error] file_id={file_id}, url={url}: {e!r}"
            )
            raise RuntimeError(
                f"\nFailed to parse {url!r} (file_id={file_id})"
            ) from e
        return file_id, url, reader.schema, chunk

    async def _unify_schema(self) -> pa.Schema:
        """
        Performs schema unification across a sample of the CSV files,
        drops universally null columns, and returns the unified schema.

        Returns:
            pa.Schema: The unified schema.
        """
        # infers schema for each of sample files
        all_files_schemas = await self.infer_schemas_and_batches()
        schemas = [
            schema for (_id, _url, schema, _batch) in all_files_schemas
        ]

        # aligns types across all schemas
        # by following a type hierarchy (string > timestamp > float > int)
        common_schema = align_types_for_schema(schemas)

        # drops null columns in a common schema
        kept_columns = find_and_drop_null_only_columns(
            all_files_schemas,
            common_schema
        )
        return kept_columns

    async def infer_schemas_and_batches(
        self,
    ) -> List[Tuple[int, str, pa.Schema, pa.RecordBatch]]:
        """
        Launches concurrent inference for each URL.
        """
        tasks = [
            asyncio.create_task(self._infer_schema_for_one_file(url, file_id))
            for file_id, url in enumerate(self.urls)
        ]
        return await asyncio.gather(*tasks)

    async def get_unified_schema(self) -> tuple[pa.Schema, pa_csv.ConvertOptions]:
        """
        Loads or infers a unified schema for the given CSV URLs, cache it,
        and build corresponding ConvertOptions.

        Returns:
            unified_schema: pa.Schema
            convert_options: pa_csv.ConvertOptions
        """
        # logger.info(
        #     "\n[SchemaInferer] Starting schema inference and reader setup..."
        # )
        # logger.info(
        #     "\n[SchemaInferer] Loading or inferring schemas from cache..."
        # )
        cached = self._load_cached_schema()
        if cached is not None:
            return cached, build_convert_options(cached)

        # logger.info("\n[SchemaInferer] No cache found, running inference...")
        unified_schema = await self._unify_schema()

        # saving the unified schema to cache for future runs
        self._save_schema_cache(unified_schema)

        # ConvertOptions to apply to all readers
        convert_opts = build_convert_options(unified_schema)
        return unified_schema, convert_opts
