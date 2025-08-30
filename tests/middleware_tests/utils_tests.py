import pytest
import pyarrow as pa
import os
import sys
import numpy as np
import io

import pyarrow.ipc as ipc

root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(root, "src"))

from progressive_middleware.core.utils import (
    select_schema_sample,
    extract_file_id,
    align_types_for_schema,
    find_and_drop_null_only_columns,
    shuffle_arrow_rows,
    serialize_table,
    serialize_batch
)

class TestSelectSchemaSample:
    """Test class for select_schema_sample function."""
    
    def test_select_schema_sample_basic(self):
        """Test basic functionality with a typical list of URLs."""
        urls = [
            "https://example.com/file1.csv",
            "https://example.com/file2.csv",
            "https://example.com/file3.csv",
            "https://example.com/file4.csv",
            "https://example.com/file5.csv",
            "https://example.com/file6.csv",
            "https://example.com/file7.csv",
            "https://example.com/file8.csv",
            "https://example.com/file9.csv",
            "https://example.com/file10.csv",
        ]
        
        result = select_schema_sample(urls)
        
        # should return first 5 URLs (max of 30% of 10 = 3, and minimum 5)
        assert len(result) == 5
        assert result == urls[:5]

    def test_select_schema_sample_small_list(self):
        """Test with a small list where total files < 5."""
        urls = [
            "https://example.com/file1.csv",
            "https://example.com/file2.csv",
            "https://example.com/file3.csv",
        ]
        
        result = select_schema_sample(urls)
        
        # should return all 3 URLs since total < 5
        assert len(result) == 3
        assert result == urls

    def test_select_schema_sample_large_list(self):
        """Test with a large list where 30% is greater than minimum 5."""
        # 20 URLs
        urls = [f"https://example.com/file{i}.csv" for i in range(1, 21)]  

        result = select_schema_sample(urls)
        
        # should return first 6 URLs (30% of 20 = 6, which is > minimum 5)
        assert len(result) == 6
        assert result == urls[:6]


class TestExtractFileId:
    def test_extract_file_id_with_date_pattern(self):
        """Test extracting file ID when URL contains date pattern YYYY-MM."""
        url = "https://www.aviz.fr/nyc-taxi/green_tripdata_2016-06.parquet"
        result = extract_file_id(url)
        assert result == "2016-06"

    def test_extract_file_id_without_date_pattern(self):
        """Test extracting file ID when URL doesn't contain date pattern."""
        url = "https://example.com/data/sample_file.csv.bz2"
        result = extract_file_id(url)
        assert result == "sample_file"


class TestAlignTypesForSchema:
    """Test cases for align_types_for_schema function."""

    def test_align_types_for_schema_string_priority(self):
        """Test that string type has highest priority."""
        schema1 = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.float64())
        ])
        schema2 = pa.schema([
            pa.field("col1", pa.string()),
            pa.field("col2", pa.int64())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.string()
        assert result.field("col2").type == pa.float64()


    def test_align_types_for_schema_timestamp_priority(self):
        """Test that timestamp type has priority over float and int."""
        schema1 = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.float64())
        ])
        schema2 = pa.schema([
            pa.field("col1", pa.timestamp("ms")),
            pa.field("col2", pa.timestamp("s"))
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.timestamp("ms")
        assert result.field("col2").type == pa.timestamp("ms")


    def test_align_types_for_schema_float_priority(self):
        """Test that float type has priority over int."""
        schema1 = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.int32())
        ])
        schema2 = pa.schema([
            pa.field("col1", pa.float64()),
            pa.field("col2", pa.int64())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.float64()
        assert result.field("col2").type == pa.int64()


    def test_align_types_for_schema_int_only(self):
        """Test when all schemas have int types."""
        schema1 = pa.schema([
            pa.field("col1", pa.int32()),
            pa.field("col2", pa.int64())
        ])
        schema2 = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.int32())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.int64()
        assert result.field("col2").type == pa.int64()


    def test_align_types_for_schema_missing_field(self):
        """Test handling of fields missing in some schemas."""
        schema1 = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.string())
        ])
        schema2 = pa.schema([
            pa.field("col1", pa.float64())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.float64()
        assert result.field("col2").type == pa.string()


    def test_align_types_for_schema_hierarchy_complete(self):
        """Test complete type hierarchy: string > timestamp > float > int."""
        schema1 = pa.schema([
            pa.field("str_col", pa.string()),
            pa.field("ts_col", pa.timestamp("ms")),
            pa.field("float_col", pa.float64()),
            pa.field("int_col", pa.int64())
        ])
        schema2 = pa.schema([
            pa.field("str_col", pa.int64()),
            pa.field("ts_col", pa.float64()),
            pa.field("float_col", pa.int32()),
            pa.field("int_col", pa.int32())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("str_col").type == pa.string()
        assert result.field("ts_col").type == pa.timestamp("ms")
        assert result.field("float_col").type == pa.float64()
        assert result.field("int_col").type == pa.int64()


    def test_align_types_for_schema_single_schema(self):
        """Test with single schema."""
        schema = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.string())
        ])
        
        schemas = [schema]
        result = align_types_for_schema(schemas)
        
        assert result.field("col1").type == pa.int64()
        assert result.field("col2").type == pa.string()


    def test_align_types_for_schema_timestamp_variations(self):
        """Test different timestamp units are aligned to milliseconds."""
        schema1 = pa.schema([
            pa.field("ts1", pa.timestamp("s")),
            pa.field("ts2", pa.timestamp("us"))
        ])
        schema2 = pa.schema([
            pa.field("ts1", pa.timestamp("ns")),
            pa.field("ts2", pa.int64())
        ])
        
        schemas = [schema1, schema2]
        result = align_types_for_schema(schemas)
        
        assert result.field("ts1").type == pa.timestamp("ms")
        assert result.field("ts2").type == pa.timestamp("ms")


class TestFindAndDropNullOnlyColumns:
    def test_no_null_columns(self):
        """Test when no columns are entirely null."""
        # creates test data with no null-only columns
        schema = pa.schema([
            pa.field('col1', pa.int64()),
            pa.field('col2', pa.string()),
            pa.field('col3', pa.float64())
        ])
        
        batch1 = pa.record_batch([
            pa.array([1, 2, 3]),
            pa.array(['a', 'b', 'c']),
            pa.array([1.1, 2.2, 3.3])
        ], schema=schema)
        
        batch2 = pa.record_batch([
            pa.array([4, 5, 6]),
            pa.array(['d', 'e', 'f']),
            pa.array([4.4, 5.5, 6.6])
        ], schema=schema)
        
        results = [
            (1, 'file1.csv', schema, batch1),
            (2, 'file2.csv', schema, batch2)
        ]
        
        # mocks common_schema as global variable
        global common_schema
        common_schema = schema
        
        result_schema = find_and_drop_null_only_columns(
            results,
            common_schema
        )

        # all columns should be kept
        assert len(result_schema) == 3
        assert set(result_schema.names) == {'col1', 'col2', 'col3'}

    def test_all_null_columns(self):
        """Test when some columns are entirely null across all files."""
        schema = pa.schema([
            pa.field('col1', pa.int64()),
            pa.field('col2', pa.string()),
            pa.field('col3', pa.float64())
        ])
        
        # both batches have col2 and col3 as entirely null
        batch1 = pa.record_batch([
            pa.array([1, 2, 3]),
            pa.array([None, None, None], type=pa.string()),
            pa.array([None, None, None], type=pa.float64())
        ], schema=schema)
        
        batch2 = pa.record_batch([
            pa.array([4, 5, 6]),
            pa.array([None, None, None], type=pa.string()),
            pa.array([None, None, None], type=pa.float64())
        ], schema=schema)
        
        results = [
            (1, 'file1.csv', schema, batch1),
            (2, 'file2.csv', schema, batch2)
        ]
        
        global common_schema
        common_schema = schema
        
        result_schema = find_and_drop_null_only_columns(
            results,
            common_schema
        )
        
        # only col1 should be kept
        assert len(result_schema) == 1
        assert result_schema.names == ['col1']

    def test_partial_null_columns(self):
        """Test when columns are null in some files but not all."""
        schema = pa.schema([
            pa.field('col1', pa.int64()),
            pa.field('col2', pa.string()),
            pa.field('col3', pa.float64())
        ])
        
        # col2 is null in first batch but not second
        batch1 = pa.record_batch([
            pa.array([1, 2, 3]),
            pa.array([None, None, None], type=pa.string()),
            pa.array([1.1, 2.2, 3.3])
        ], schema=schema)
        
        batch2 = pa.record_batch([
            pa.array([4, 5, 6]),
            pa.array(['d', 'e', 'f']),
            pa.array([4.4, 5.5, 6.6])
        ], schema=schema)
        
        results = [
            (1, 'file1.csv', schema, batch1),
            (2, 'file2.csv', schema, batch2)
        ]
        
        global common_schema
        common_schema = schema
        
        result_schema = find_and_drop_null_only_columns(
            results,
            common_schema
        )
        
        # all columns should be kept since col2 has data in second file
        assert len(result_schema) == 3
        assert set(result_schema.names) == {'col1', 'col2', 'col3'}

    def test_mixed_data_types_with_nulls(self):
        """Test with various data types and null patterns."""
        schema = pa.schema([
            pa.field('int_col', pa.int64()),
            pa.field('str_col', pa.string()),
            pa.field('float_col', pa.float64()),
            pa.field('bool_col', pa.bool_())
        ])
        
        # str_col and bool_col are null in all batches
        batch1 = pa.record_batch([
            pa.array([1, 2]),
            pa.array([None, None], type=pa.string()),
            pa.array([1.1, 2.2]),
            pa.array([None, None], type=pa.bool_())
        ], schema=schema)
        
        batch2 = pa.record_batch([
            pa.array([3, 4]),
            pa.array([None, None], type=pa.string()),
            pa.array([3.3, 4.4]),
            pa.array([None, None], type=pa.bool_())
        ], schema=schema)
        
        results = [
            (1, 'file1.csv', schema, batch1),
            (2, 'file2.csv', schema, batch2)
        ]
        
        global common_schema
        common_schema = schema

        result_schema = find_and_drop_null_only_columns(
            results,
            common_schema
        )

        # only int_col and float_col should be kept
        assert len(result_schema) == 2
        assert set(result_schema.names) == {'int_col', 'float_col'}


class TestShuffleArrowRows:
    def test_shuffle_produces_different_order(self):
        """Test that shuffling actually changes the order (probabilistic test)."""
        # creates a larger dataset to make it very unlikely
        # that shuffle preserves order
        np.random.seed(42)  # sets seed for reproducibility
        data = {'col1': list(range(100))}
        batch = pa.record_batch(data)
        shuffled = shuffle_arrow_rows(batch)
        
        original_order = batch['col1'].to_pylist()
        shuffled_order = shuffled['col1'].to_pylist()
        assert original_order != shuffled_order

    def test_shuffle_record_batch_preserves_data(self):
        """Test that shuffling a RecordBatch preserves all data."""
        data = {
            'col1': [1, 2, 3, 4, 5],
            'col2': ['a', 'b', 'c', 'd', 'e'],
            'col3': [1.1, 2.2, 3.3, 4.4, 5.5]
        }
        batch = pa.record_batch(data)
        shuffled = shuffle_arrow_rows(batch)
        
        # checks that it's still a RecordBatch
        assert isinstance(shuffled, pa.RecordBatch)
        
        # checks that schema is preserved
        assert shuffled.schema == batch.schema
        
        # checks that all data is preserved (sorted arrays should be equal)
        for col_name in data.keys():
            original_sorted = sorted(batch[col_name].to_pylist())
            shuffled_sorted = sorted(shuffled[col_name].to_pylist())
            assert original_sorted == shuffled_sorted
    
    def test_shuffle_table_preserves_data(self):
        """Test that shuffling a Table preserves all data."""
        data = {
            'col1': [1, 2, 3, 4, 5],
            'col2': ['a', 'b', 'c', 'd', 'e'],
            'col3': [1.1, 2.2, 3.3, 4.4, 5.5]
        }
        table = pa.table(data)
        shuffled = shuffle_arrow_rows(table)
        
        # checks that it's still a Table
        assert isinstance(shuffled, pa.Table)
        
        # checks that schema is preserved
        assert shuffled.schema == table.schema
        
        # checks that all data is preserved (sorted arrays should be equal)
        for col_name in data.keys():
            original_sorted = sorted(table[col_name].to_pylist())
            shuffled_sorted = sorted(shuffled[col_name].to_pylist())
            assert original_sorted == shuffled_sorted


class TestSerializeTable:
    def test_serialize_empty_table(self):
        """Test serializing an empty table."""
        schema = pa.schema([
            pa.field("col1", pa.int64()),
            pa.field("col2", pa.string())
        ])
        empty_table = pa.table({"col1": [], "col2": []}, schema=schema)
        
        serialized = serialize_table(empty_table)
        
        sink = io.BytesIO(serialized)
        with ipc.open_stream(sink) as reader:
            deserialized_table = reader.read_all()
        
        assert deserialized_table.schema == empty_table.schema
        assert deserialized_table.num_rows == 0

    def test_serialize_table_with_data(self):
        """Test serializing a table with actual data."""
        table = pa.table({
            "int_col": [1, 2, 3, 4, 5],
            "string_col": ["a", "b", "c", "d", "e"],
            "float_col": [1.1, 2.2, 3.3, 4.4, 5.5]
        })
        
        serialized = serialize_table(table)
        
        sink = io.BytesIO(serialized)
        with ipc.open_stream(sink) as reader:
            deserialized_table = reader.read_all()
        
        assert deserialized_table.schema == table.schema
        assert deserialized_table.num_rows == table.num_rows
        assert deserialized_table.equals(table)

    def test_serialize_table_with_null_values(self):
        """Test serializing a table containing null values."""
        table = pa.table({
            "nullable_int": [1, None, 3, None, 5],
            "nullable_string": ["hello", None, "mec", "", None]
        })
        
        serialized = serialize_table(table)
        
        sink = io.BytesIO(serialized)
        with ipc.open_stream(sink) as reader:
            deserialized_table = reader.read_all()
        
        assert deserialized_table.equals(table)
        assert deserialized_table.column("nullable_int").null_count == 2
        assert deserialized_table.column("nullable_string").null_count == 2


class TestSerializeBatch:
    def test_serialize_batch_basic(self):
        """Test basic serialization of a RecordBatch."""
        schema = pa.schema([
            pa.field('id', pa.int64()),
            pa.field('name', pa.string())
        ])
        data = [
            pa.array([1, 2, 3], type=pa.int64()),
            pa.array(['Jobe', 'Senior', 'Pomidor'], type=pa.string())
        ]
        batch = pa.RecordBatch.from_arrays(data, schema=schema)
        
        serialized = serialize_batch(batch)
        
        assert isinstance(serialized, bytes)
        assert len(serialized) > 0
        
        buffer = io.BytesIO(serialized)
        with ipc.RecordBatchStreamReader(buffer) as reader:
            deserialized_batch = reader.read_next_batch()
            
        assert deserialized_batch.schema.equals(batch.schema)
        assert deserialized_batch.num_rows == batch.num_rows
        assert deserialized_batch.equals(batch)

    def test_serialize_batch_empty(self):
        """Test serialization of an empty RecordBatch."""
        schema = pa.schema([
            pa.field('value', pa.float64()),
            pa.field('category', pa.string())
        ])
        data = [
            pa.array([], type=pa.float64()),
            pa.array([], type=pa.string())
        ]
        empty_batch = pa.RecordBatch.from_arrays(data, schema=schema)
        
        serialized = serialize_batch(empty_batch)
        
        assert isinstance(serialized, bytes)
        assert len(serialized) > 0
        
        buffer = io.BytesIO(serialized)
        with ipc.RecordBatchStreamReader(buffer) as reader:
            deserialized_batch = reader.read_next_batch()
            
        assert deserialized_batch.schema.equals(empty_batch.schema)
        assert deserialized_batch.num_rows == 0
        assert deserialized_batch.equals(empty_batch)