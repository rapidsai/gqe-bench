#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Format a TPC-H Parquet file or partition directory into the GQE base layout."""

import argparse
import bisect
import logging
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import groupby, islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from gqe_bench import _gqe_tpch_parquet as parquet

from .cpu_resources import available_cpus, physical_core_count

# Match the existing dataset's four-digit filename padding.
MIN_FILENAME_DIGITS = 4


@dataclass(frozen=True)
class InputTable:
    schema: pa.Schema
    row_groups: list[tuple[Path, int]]
    row_offsets: list[int]
    byte_offsets: list[int]
    columns: list[int]


@dataclass(frozen=True)
class FileJob:
    path: Path
    first_row: int
    rows: int
    first_group: int
    stop_group: int
    input_bytes: int


def inspect_inputs(input_path: Path, table: str) -> InputTable:
    """Index input row groups without loading table data."""
    paths = (
        sorted(
            input_path.glob(f"{table}.*.parquet"),
            key=lambda path: int(path.stem.rsplit(".", 1)[1]),
        )
        if input_path.is_dir()
        else [input_path]
    )
    if not paths:
        raise ValueError(f"No {table} partitions found in {input_path}")
    row_groups = []
    row_offsets = [0]
    byte_offsets = [0]
    schema = None
    columns = []
    for path in paths:
        with pq.ParquetFile(path) as source:
            if schema is None:
                schema = source.schema_arrow
                columns = list(range(source.metadata.num_columns))
            elif not source.schema_arrow.equals(schema):
                raise ValueError(f"Incompatible input schema in {path}")
            for index in range(source.metadata.num_row_groups):
                row_groups.append((path, index))
                group = source.metadata.row_group(index)
                row_offsets.append(row_offsets[-1] + group.num_rows)
                byte_offsets.append(byte_offsets[-1] + group.total_byte_size)
    return InputTable(schema, row_groups, row_offsets, byte_offsets, columns)


def output_schema(source: pa.Schema, key_width: int) -> pa.Schema:
    """Build the GQE output schema with the requested key width."""
    fields = []
    for field in source:
        dtype = field.type
        if field.name.endswith("key"):
            dtype = pa.int32() if key_width == 32 else pa.int64()
        elif pa.types.is_decimal(dtype):
            dtype = pa.decimal128(12, 2)
        elif pa.types.is_string_view(dtype) or pa.types.is_large_string(dtype):
            dtype = pa.string()
        fields.append(pa.field(field.name, dtype, nullable=False))
    return pa.schema(fields)


def groups(
    batches: Iterator[pa.RecordBatch],
    group_rows: int,
) -> Iterator[pa.Table]:
    """Collect row groups from one output file's bounded batch stream."""
    pieces: list[pa.RecordBatch] = []
    collected = 0
    for batch in batches:
        offset = 0
        while offset < batch.num_rows:
            count = min(group_rows - collected, batch.num_rows - offset)
            pieces.append(batch.slice(offset, count))
            collected += count
            offset += count
            if collected == group_rows:
                yield pa.Table.from_batches(pieces)
                pieces = []
                collected = 0
    if pieces:
        yield pa.Table.from_batches(pieces)


def range_batches(
    batches: Iterator[pa.RecordBatch],
    skip: int,
    rows: int,
    schema: pa.Schema,
) -> Iterator[pa.RecordBatch]:
    """Stream a contiguous input range, trimming batches at its boundaries."""
    if rows == 0:
        return
    for batch in batches:
        if skip >= batch.num_rows:
            skip -= batch.num_rows
            continue
        count = min(rows, batch.num_rows - skip)
        yield batch.slice(skip, count).cast(schema, safe=True)
        rows -= count
        skip = 0
        if rows == 0:
            return
    raise ValueError("Input ended before the requested file range")


@contextmanager
def output_writer(path: Path, schema: pa.Schema, threads: int):
    """Own one output file's resources, closing the pool after its writer."""
    with ExitStack() as cleanup:
        pool = parquet.ThreadPool.make(threads)
        cleanup.callback(pool.shutdown, True)
        properties = (
            parquet.WriterPropertiesBuilder()
            .disable_dictionary()
            .compression(parquet.Compression.SNAPPY)
            .max_row_group_length(64 * 1024 * 1024)
            .build()
        )
        arrow_properties = (
            parquet.ArrowWriterPropertiesBuilder()
            .store_schema()
            .set_use_threads(True)
            .set_executor(pool)
            .build()
        )
        sink = parquet.FileOutputStream.open(os.fsencode(path))
        cleanup.callback(sink.close)
        writer = parquet.FileWriter.open(schema, sink, properties, arrow_properties)
        cleanup.callback(writer.close)
        yield writer, pool


def source_batches(
    pool: parquet.ThreadPool,
    inputs: InputTable,
    first_group: int,
    stop_group: int,
) -> Iterator[pa.RecordBatch]:
    """Read selected global groups in order, opening one source file at a time."""
    for path, entries in groupby(
        islice(inputs.row_groups, first_group, stop_group), key=lambda item: item[0]
    ):
        properties = parquet.ArrowReaderProperties()
        properties.set_use_threads(True)
        properties.set_pre_buffer(False)
        builder = parquet.FileReaderBuilder()
        builder.open_file(os.fsencode(path))
        builder.properties(properties)
        reader = builder.build()
        source = reader.parquet_reader()
        generator = None
        try:
            generator = reader.get_record_batch_generator(
                [index for _, index in entries],
                inputs.columns,
                pool,
                0,
            )
            while (batch := generator().result()) is not None:
                yield batch
        finally:
            # No outstanding future: each result is awaited before yielding.
            generator = None
            source.close()


def format_file(
    inputs: InputTable,
    job: FileJob,
    schema: pa.Schema,
    row_group_rows: int,
    threads_per_file: int,
) -> None:
    """Write one file with a private reader and writer, buffering one group."""
    partial = job.path.with_suffix(".parquet.partial")
    with output_writer(partial, schema, threads_per_file) as (writer, pool):
        with closing(source_batches(pool, inputs, job.first_group, job.stop_group)) as source:
            batches = range_batches(
                source, job.first_row - inputs.row_offsets[job.first_group], job.rows, schema
            )
            for group in groups(batches, row_group_rows):
                writer.new_buffered_row_group()
                for batch in group.to_batches():
                    writer.write_record_batch(batch)
                del batch, group
    partial.rename(job.path)


def format_table(
    input_path: Path,
    output: Path,
    table: str,
    chunk_rows: int,
    row_group_rows: int,
    key_width: int,
) -> None:
    if chunk_rows <= 0 or not 0 < row_group_rows <= 64 * 1024 * 1024:
        raise ValueError("File rows must be positive; row-group rows must be in 1..67108864")
    if key_width not in (32, 64):
        raise ValueError("Key width must be 32 or 64")
    inputs = inspect_inputs(input_path, table)
    schema = output_schema(inputs.schema, key_width)
    total_rows = inputs.row_offsets[-1]
    file_count = max(1, (total_rows + chunk_rows - 1) // chunk_rows)
    width = max(MIN_FILENAME_DIGITS, len(str(file_count - 1)))
    output.mkdir(parents=True, exist_ok=False)
    cpus = available_cpus()
    budget = len(cpus)
    workers = min(physical_core_count(cpus), file_count, budget)
    threads_per_file = max(1, budget // workers)
    logging.info(
        "Formatting %s: %d concurrent files, %d Arrow threads per file",
        table,
        workers,
        threads_per_file,
    )
    jobs = []
    for index in range(file_count):
        first_row = index * chunk_rows
        rows = min(chunk_rows, total_rows - first_row)
        first_group = bisect.bisect_right(inputs.row_offsets, first_row) - 1
        stop_group = bisect.bisect_left(inputs.row_offsets, first_row + rows)
        jobs.append(
            FileJob(
                path=output / f"{table}{index:0{width}}.snappy.parquet",
                first_row=first_row,
                rows=rows,
                first_group=first_group,
                stop_group=stop_group,
                input_bytes=inputs.byte_offsets[stop_group] - inputs.byte_offsets[first_group],
            )
        )
    jobs.sort(key=lambda job: job.input_bytes, reverse=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(format_file, inputs, job, schema, row_group_rows, threads_per_file)
            for job in jobs
        ]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    logging.info("Formatted %s: %d rows in %d files", table, total_rows, file_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_path", type=Path, help="Raw Parquet file or generator partition directory"
    )
    parser.add_argument("output_path", type=Path, help="New table directory")
    parser.add_argument("--table", required=True, help="Table name used in output filenames")
    parser.add_argument("--chunk-size", type=int, default=16_000_000)
    parser.add_argument("--rows-per-row-group", type=int, default=1_048_576)
    parser.add_argument("--key-width", type=int, choices=(32, 64), default=64)
    args = parser.parse_args()
    format_table(
        args.input_path,
        args.output_path,
        args.table,
        args.chunk_size,
        args.rows_per_row_group,
        args.key_width,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
