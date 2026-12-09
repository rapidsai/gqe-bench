# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Shared partition writer, sorted exporter and scheduling for clustering methods."""

from __future__ import annotations

import concurrent.futures
import glob
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .cleanup import BackgroundCleanup
from .clustering_layout import Layout, Partition

if TYPE_CHECKING:
    import duckdb


def partition_table(db, layout: Layout, inputs: list[str], staging: Path) -> None:
    """Assign membership and stage each output partition in a single COPY."""
    # membership_query must reference $source for the input file paths.
    db.execute(
        f"""COPY ({layout.membership_query}) TO $target
        (FORMAT PARQUET, COMPRESSION SNAPPY,
         PARTITION_BY ({', '.join(layout.partition_columns)}), WRITE_PARTITION_COLUMNS false)""",
        {"source": inputs, "target": str(staging), **layout.parameters},
    )


def write_parquet(db, query: str, parameters: dict, output: Path, options: str) -> None:
    """Publish a Parquet file only after its COPY succeeds."""
    partial = output.with_suffix(".parquet.partial")
    db.execute(f"COPY ({query}) TO $target ({options})", {**parameters, "target": str(partial)})
    partial.rename(output)


def store_partition(
    db: duckdb.DuckDBPyConnection,
    layout: Layout,
    partition: Partition,
    output: Path,
    cleanup: BackgroundCleanup,
) -> None:
    """Sort and export one file; retain its staging if any required write fails."""
    source = {"source": str(partition.path / "*.parquet")}
    query = f"""SELECT {layout.projection}
        FROM read_parquet($source, hive_partitioning=false)
        ORDER BY {layout.order_by}"""
    options = "FORMAT PARQUET, COMPRESSION SNAPPY"
    if layout.row_group_size is not None:
        options += f", ROW_GROUP_SIZE {layout.row_group_size}"
    cursor = db.cursor()
    try:
        write_parquet(cursor, query, source, output / partition.filename, options)
    finally:
        cursor.close()
    cleanup.submit(partition.path)
    logging.info("Wrote partition: %s", output / partition.filename)


def export_partitions(db, layout, partitions, output, workers, cleanup, cpus) -> None:
    partitions = sorted(
        partitions,
        key=lambda partition: sum(path.stat().st_size for path in partition.path.glob("*.parquet")),
        reverse=True,
    )
    if workers == 1:
        for partition in partitions:
            store_partition(db, layout, partition, output, cleanup)
        return
    caller_cpus = iter(cpus[-workers:])
    assignment_lock = threading.Lock()

    def bind_caller():
        with assignment_lock:
            cpu = next(caller_cpus)
        os.sched_setaffinity(0, {cpu})

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers, initializer=bind_caller
    ) as executor:
        futures = [
            executor.submit(store_partition, db, layout, partition, output, cleanup)
            for partition in partitions
        ]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def process_table(
    db,
    method,
    table: str,
    date_column: str,
    key_column: str,
    file_pattern: str,
    output_path: Path,
    temporary_directory: str | None,
    workers: int,
    delete_input: bool,
    method_options,
    cleanup: BackgroundCleanup,
    cpus: list[int],
) -> None:
    """Prepare once, export through one scheduler, then finalize and clean up."""
    started = time.monotonic()
    if workers <= 0:
        raise ValueError("workers must be positive")
    inputs = sorted(glob.glob(file_pattern, recursive=True))
    if not inputs:
        raise FileNotFoundError(f"No input Parquet files match {file_pattern!r}")
    layout = method.prepare_table(table, date_column, key_column, inputs, method_options)
    output = Path(output_path) / table
    output.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{table}-partitions-", dir=temporary_directory))
    logging.info("Processing %s; partition scratch: %s", table, staging)
    # DuckDB counts the calling threads as execution workers. Resize its native
    # pool with the full CPU mask, then reserve the last CPU for this caller.
    os.sched_setaffinity(0, cpus)
    db.execute("SET external_threads = 1")
    try:
        os.sched_setaffinity(0, {cpus[-1]})
        partition_table(db, layout, inputs, staging)
    finally:
        os.sched_setaffinity(0, cpus)
    partitions = method.get_partitions(staging, table, method_options)
    logging.info(
        "Partitioned %s into %d output files in %.2fs",
        table,
        len(partitions),
        time.monotonic() - started,
    )
    if delete_input:
        for path in inputs:
            cleanup.submit(Path(path))
    db.execute("SET external_threads = ?", [workers])
    export_partitions(db, layout, partitions, output, workers, cleanup, cpus)
    cleanup.submit(staging)
    logging.info("Completed %s clustering in %.2fs", table, time.monotonic() - started)
