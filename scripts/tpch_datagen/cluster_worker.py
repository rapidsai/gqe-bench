#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Internal clustering worker and shared clustering command options."""

import argparse
import logging
from pathlib import Path

import duckdb

from . import by_date, by_month
from .cleanup import BackgroundCleanup
from .clustering import process_table
from .cpu_resources import available_cpus, physical_core_count

METHODS = {"by-month": by_month, "by-date": by_date}

# Each concurrent export has its own sort state. Lower this cap on low-memory
# nodes to reduce peak process memory; DuckDB's shared memory_limit is separate.
MAX_EXPORT_WORKERS = 4


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def add_arguments(parser: argparse.ArgumentParser, *, generation: bool = False) -> None:
    """Register clustering choices and options for either calling context."""
    prefix = "cluster-" if generation else ""
    parser.add_argument(
        "--cluster",
        choices=("none", *METHODS) if generation else METHODS,
        default="none" if generation else "by-month",
    )
    parser.add_argument(
        f"--{prefix}memory-limit", help="Global DuckDB managed-memory budget, shared by jobs"
    )
    parser.add_argument(
        "-c",
        "--chunk-size",
        type=positive_int,
        default=16_000_000,
        help="Rows per base or by-date file (default: 16000000); monthly files follow months",
    )
    parser.add_argument(
        "--rows-per-row-group",
        type=positive_int,
        help="Override Parquet row-group rows in formatting and clustering",
    )


def validate_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, generation: bool = False
) -> None:
    """Validate row sizing; the worker applies method defaults."""
    rows = args.rows_per_row_group
    if rows is not None and rows > 64 * 1024 * 1024:
        parser.error("--rows-per-row-group cannot exceed 67108864")
    if not generation and args.cluster == "by-date":
        if rows is None:
            args.rows_per_row_group = by_date.DEFAULT_ROWS_PER_ROW_GROUP


def command_arguments(args: argparse.Namespace) -> list[str]:
    """Forward shared row sizing and translate prefixed clustering options."""
    result = ["--cluster", args.cluster, "--chunk-size", str(args.chunk_size)]
    if args.rows_per_row_group is not None:
        result += ["--rows-per-row-group", str(args.rows_per_row_group)]
    if args.cluster_memory_limit is not None:
        result += ["--memory-limit", str(args.cluster_memory_limit)]
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lineitem_parquet_file_pattern", help="Quoted lineitem Parquet glob")
    parser.add_argument("orders_parquet_file_pattern", help="Quoted orders Parquet glob")
    parser.add_argument("output_path", type=Path)
    add_arguments(parser)
    parser.add_argument("-t", "--temporary-directory", help="Parent for staging and DuckDB spill")
    parser.add_argument(
        "--delete-input",
        action="store_true",
        help="Delete supplied inputs after successful partitioning",
    )
    args = parser.parse_args()
    validate_arguments(parser, args)
    return args


def main(args: argparse.Namespace) -> None:
    cpus = available_cpus()
    # Size async I/O by physical cores so SMT width does not enlarge this pool.
    # Query execution still uses the full available logical-CPU budget.
    async_threads = physical_core_count(cpus)
    threads = len(cpus)
    # Export queries share the DuckDB scheduler and memory budget; each query
    # can use the entire thread pool. A one-CPU allocation stays sequential.
    workers = min(MAX_EXPORT_WORKERS, threads)
    logging.info("Selected clustering CPUs: %s; %d execution threads", cpus, threads)
    logging.info("Clustering method: %s; concurrent output-file jobs: %d", args.cluster, workers)
    with BackgroundCleanup(cpus) as cleanup:
        db = duckdb.connect(
            config={
                "threads": threads,
                "async_threads": async_threads,
                "external_threads": 1,
                "pin_threads": "on",
                # Preserve nullable Parquet fields even when input statistics
                # show that the generated data contains no nulls.
                "disabled_optimizers": "statistics_propagation",
            },
        )
        try:
            if args.temporary_directory:
                Path(args.temporary_directory).mkdir(parents=True, exist_ok=True)
                db.execute("SET temp_directory = ?", [args.temporary_directory])
            db.execute("SET partitioned_write_flush_threshold = 131072")
            db.execute("SET allocator_background_threads = true")
            if args.memory_limit is not None:
                db.execute("SET memory_limit = ?", [args.memory_limit])
            logging.info(
                "DuckDB settings: %s",
                db.execute(
                    "SELECT name, value FROM duckdb_settings() "
                    "WHERE name IN ('threads', 'external_threads', 'async_threads', "
                    "'pin_threads', 'memory_limit', 'disabled_optimizers', "
                    "'partitioned_write_flush_threshold', 'allocator_background_threads')"
                ).fetchall(),
            )
            for table, date_column, key_column, pattern in (
                ("lineitem", "l_shipdate", "l_orderkey", args.lineitem_parquet_file_pattern),
                ("orders", "o_orderdate", "o_orderkey", args.orders_parquet_file_pattern),
            ):
                process_table(
                    db,
                    METHODS[args.cluster],
                    table,
                    date_column,
                    key_column,
                    pattern,
                    args.output_path,
                    args.temporary_directory,
                    workers,
                    args.delete_input,
                    args,
                    cleanup,
                    cpus,
                )
        finally:
            db.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(parse_args())
