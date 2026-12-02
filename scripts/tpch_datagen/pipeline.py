#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Generate and format TPC-H, then optionally cluster by month or date."""

import argparse
import logging
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import cluster_worker
from .cleanup import BackgroundCleanup
from .cpu_resources import available_cpus, physical_core_count

TABLES = ("region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem")


def scale_factor(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return result


def run(command: list[str]) -> None:
    logging.info("%s", shlex.join(command))
    subprocess.run(command, check=True)


def run_parallel(commands: list[list[str]]) -> None:
    """Run commands concurrently, terminating and reaping children on failure."""
    processes = []
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        try:
            for command in commands:
                logging.info("%s", shlex.join(command))
                processes.append(subprocess.Popen(command))
            futures = {executor.submit(process.wait): process for process in processes}
            for future in as_completed(futures):
                returncode = future.result()
                if returncode:
                    raise subprocess.CalledProcessError(returncode, futures[future].args)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()


def generate_table(
    table: str,
    work: Path,
    generator_options: list[str],
) -> Path:
    raw = work / "raw"
    command = [*generator_options, "--tables", table, "--output-dir", str(raw)]
    cpus = available_cpus()
    budget = len(cpus)
    # Use the physical-core count for process count, sharing the logical-CPU
    # budget between internal thread pools. Individual processes are not pinned.
    parts = physical_core_count(cpus) if table not in ("region", "nation") else 1
    if parts == 1:
        command += ["--num-threads", str(budget)]
        run(command)
        source = raw / f"{table}.parquet"
    else:
        per_process = budget // parts
        logging.info(
            "Generating %s: %d parts, %d concurrent processes, %d threads per process",
            table,
            parts,
            parts,
            per_process,
        )
        command += ["--parts", str(parts), "--num-threads", str(per_process)]
        run_parallel([[*command, "--part", str(part)] for part in range(1, parts + 1)])
        source = raw / table
        for part in range(1, parts + 1):
            path = source / f"{table}.{part}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"Generator did not produce {path}")
    return source


def format_table(source: Path, output: Path, table: str, options: list[str]) -> None:
    run(
        [
            sys.executable,
            "-m",
            "tpch_datagen.format_tpch_table",
            str(source),
            str(output),
            "--table",
            table,
            *options,
        ]
    )


def cluster_tables(
    formatted: Path,
    output: Path,
    spill: Path,
    options: list[str],
) -> None:
    run(
        [
            sys.executable,
            "-m",
            "tpch_datagen.cluster_worker",
            str(formatted / "lineitem/*.parquet"),
            str(formatted / "orders/*.parquet"),
            str(output),
            "--temporary-directory",
            str(spill),
            *options,
        ]
    )


def main(args: argparse.Namespace) -> None:
    generator = [args.tpchgen, "parquet", "--scale-factor", str(args.scale_factor)]
    formatting = ["--key-width", str(args.key_width)]
    if args.chunk_size is not None:
        formatting += ["--chunk-size", str(args.chunk_size)]
    if args.rows_per_row_group is not None:
        formatting += ["--rows-per-row-group", str(args.rows_per_row_group)]
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = args.work_dir or args.output.parent
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=args.output.name + "-work-", dir=scratch))
    logging.info("Scratch: %s", work)
    tables = list(dict.fromkeys(args.tables))
    clustered = args.cluster != "none"
    formatted = work / "formatted"
    try:
        with BackgroundCleanup() as cleanup:
            for table in tables:
                destination = (
                    formatted / table
                    if clustered and table in ("orders", "lineitem")
                    else args.output / table
                )
                source = generate_table(table, work, generator)
                format_table(source, destination, table, formatting)
                cleanup.submit(source)
            if clustered:
                clustering = ["--delete-input", *cluster_worker.command_arguments(args)]
                cluster_tables(formatted, args.output, work / "spill", clustering)
    except BaseException:
        logging.error("Run failed; incomplete output: %s; retained scratch: %s", args.output, work)
        raise
    shutil.rmtree(work)
    logging.info("Completed dataset: %s", args.output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-s", "--scale-factor", type=scale_factor, default=1.0)
    parser.add_argument("-T", "--tables", nargs="+", choices=TABLES, default=TABLES)
    parser.add_argument("--tpchgen", default="tpchgen-cli", help="tpchgen-cli executable")
    parser.add_argument("--key-width", type=int, choices=(32, 64), default=64)
    cluster_worker.add_arguments(parser, generation=True)
    parser.add_argument("--work-dir", type=Path, help="Parent directory for run-owned scratch")
    args = parser.parse_args()
    if args.cluster != "none" and not {"orders", "lineitem"}.issubset(args.tables):
        parser.error("Clustering requires both orders and lineitem")
    cluster_worker.validate_arguments(parser, args, generation=True)
    return args
