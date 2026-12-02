# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Prepare workloads, run CLI/server throughput measurements, and build reports."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any

from gqe_bench.decompression.extract import read_manifest
from gqe_bench.logger import add_log_level_argument, configure_logging

logger = logging.getLogger(__name__)

SUITE_NAME = "decompression"
POOL_FRACTION = 0.90
# NVSHMEM needs a little headroom above the pool for its own bookkeeping.
SYMMETRIC_HEADROOM = 1.01
FORMATS = (
    "ans",
    "lz4",
    "snappy",
    "gdeflate",
    "deflate",
    "cascaded",
    "bitpacking",
    "zstd",
    "gzip",
    "bitcomp",
)
BACKENDS = ("auto", "de", "sm")
VALID_BACKENDS = {
    "lz4": BACKENDS,
    "snappy": BACKENDS,
    "bitpacking": ("sm",),
    "ans": ("auto",),
    "gdeflate": ("auto",),
    "deflate": ("auto",),
    "cascaded": ("auto",),
    "zstd": ("auto",),
    "gzip": ("auto",),
    "bitcomp": ("auto",),
}


def prepare_workload(
    manifest: Path, workload_dir: Path, query_filter: list[str] | None = None
) -> tuple[Path, Path, list[str], dict[str, str]]:
    """Generate one DDL table and one COUNT query per extracted column."""
    rows = read_manifest(manifest)
    if query_filter:
        by_name = {row["table_name"]: row for row in rows}
        unknown = set(query_filter) - set(by_name)
        if unknown:
            raise ValueError(f"unknown generated query name(s): {sorted(unknown)}")
        rows = [by_name[name] for name in query_filter]

    query_dir = workload_dir / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)

    ddl: list[str] = []
    names: list[str] = []
    # A DECIMAL column is extracted once per storage representation and each dataset only means
    # anything when the engine is told to use that representation, so queries are grouped by the
    # decimal_type the manifest asked for and each group runs as its own sweep.
    decimal_types: dict[str, str] = {}
    for row in rows:
        name = row["table_name"]
        decimal_types[name] = row.get("decimal_type") or "double"
        sql_type = row["sql_type"].strip()
        if not sql_type or ";" in sql_type:
            raise ValueError(f"unsafe SQL type for {name}: {sql_type!r}")
        ddl.append(f"CREATE TABLE {name} (col {sql_type});")
        (query_dir / f"{name}.sql").write_text(
            f"SELECT COUNT(col) AS value FROM {name};\n", encoding="utf-8"
        )
        names.append(name)

    schema = workload_dir / "schema.sql"
    schema.write_text("\n".join(ddl) + "\n", encoding="utf-8")
    return schema, query_dir, names, decimal_types


# CUdevice_attribute value of CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK, the attribute GQE
# itself reads to decide whether the hardware decompression engine (DE) exists.
CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK = 136


def device_has_decompression_engine() -> bool | None:
    """Whether GPU 0 has a hardware decompression engine, or None if the driver cannot answer.

    Asks the CUDA driver the same question GQE asks before it accepts ``decompression_backend=de``,
    so the sweep agrees with the engine. The driver library is loaded directly to avoid a Python
    CUDA dependency.
    """
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        device = ctypes.c_int()
        mask = ctypes.c_int()
        if libcuda.cuInit(0) != 0 or libcuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return None
        if (
            libcuda.cuDeviceGetAttribute(
                ctypes.byref(mask), CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK, device
            )
            != 0
        ):
            return None
        return mask.value != 0
    except (OSError, AttributeError):
        return None


def device_total_bytes() -> int | None:
    """Total memory of GPU 0 in bytes, or None if nvidia-smi cannot answer."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        return int(out.split()[0]) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def apply_runtime_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Set the environment a decode measurement needs, without overriding the caller.

    ``runner.py`` hands the server ``os.environ | sweep.env``, so anything set here reaches
    gqe_node_manager and the task managers it spawns. Every variable is filled in only when it is
    absent, so an explicit setting always wins.

    Two of these are correctness, not tuning:

    * ``NVSHMEM_DISABLE_CUDA_VMM`` -- left unset, NVSHMEM builds its symmetric heap through CUDA
      VMM and the engine's memory pool lands in VMM-mapped memory. The hardware decompression
      engine cannot write there and every DE decode fails with nvCOMP ``code=12``
      (``nvcompErrorCannotDecompress``), while the same buffers decode fine on the SM. Proven on
      GB200 by running one node, one venv, one dataset and one byte-identical compressed stream
      with the variable set and unset.
    * ``RLIMIT_MEMLOCK`` -- NVSHMEM pins host memory and the default 64 KiB ceiling is far too low.

    The pool size is pinned for reproducibility: the engine otherwise derives it from *free*
    device memory, which moves between runs and makes throughput results depend on what else
    touched the GPU first.
    """
    env = os.environ if env is None else env
    applied = {}

    def default(name: str, value: str) -> None:
        if name not in env:
            env[name] = value
            applied[name] = value

    default("NVSHMEM_DISABLE_CUDA_VMM", "true")

    total = device_total_bytes()
    if total is not None:
        pool = int(total * POOL_FRACTION) // 256 * 256
        default("GQE_INITIAL_QUERY_MEMORY", str(pool))
        default("GQE_MAX_QUERY_MEMORY", str(pool))

    # Size the symmetric heap from the pool that will actually be used, which is the caller's value
    # when it set one. Deriving it from the device default instead leaves the heap too small for a
    # larger inherited pool -- NVSHMEM then fails to allocate at startup -- and needlessly oversized
    # for a smaller one.
    configured_pool = env.get("GQE_MAX_QUERY_MEMORY")
    if configured_pool is not None:
        try:
            default("NVSHMEM_SYMMETRIC_SIZE", str(int(int(configured_pool) * SYMMETRIC_HEADROOM)))
        except ValueError:
            logger.warning(
                "GQE_MAX_QUERY_MEMORY=%r is not a byte count; leaving NVSHMEM_SYMMETRIC_SIZE unset",
                configured_pool,
            )

    # Raise the soft limit to the hard one. Setting both to unlimited needs CAP_SYS_RESOURCE, and
    # fails on a node whose hard limit is finite, which would leave the 64 KiB default in place.
    try:
        _, hard_memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard_memlock, hard_memlock))
    except (ValueError, OSError) as error:
        logger.warning("could not raise RLIMIT_MEMLOCK (%s); NVSHMEM may fail to pin memory", error)

    for name, value in applied.items():
        logger.info("runtime env: %s=%s", name, value)
    inherited = sorted(
        name
        for name in (
            "NVSHMEM_DISABLE_CUDA_VMM",
            "GQE_INITIAL_QUERY_MEMORY",
            "GQE_MAX_QUERY_MEMORY",
            "NVSHMEM_SYMMETRIC_SIZE",
        )
        if name in env and name not in applied
    )
    for name in inherited:
        logger.info("runtime env: %s=%s (inherited, not overridden)", name, env[name])
    return env


def selected_pairs(
    formats: list[str] | None = None,
    backends: list[str] | None = None,
    device_has_de: bool = True,
) -> list[tuple[str, str]]:
    """Return supported (format, backend) pairs in stable order.

    Without a decompression engine the ``de`` backend is left out of the default matrix, and
    asking for it explicitly is an error because the engine would reject every such run.
    """
    requested_formats = formats or list(FORMATS)
    requested_backends = set(backends or BACKENDS)
    if not device_has_de:
        if backends and "de" in backends:
            raise ValueError("--backends de was requested but this GPU has no decompression engine")
        requested_backends.discard("de")
    unknown_formats = set(requested_formats) - set(FORMATS)
    unknown_backends = requested_backends - set(BACKENDS)
    if unknown_formats:
        raise ValueError(f"unknown compression format(s): {sorted(unknown_formats)}")
    if unknown_backends:
        raise ValueError(f"unknown decompression backend(s): {sorted(unknown_backends)}")

    pairs = [
        (fmt, backend)
        for fmt in requested_formats
        for backend in VALID_BACKENDS[fmt]
        if backend in requested_backends
    ]
    if not pairs:
        raise ValueError("format/backend filters select no supported combinations")
    return pairs


def benchmark_config(
    *,
    data_dir: Path,
    schema: Path,
    query_dir: Path,
    query_names: list[str],
    output_db: Path,
    compression_format: str,
    decompression_backend: str,
    repeat: int,
    decimal_type: str,
    binaries: dict[str, Path | None],
    use_cpu_compression: bool = False,
    compression_level: int | None = None,
    zone_map_partition_size: int | None = None,
    shmem_policy: str | None = None,
) -> dict[str, Any]:
    """Build a one-format CLI/server sweep with no query overlap."""
    config: dict[str, Any] = {
        "dataset": str(data_dir),
        "schema": str(schema),
        "sql": str(query_dir),
        "queries": query_names,
        "output": str(output_db),
        "repeat": repeat,
        "suite_name": SUITE_NAME,
        "num_gpus": 1,
        "time_breakdown": True,
        "query_source": ["sql"],
        "load_all_data": False,
        "storage_device_kind": ["shared_segment_memory"],
        "decimal_type": [decimal_type],
        "num_row_groups": [1],
        "compression_format": [compression_format],
        "compression_ratio_threshold": [1.0],
        "secondary_compression_format": ["none"],
        "decompression_backend": [decompression_backend],
        "execution_backend": ["legacy_task_graph"],
        "num_workers": [1],
        "num_partitions": [1],
        "use_overlap_mtx": [False],
        "read_use_zero_copy": [False],
        "join_use_perfect_hash": [False],
        "join_use_hash_map_cache": [True],
        "aggregation_use_perfect_hash": [False],
    }
    if use_cpu_compression:
        config["use_cpu_compression"] = [True]
    if compression_level is not None:
        config["compression_level"] = [compression_level]
    if zone_map_partition_size is not None:
        config["zone_map_partition_size"] = [zone_map_partition_size]
    if shmem_policy is not None:
        config["shmem_policy"] = [shmem_policy]
    config.update({name: str(path) for name, path in binaries.items() if path is not None})
    return config


def _run(command: list[str]) -> None:
    logger.info("+ %s", " ".join(command))
    subprocess.run(command, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="single-column dataset directory containing dataset_manifest.csv",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--queries", nargs="+", help="generated table/query names to run")
    parser.add_argument("--formats", nargs="+", choices=FORMATS)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS)
    parser.add_argument(
        "--repeat", type=int, default=5, help="total repetitions: one warmup plus measured runs"
    )
    parser.add_argument(
        "--use-cpu-compression",
        action="store_true",
        help="compress on the CPU (LZ4 only; this is LZ4HC)",
    )
    parser.add_argument(
        "--compression-level",
        type=int,
        choices=range(1, 13),
        metavar="1-12",
        help="LZ4 CPU compression level; only takes effect with --use-cpu-compression",
    )
    parser.add_argument(
        "--zone-map-partition-size",
        type=int,
        help="rows per compressed slice (default: gqe-bench's 200000)",
    )
    parser.add_argument(
        "--shmem-policy",
        choices=("single_arena_unplaced", "per_node_arenas_bound_overflow"),
        help="layout of the shared memory segment: one unplaced arena (gqe-bench's default) or "
        "one arena per NUMA node",
    )
    parser.add_argument("--server-bin", type=Path)
    parser.add_argument("--task-manager-bin", type=Path)
    parser.add_argument("--cli-bin", type=Path)
    parser.add_argument("--force", action="store_true", help="replace existing run databases")
    return parser


def main() -> None:
    parser = build_parser()
    add_log_level_argument(parser)
    args = parser.parse_args()
    configure_logging(args)
    if args.repeat < 2:
        parser.error("--repeat must be at least 2 (one warmup plus one measured run)")
    if args.use_cpu_compression:
        if args.formats is None:
            args.formats = ["lz4"]
        elif set(args.formats) != {"lz4"}:
            parser.error("--use-cpu-compression only supports --formats lz4")

    try:
        device_has_de = device_has_decompression_engine()
        if device_has_de is None:
            logger.warning(
                "could not query the GPU for a decompression engine; assuming it has one"
            )
            device_has_de = True
        elif not device_has_de:
            logger.info("no hardware decompression engine on this GPU; skipping the 'de' backend")
        pairs = selected_pairs(args.formats, args.backends, device_has_de)
        manifest = args.data_dir / "dataset_manifest.csv"
        schema, query_dir, query_names, decimal_types = prepare_workload(
            manifest, args.output_dir / "workload", args.queries
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    runs_dir = args.output_dir / "runs"
    configs_dir = args.output_dir / "configs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    groups = sorted({decimal_types[name] for name in query_names})
    jobs = [
        (fmt, backend, dt, [n for n in query_names if decimal_types[n] == dt])
        for fmt, backend in pairs
        for dt in groups
    ]
    jobs = [job for job in jobs if job[3]]
    targets = [
        runs_dir / (f"{fmt}_{backend}.db3" if len(groups) == 1 else f"{fmt}_{backend}_{dt}.db3")
        for fmt, backend, dt, _ in jobs
    ]
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        parser.error(f"{len(existing)} run database(s) already exist; pass --force to replace them")

    apply_runtime_env()

    binaries = {
        "server_bin": args.server_bin,
        "task_manager_bin": args.task_manager_bin,
        "cli_bin": args.cli_bin,
    }
    for (fmt, backend, decimal_type, group_queries), output_db in zip(jobs, targets, strict=True):
        config = benchmark_config(
            data_dir=args.data_dir,
            schema=schema,
            query_dir=query_dir,
            query_names=group_queries,
            output_db=output_db,
            compression_format=fmt,
            decompression_backend=backend,
            repeat=args.repeat,
            decimal_type=decimal_type,
            binaries=binaries,
            use_cpu_compression=args.use_cpu_compression,
            compression_level=args.compression_level,
            zone_map_partition_size=args.zone_map_partition_size,
            shmem_policy=args.shmem_policy,
        )
        config_path = configs_dir / output_db.with_suffix(".json").name
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        _run([sys.executable, "-m", "gqe_bench.runner", "--json", str(config_path)])

    logger.info("generated %d queries and %d run config(s)", len(query_names), len(jobs))

    report_dir = args.output_dir / "report"
    _run(
        [
            sys.executable,
            "-m",
            "gqe_bench.decompression.report",
            "--databases",
            *map(str, targets),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(report_dir),
        ]
    )


if __name__ == "__main__":
    main()
