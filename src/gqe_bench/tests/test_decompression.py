# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Unit tests for the decompression-throughput workflow."""

import csv
import importlib.resources
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from gqe_bench.decompression import benchmark_throughput
from gqe_bench.decompression.benchmark_throughput import (
    apply_runtime_env,
    benchmark_config,
    build_parser,
    prepare_workload,
    selected_pairs,
)
from gqe_bench.decompression.extract import DECIMAL_REPRESENTATIONS
from gqe_bench.decompression.report import (
    BUFFER_RANGES,
    RAW_FIELDS,
    clip_to_ranges,
    merge_duration_ns,
    physical_type,
    read_h2d_transfers,
    read_run_info,
    read_scoped_activity,
    select_databases,
    write_calibration_db,
)
from gqe_bench.query_source import QuerySource
from gqe_bench.recording import _GQE_EXTENSION_DDL
from gqe_bench.suites import get_suite
from gqe_bench.suites.decompression import DecompressionSuite


def _manifest(path: Path, extra: list[dict] | None = None) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "table_name",
                "column",
                "sql_type",
                "nvcomp_physical_type",
                "mapping_reason",
                "decimal_type",
                "rows",
                "logical_bytes",
                "parquet_path",
                "source_table",
                "column_kind",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "table_name": "tpch_nation_n_nationkey",
                "column": "n_nationkey",
                "sql_type": "INT",
                "nvcomp_physical_type": "INT",
                "mapping_reason": "",
                "decimal_type": "",
                "rows": "25",
                "logical_bytes": "100",
                "parquet_path": "/data/nation.parquet",
                "source_table": "nation",
                "column_kind": "fixed_width",
            }
        )
        for row in extra or []:
            writer.writerow(row)


def test_decompression_suite_is_registered_and_sql_only() -> None:
    suite = get_suite(DecompressionSuite.NAME)
    assert suite is DecompressionSuite
    assert suite.available_queries(QuerySource.SQL, None) == []
    assert suite.available_queries(QuerySource.SQL, ["column_a"]) == ["column_a"]
    with pytest.raises(ValueError, match="SQL queries only"):
        suite.available_queries(QuerySource.HANDCODED, ["column_a"])


def test_selected_pairs_keep_only_supported_backends() -> None:
    assert selected_pairs(["ans", "lz4", "bitpacking"], ["auto", "de", "sm"]) == [
        ("ans", "auto"),
        ("lz4", "auto"),
        ("lz4", "de"),
        ("lz4", "sm"),
        ("bitpacking", "sm"),
    ]
    with pytest.raises(ValueError, match="select no supported"):
        selected_pairs(["ans"], ["de"])


def test_selected_pairs_skip_de_on_a_gpu_without_a_decompression_engine() -> None:
    assert selected_pairs(["lz4"], None, device_has_de=False) == [("lz4", "auto"), ("lz4", "sm")]
    with pytest.raises(ValueError, match="no decompression engine"):
        selected_pairs(["lz4"], ["de"], device_has_de=False)


def test_prepare_workload_emits_one_column_count_query(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    manifest = data_dir / "dataset_manifest.csv"
    _manifest(manifest)

    schema, queries, names, decimal_types = prepare_workload(manifest, tmp_path / "workload")

    assert names == ["tpch_nation_n_nationkey"]
    assert schema.read_text() == "CREATE TABLE tpch_nation_n_nationkey (col INT);\n"
    assert (queries / "tpch_nation_n_nationkey.sql").read_text() == (
        "SELECT COUNT(col) AS value FROM tpch_nation_n_nationkey;\n"
    )
    # a column with no DECIMAL representation of its own still has to name one to run under
    assert decimal_types == {"tpch_nation_n_nationkey": "double"}


def test_decimal_columns_are_extracted_once_per_storage_representation() -> None:
    """GQE_DECIMAL_TYPE decides whether a DECIMAL lands in the CHAR or the LONGLONG bucket."""
    suffixes = [suffix for suffix, _, _, _ in DECIMAL_REPRESENTATIONS]
    physical = [phys for _, _, phys, _ in DECIMAL_REPRESENTATIONS]
    assert suffixes == ["double", "decimal"]
    assert physical == ["CHAR", "LONGLONG"]
    # every value is an nvCOMP enumerator: consumers group by this column
    assert set(physical) <= {"CHAR", "INT", "LONGLONG"}


def test_prepare_workload_groups_queries_by_decimal_representation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    manifest = data_dir / "dataset_manifest.csv"
    _manifest(
        manifest,
        extra=[
            {
                "table_name": "tpch_lineitem_l_tax_double",
                "column": "l_tax",
                "sql_type": "DECIMAL",
                "nvcomp_physical_type": "CHAR",
                "mapping_reason": "",
                "decimal_type": "double",
                "rows": "1",
                "logical_bytes": "8",
                "parquet_path": "x",
                "source_table": "lineitem",
                "column_kind": "fixed_width",
            },
            {
                "table_name": "tpch_lineitem_l_tax_decimal",
                "column": "l_tax",
                "sql_type": "DECIMAL",
                "nvcomp_physical_type": "LONGLONG",
                "mapping_reason": "",
                "decimal_type": "decimal",
                "rows": "1",
                "logical_bytes": "8",
                "parquet_path": "x",
                "source_table": "lineitem",
                "column_kind": "fixed_width",
            },
        ],
    )

    _, _, names, decimal_types = prepare_workload(manifest, tmp_path / "workload")

    assert decimal_types["tpch_lineitem_l_tax_double"] == "double"
    assert decimal_types["tpch_lineitem_l_tax_decimal"] == "decimal"
    assert len(names) == 3


def test_default_repeat_has_one_warmup_and_four_samples() -> None:
    args = build_parser().parse_args(["--data-dir", "/data", "--output-dir", "/output"])
    assert args.repeat == 5


def test_config_is_single_worker_single_partition_without_overlap(tmp_path: Path) -> None:
    config = benchmark_config(
        data_dir=tmp_path / "data",
        schema=tmp_path / "schema.sql",
        query_dir=tmp_path / "queries",
        query_names=["tpch_nation_n_nationkey"],
        output_db=tmp_path / "run.db3",
        compression_format="ans",
        decompression_backend="auto",
        repeat=3,
        decimal_type="double",
        binaries={"server_bin": None, "task_manager_bin": None, "cli_bin": None},
    )

    assert config["num_gpus"] == 1
    assert config["num_workers"] == [1]
    assert config["num_partitions"] == [1]
    assert config["use_overlap_mtx"] == [False]
    assert config["time_breakdown"] is True
    # the representation comes from the manifest, it is not assumed
    assert config["decimal_type"] == ["double"]
    assert config["storage_device_kind"] == ["shared_segment_memory"]


def test_merge_duration_unions_overlapping_activity() -> None:
    assert merge_duration_ns([(10, 30), (20, 40), (50, 60)]) == 40


def test_clip_keeps_the_overlapping_part_of_an_activity() -> None:
    """A decode straddling the range boundary is clipped in, not dropped.

    NVTX marker timestamps come from the host clock and activity timestamps from the device clock,
    so a decode owned by a range can be recorded as starting before it or ending after it. Dropping
    those discards whole decodes; the boundary case that motivated clipping was a 2.06 ms kernel
    whose end landed 14 us past its 2.99 ms range.
    """
    clipped = clip_to_ranges([(90, 130), (400, 500)], [(100, 300)])
    assert clipped == [(100, 130)]


def test_scoped_activity_matches_marker_and_activity_gpu() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE gqe_run_cupti_marker_activity(
          mra_experiment_id, mra_run_number, mra_gpu_info_id,
          mra_name, mra_start_time, mra_end_time);
        CREATE TABLE gqe_run_cupti_kernel_activity(
          ka_experiment_id, ka_run_number, ka_gpu_info_id,
          ka_start_time, ka_end_time);
        CREATE TABLE gqe_run_cupti_mem_decompress_activity(
          mda_experiment_id, mda_run_number, mda_gpu_info_id,
          mda_start_time, mda_end_time);
        """
    )
    conn.execute(
        "INSERT INTO gqe_run_cupti_marker_activity VALUES (?, ?, ?, ?, ?, ?)",
        (7, 1, 11, "Decompressing data", 100, 300),
    )
    conn.executemany(
        "INSERT INTO gqe_run_cupti_kernel_activity VALUES (?, ?, ?, ?, ?)",
        [
            (7, 1, 11, 120, 180),
            (7, 1, 11, 170, 220),
            (7, 1, 11, 90, 130),
            (7, 1, 12, 120, 280),
        ],
    )
    conn.execute(
        "INSERT INTO gqe_run_cupti_mem_decompress_activity VALUES (?, ?, ?, ?, ?)",
        (7, 1, 11, 240, 280),
    )

    activity = read_scoped_activity(conn)[(7, 1, "value")]

    # Three of the four kernels count: two lie inside the range, the third starts 10 ns before it
    # and is clipped to (100, 130), and the fourth ran on another GPU. The union of the clipped
    # kernels is 100..220 and the mem-decompress activity adds 240..280.
    assert activity["decompress_s"] == pytest.approx(160 / 1e9)


def test_scoped_activity_flags_buffers_whose_ranges_overlap() -> None:
    """Concurrent decode of two buffers is refused rather than misattributed.

    Attribution here is by time containment, which only works while the engine finishes one
    buffer before starting the next. If that changes, an activity inside the overlap belongs to
    neither range alone, and reporting it against whichever range is examined first would be
    silently wrong.
    """
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE gqe_run_cupti_marker_activity (
          mra_experiment_id INT, mra_run_number INT, mra_gpu_info_id INT,
          mra_name TEXT, mra_start_time INT, mra_end_time INT);
        CREATE TABLE gqe_run_cupti_kernel_activity (
          ka_experiment_id INT, ka_run_number INT, ka_gpu_info_id INT,
          ka_start_time INT, ka_end_time INT);
        CREATE TABLE gqe_run_cupti_mem_decompress_activity (
          mda_experiment_id INT, mda_run_number INT, mda_gpu_info_id INT,
          mda_start_time INT, mda_end_time INT);
        INSERT INTO gqe_run_cupti_marker_activity VALUES
          (7, 1, 1, 'Decompressing chars',   100, 300),
          (7, 1, 1, 'Decompressing offsets', 200, 400);
        INSERT INTO gqe_run_cupti_kernel_activity VALUES (7, 1, 1, 210, 260);
        """
    )

    activity = read_scoped_activity(conn)

    assert activity[(7, 1, "char")]["overlapped"]
    assert activity[(7, 1, "offset")]["overlapped"]


def test_scoped_activity_does_not_flag_back_to_back_ranges() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE gqe_run_cupti_marker_activity (
          mra_experiment_id INT, mra_run_number INT, mra_gpu_info_id INT,
          mra_name TEXT, mra_start_time INT, mra_end_time INT);
        CREATE TABLE gqe_run_cupti_kernel_activity (
          ka_experiment_id INT, ka_run_number INT, ka_gpu_info_id INT,
          ka_start_time INT, ka_end_time INT);
        CREATE TABLE gqe_run_cupti_mem_decompress_activity (
          mda_experiment_id INT, mda_run_number INT, mda_gpu_info_id INT,
          mda_start_time INT, mda_end_time INT);
        INSERT INTO gqe_run_cupti_marker_activity VALUES
          (7, 1, 1, 'Decompressing chars',   100, 200),
          (7, 1, 1, 'Decompressing offsets', 200, 300);
        INSERT INTO gqe_run_cupti_kernel_activity VALUES (7, 1, 1, 120, 180);
        """
    )

    activity = read_scoped_activity(conn)

    assert not activity[(7, 1, "char")]["overlapped"]
    assert not activity[(7, 1, "offset")]["overlapped"]


def _config(tmp_path: Path, **options: Any) -> dict[str, Any]:
    return benchmark_config(
        data_dir=tmp_path / "data",
        schema=tmp_path / "schema.sql",
        query_dir=tmp_path / "queries",
        query_names=["tpch_nation_n_nationkey"],
        output_db=tmp_path / "run.db3",
        compression_format="lz4",
        decompression_backend="de",
        repeat=3,
        decimal_type="double",
        binaries={"server_bin": None, "task_manager_bin": None, "cli_bin": None},
        **options,
    )


def test_config_leaves_compression_and_memory_layout_to_the_defaults(tmp_path: Path) -> None:
    config = _config(tmp_path)

    for key in (
        "use_cpu_compression",
        "compression_level",
        "zone_map_partition_size",
        "shmem_policy",
    ):
        assert key not in config


def test_config_carries_the_cpu_compression_and_memory_layout_options(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        use_cpu_compression=True,
        compression_level=12,
        zone_map_partition_size=10_000_000,
        shmem_policy="per_node_arenas_bound_overflow",
    )

    assert config["use_cpu_compression"] == [True]
    assert config["compression_level"] == [12]
    assert config["zone_map_partition_size"] == [10_000_000]
    assert config["shmem_policy"] == ["per_node_arenas_bound_overflow"]


def test_cpu_compression_options_parse_and_default_to_the_gpu() -> None:
    parser = build_parser()
    base = ["--data-dir", "/data", "--output-dir", "/output"]

    defaults = parser.parse_args(base)
    assert not defaults.use_cpu_compression
    assert defaults.compression_level is None
    assert defaults.shmem_policy is None

    args = parser.parse_args(
        base
        + [
            "--use-cpu-compression",
            "--compression-level",
            "12",
            "--shmem-policy",
            "per_node_arenas_bound_overflow",
        ]
    )
    assert args.use_cpu_compression
    assert args.compression_level == 12
    assert args.shmem_policy == "per_node_arenas_bound_overflow"
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--compression-level", "13"])
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--shmem-policy", "interleaved"])


def test_runtime_env_sizes_the_heap_from_an_inherited_pool(monkeypatch):
    """A caller that sets only the pool still gets a symmetric heap big enough to hold it.

    The heap used to be derived from the device default regardless, which leaves it too small for a
    larger inherited pool and oversized for a smaller one.
    """
    monkeypatch.setattr(benchmark_throughput, "device_total_bytes", lambda: 8 * 1024**3)
    env = {"GQE_MAX_QUERY_MEMORY": str(64 * 1024**3)}

    benchmark_throughput.apply_runtime_env(env)

    assert int(env["NVSHMEM_SYMMETRIC_SIZE"]) > int(env["GQE_MAX_QUERY_MEMORY"])
    assert env["GQE_MAX_QUERY_MEMORY"] == str(64 * 1024**3)


def test_runtime_env_keeps_a_malformed_pool_from_crashing(monkeypatch):
    monkeypatch.setattr(benchmark_throughput, "device_total_bytes", lambda: None)
    env = {"GQE_MAX_QUERY_MEMORY": "lots"}

    benchmark_throughput.apply_runtime_env(env)

    assert "NVSHMEM_SYMMETRIC_SIZE" not in env


def test_runtime_env_disables_cuda_vmm(monkeypatch):
    """Without this the hardware decompression engine fails every decode with nvCOMP code=12."""
    monkeypatch.setattr(
        "gqe_bench.decompression.benchmark_throughput.device_total_bytes", lambda: None
    )
    env: dict[str, str] = {}
    apply_runtime_env(env)
    assert env["NVSHMEM_DISABLE_CUDA_VMM"] == "true"


def test_runtime_env_pins_the_pool_to_a_fraction_of_device_memory(monkeypatch):
    monkeypatch.setattr(
        "gqe_bench.decompression.benchmark_throughput.device_total_bytes", lambda: 1024**3
    )
    env: dict[str, str] = {}
    apply_runtime_env(env)
    pool = int(1024**3 * 0.90) // 256 * 256
    assert env["GQE_MAX_QUERY_MEMORY"] == str(pool)
    assert env["GQE_INITIAL_QUERY_MEMORY"] == str(pool)
    # the symmetric heap has to be able to hold the pool
    assert int(env["NVSHMEM_SYMMETRIC_SIZE"]) > pool


def test_runtime_env_never_overrides_an_explicit_setting(monkeypatch):
    monkeypatch.setattr(
        "gqe_bench.decompression.benchmark_throughput.device_total_bytes", lambda: 1024**3
    )
    env = {
        "NVSHMEM_DISABLE_CUDA_VMM": "false",
        "GQE_MAX_QUERY_MEMORY": "123456",
        "NVSHMEM_SYMMETRIC_SIZE": "654321",
    }
    apply_runtime_env(env)
    assert env["NVSHMEM_DISABLE_CUDA_VMM"] == "false"
    assert env["GQE_MAX_QUERY_MEMORY"] == "123456"
    assert env["NVSHMEM_SYMMETRIC_SIZE"] == "654321"


def test_runtime_env_survives_a_machine_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(
        "gqe_bench.decompression.benchmark_throughput.device_total_bytes", lambda: None
    )
    env: dict[str, str] = {}
    apply_runtime_env(env)
    assert "GQE_MAX_QUERY_MEMORY" not in env
    assert env["NVSHMEM_DISABLE_CUDA_VMM"] == "true"


def test_runtime_env_raises_memlock_to_the_hard_limit(monkeypatch):
    """A finite hard limit must still lift the soft one, not fail and keep the default."""
    limits = {"value": (64 * 1024, 16 << 30)}
    monkeypatch.setattr(
        benchmark_throughput.resource, "getrlimit", lambda _resource: limits["value"]
    )

    def setrlimit(_resource, new):
        if new[1] > limits["value"][1]:
            raise ValueError("current limit exceeds maximum limit")
        limits["value"] = new

    monkeypatch.setattr(benchmark_throughput.resource, "setrlimit", setrlimit)
    monkeypatch.setattr(benchmark_throughput, "device_total_bytes", lambda: None)

    apply_runtime_env({})

    assert limits["value"] == (16 << 30, 16 << 30)


def _string_meta(rows: int) -> dict[str, str]:
    return {
        "table_name": "t",
        "rows": str(rows),
        "nvcomp_physical_type": "CHAR",
        "mapping_reason": "VARCHAR",
    }


def test_narrow_string_offsets_are_int32():
    meta = _string_meta(rows=1000)
    assert physical_type(meta, "char", 50_000) == ("CHAR", "VARCHAR")
    offset_type, offset_reason = physical_type(meta, "offset", 4 * 1000)
    assert offset_type == "INT"
    assert offset_reason != "VARCHAR"


def test_wide_string_offsets_are_int64():
    """cuDF widens offsets once the character payload passes INT32_MAX bytes."""
    meta = _string_meta(rows=1000)
    assert physical_type(meta, "offset", 8 * 1000)[0] == "LONGLONG"


def test_an_impossible_offset_width_is_an_error_not_a_guess():
    meta = _string_meta(rows=1000)
    with pytest.raises(SystemExit):
        physical_type(meta, "offset", 3 * 1000)


def test_fixed_width_parts_keep_the_column_type():
    meta = {"nvcomp_physical_type": "LONGLONG", "mapping_reason": "DECIMAL64", "rows": "10"}
    assert physical_type(meta, "value", 80) == ("LONGLONG", "DECIMAL64")


def _activity_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE gqe_run_cupti_marker_activity(
          mra_experiment_id, mra_run_number, mra_gpu_info_id,
          mra_name, mra_start_time, mra_end_time);
        CREATE TABLE gqe_run_cupti_kernel_activity(
          ka_experiment_id, ka_run_number, ka_gpu_info_id,
          ka_start_time, ka_end_time);
        CREATE TABLE gqe_run_cupti_mem_decompress_activity(
          mda_experiment_id, mda_run_number, mda_gpu_info_id,
          mda_start_time, mda_end_time);
        """
    )
    return conn


def test_buffer_range_names_match_the_gqe_nvtx_contract() -> None:
    """The names must equal what GQE's nvtx_name(decompress_unit) emits.

    GQE (include/gqe/storage/in_memory.hpp) owns these strings. If either side renames a range,
    nothing fails at runtime: the report just finds no activity for the buffer. Update this test
    together with nvtx_name() in GQE.
    """
    assert BUFFER_RANGES == {
        "Decompressing data": "value",
        "Decompressing chars": "char",
        "Decompressing offsets": "offset",
    }


def test_each_buffer_range_gets_its_own_activity() -> None:
    """The two buffers of a string column must not share one interval."""
    conn = _activity_db()
    chars = next(name for name, part in BUFFER_RANGES.items() if part == "char")
    offsets = next(name for name, part in BUFFER_RANGES.items() if part == "offset")
    conn.executemany(
        "INSERT INTO gqe_run_cupti_marker_activity VALUES (?, ?, ?, ?, ?, ?)",
        [
            (7, 1, 11, chars, 100, 200),
            (7, 1, 11, offsets, 300, 400),
        ],
    )
    conn.executemany(
        "INSERT INTO gqe_run_cupti_kernel_activity VALUES (?, ?, ?, ?, ?)",
        [(7, 1, 11, 110, 190), (7, 1, 11, 310, 330)],
    )

    scoped = read_scoped_activity(conn)

    assert scoped[(7, 1, "char")]["decompress_s"] == pytest.approx(80 / 1e9)
    assert scoped[(7, 1, "offset")]["decompress_s"] == pytest.approx(20 / 1e9)


def test_report_reads_only_the_databases_it_is_given(tmp_path: Path) -> None:
    """A database left by an earlier sweep must not leak into this run's CSVs."""
    stale, fresh = tmp_path / "lz4_de.db3", tmp_path / "zstd_auto.db3"
    stale.touch()
    fresh.touch()

    assert select_databases(tmp_path, None) == sorted([stale, fresh])
    assert select_databases(None, [fresh]) == [fresh]
    with pytest.raises(SystemExit, match="do not exist"):
        select_databases(None, [tmp_path / "missing.db3"])


def test_calibration_db_carries_the_samples_and_only_host_to_device_copies(tmp_path: Path) -> None:
    """GQE's calibration reads cr_tp.db3, so it must hold exactly the samples and H2D copies."""
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE gqe_run_cupti_memcpy_activity(mca_run_number, mca_memcpy_kind, mca_bytes, "
        "mca_start_time, mca_end_time)"
    )
    conn.executemany(
        "INSERT INTO gqe_run_cupti_memcpy_activity VALUES (?, ?, ?, ?, ?)",
        [(1, 1, 1 << 30, 100, 600), (1, 2, 1 << 20, 100, 200), (2, 1, 1 << 26, 0, 40)],
    )
    h2d_transfers = read_h2d_transfers(conn, "lz4_de.db3")
    assert h2d_transfers == [("lz4_de.db3", 1, 1 << 30, 500), ("lz4_de.db3", 2, 1 << 26, 40)]

    sample = {field: "x" for field in RAW_FIELDS} | {
        "repeat_num": 1,
        "measured_ratio": 2.0,
        "uncompressed_bytes": 100,
        "compressed_bytes": 50,
        "decode_status": "stored_raw",
        "decompress_s": None,
        "throughput_GiBps": None,
    }
    run_info = {
        "gpu_names": {"NVIDIA GB200"},
        "hostnames": {"node-b", "node-a"},
        "dates": {"2026-10-08", "2026-10-07"},
        "gqe_revisions": {"9f79dce1"},
        "zone_map_partition_sizes": {"10000000", "200000"},
    }
    path = tmp_path / "cr_tp.db3"
    write_calibration_db(path, [sample], h2d_transfers, run_info)
    write_calibration_db(path, [sample], h2d_transfers, run_info)  # a rerun replaces the file

    with sqlite3.connect(str(path)) as out:
        assert out.execute("SELECT COUNT(*) FROM raw_samples").fetchone() == (1,)
        assert out.execute("SELECT throughput_GiBps FROM raw_samples").fetchone() == (None,)
        assert out.execute("SELECT SUM(bytes) FROM h2d_transfers").fetchone() == (
            (1 << 30) + (1 << 26),
        )
        assert out.execute("SELECT * FROM run_info").fetchall() == [
            (
                "NVIDIA GB200",
                "node-a, node-b",
                "2026-10-07",
                "2026-10-08",
                "9f79dce1",
                "200000, 10000000",
            )
        ]

    with pytest.raises(SystemExit, match="one GPU"):
        write_calibration_db(
            path, [sample], h2d_transfers, run_info | {"gpu_names": {"NVIDIA GB200", "NVIDIA B200"}}
        )


def test_run_info_names_the_gpu_host_date_revision_and_partition_size() -> None:
    """The conditions come from the tables gqe-bench records with every experiment."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        importlib.resources.files("database_benchmarking_tools.sql")
        .joinpath("create_experiment_db.sql")
        .read_text(encoding="utf-8")
    )
    conn.executescript(_GQE_EXTENSION_DDL)
    conn.executescript(
        """
        INSERT INTO hw_info (h_id, h_hostname, h_cpu_arch) VALUES (1, 'node-a', 'aarch64');
        INSERT INTO gpu_info (g_id, g_hw_info_id, g_gpu_uuid, g_product_name)
          VALUES (1, 1, 'GPU-1', 'NVIDIA GB200');
        INSERT INTO build_info (b_id, b_revision, b_is_dirty) VALUES (1, '9f79dce1', 1);
        INSERT INTO data_info (d_id) VALUES (1);
        INSERT INTO gqe_data_info_ext (de_id, de_data_info_id, de_zone_map_partition_size)
          VALUES (1, 1, 10000000);
        INSERT INTO experiment (e_id, e_sut_info_id, e_build_info_id, e_data_info_ext_id, e_timestamp)
          VALUES (1, 5993586517390597806, 1, 1, 1791400000);
        INSERT INTO experiment_gpu VALUES (1, 1, 0);
        """
    )
    (date,) = conn.execute("SELECT e_date FROM experiment").fetchone()
    assert read_run_info(conn) == {
        "gpu_names": {"NVIDIA GB200"},
        "hostnames": {"node-a"},
        "dates": {date},
        "gqe_revisions": {"9f79dce1-dirty"},
        "zone_map_partition_sizes": {"10000000"},
    }
