#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate raw-sample and p50 files from decompression measurements.

Reads the per-(format, backend) ExperimentDB files produced by gqe-decompression-bench and emits:

  cr_tp_raw_samples.csv  one row per measured repetition
  cr_tp_p50.csv          grouped median, keyed by column / datatype / format / backend / column_part
  cr_tp.db3              the same raw samples as a SQLite table, plus the host-to-device copies the
                         runs recorded and the conditions they ran under (GPU, hosts, dates, GQE
                         revision, zone map partition size). This is the input of GQE's
                         scripts/calibration, which derives its decode-throughput tables, copy
                         bandwidth and SM advantage from it with SQL and names the GPU and the
                         conditions in the generated header. Throughput is in GiB/s.

Throughput is decompressed-output bytes over the union of GPU activity intervals inside GQE's
per-buffer ``Decompressing data`` / ``chars`` / ``offsets`` NVTX ranges. Kernel and hardware-decompression CUPTI activities are both
included. The range supplies ownership; its CPU wall-clock duration is not used, and kernel names
are deliberately ignored.

Repetition 0 is dropped as warm-up.
P50 is the median throughput across the remaining measured repetitions in each group.

All measured buffers remain in both CSV files.

String columns produce two rows per column, `char` and `offset`, because GQE stores those as
separate buffers with independent compression ratios. They are kept separate rather than merged:
the offset array is a dense monotonic integer sequence and compresses nothing like the character
data, so averaging the two would describe neither.

Usage:
  gqe-decompression-report (--runs-dir DIR | --databases FILE ...) --manifest FILE --output-dir DIR

--runs-dir reads every .db3 in the directory. --databases reads only the named files, which is what
gqe-decompression-bench passes so that databases left behind by an earlier sweep stay out of the CSVs.

Example:
  gqe-decompression-report --runs-dir /scratch/out/runs \
      --manifest /scratch/out/data/dataset_manifest.csv --output-dir /scratch/out/report
"""

from __future__ import annotations

import argparse
import csv
import logging
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from gqe_bench.decompression.extract import (
    STRING_OFFSET_ELEMENT_TYPES,
    STRING_OFFSET_MAPPING_REASON,
    read_manifest,
)
from gqe_bench.logger import add_log_level_argument, configure_logging

logger = logging.getLogger(__name__)

# Throughput is reported in GiB/s, the same binary unit the buffer sizes are quoted in,
# so a rate and a size can be divided without a unit conversion in between.
BYTES_PER_GIB = 1 << 30

# GQE opens one range per decompressed buffer (see decompress_unit in gqe's
# include/gqe/storage/in_memory.hpp). A string column decodes as two buffers, so they need their
# own ranges: scoping to the enclosing "Decompressing columns" range would give both parts the same
# interval and each part's "throughput" would be the column's, scaled by its share of the bytes.
_UNIT_PART_NAMES = {"chars": "char", "offsets": "offset"}
BUFFER_RANGES = {
    "Decompressing data": "value",
    "Decompressing chars": "char",
    "Decompressing offsets": "offset",
}

# The tables of cr_tp.db3. raw_samples has the columns of cr_tp_raw_samples.csv with a type each, so
# a reader can aggregate without parsing; h2d_transfers is one row per host-to-device copy CUPTI
# recorded, which is where a GPU's copy bandwidth comes from; run_info is one row with the conditions
# of the runs, comma-separated where the runs differ.
CALIBRATION_DB_SCHEMA = """
CREATE TABLE raw_samples (
  source_table TEXT NOT NULL,
  "column" TEXT NOT NULL,
  table_name TEXT NOT NULL,
  decimal_type TEXT NOT NULL,
  column_kind TEXT NOT NULL,
  sql_type TEXT NOT NULL,
  nvcomp_physical_type TEXT NOT NULL,
  mapping_reason TEXT NOT NULL,
  format TEXT NOT NULL,
  backend TEXT NOT NULL,
  column_part TEXT NOT NULL,
  repeat_num INTEGER NOT NULL,
  measured_ratio REAL NOT NULL,
  uncompressed_bytes INTEGER NOT NULL,
  compressed_bytes INTEGER NOT NULL,
  decode_status TEXT NOT NULL,
  decompress_s REAL,
  throughput_GiBps REAL
);
CREATE TABLE h2d_transfers (
  database TEXT NOT NULL,
  run_number INTEGER NOT NULL,
  bytes INTEGER NOT NULL,
  duration_ns INTEGER NOT NULL
);
CREATE TABLE run_info (
  gpu_name TEXT NOT NULL,
  hostnames TEXT NOT NULL,
  first_date TEXT NOT NULL,
  last_date TEXT NOT NULL,
  gqe_revisions TEXT NOT NULL,
  zone_map_partition_sizes TEXT NOT NULL
);
"""

# What read_run_info collects from each run database: the measured GPU's product name, its host, the
# date of each experiment, the GQE revision with "-dirty" for a modified checkout, and the zone map
# partition size of the loads.
RUN_INFO_KEYS = ("gpu_names", "hostnames", "dates", "gqe_revisions", "zone_map_partition_sizes")
RUN_INFO_QUERIES = {
    "gpu_names": "SELECT DISTINCT g_product_name FROM experiment_gpu "
    "JOIN gpu_info ON g_id = eg_gpu_info_id WHERE g_product_name IS NOT NULL",
    "hostnames": "SELECT DISTINCT h_hostname FROM experiment_gpu "
    "JOIN gpu_info ON g_id = eg_gpu_info_id JOIN hw_info ON h_id = g_hw_info_id",
    "dates": "SELECT DISTINCT e_date FROM experiment",
    "gqe_revisions": "SELECT DISTINCT b_revision || CASE WHEN b_is_dirty THEN '-dirty' ELSE '' END "
    "FROM experiment JOIN build_info ON b_id = e_build_info_id "
    "WHERE b_revision IS NOT NULL AND b_revision != ''",
    "zone_map_partition_sizes": "SELECT DISTINCT de_zone_map_partition_size FROM experiment "
    "JOIN gqe_data_info_ext ON de_id = e_data_info_ext_id",
}

# CUPTI's memcpy kind for a host-to-device copy.
MEMCPY_KIND_HTOD = 1

# One flat row per (experiment, run). column_part distinguishes the two buffers of a string column
# ("char"/"offset") from the single buffer of a fixed-width one ("value").
QUERY = """
SELECT
  r_experiment_id           AS experiment_id,
  q_name                    AS bucket_name,
  de_compression_format     AS format,
  de_decompression_backend  AS backend,
  r_number                  AS repeat_num,
  cs_column_part            AS column_part,
  cs_uncompressed_bytes     AS uncompressed_bytes,
  cs_compressed_bytes       AS compressed_bytes,
  cs_compression_ratio      AS measured_ratio,
  cs_compressed_slices      AS compressed_slices
FROM run
JOIN experiment        ON e_id = r_experiment_id
JOIN gqe_data_info_ext ON de_id = e_data_info_ext_id
JOIN query_info        ON q_id = e_query_info_id
JOIN gqe_table_stats   ON ts_data_info_ext_id = de_id
                      AND ts_query_info_id = q_id
                      -- Keep only the table this query reads. gqe-bench stores query names
                      -- with a leading 'Q'.
                      AND 'Q' || ts_table_name = q_name
JOIN gqe_column_stats  ON cs_gqe_table_stats_id = ts_id
WHERE r_number > 0
"""

RAW_FIELDS = [
    "source_table",
    "column",
    # the extracted dataset, and which DECIMAL representation it holds: a DECIMAL source column
    # produces one dataset per representation and they must not be averaged together
    "table_name",
    "decimal_type",
    "column_kind",
    "sql_type",
    "nvcomp_physical_type",
    "mapping_reason",
    "format",
    "backend",
    "column_part",
    "repeat_num",
    "measured_ratio",
    "uncompressed_bytes",
    "compressed_bytes",
    "decode_status",
    "decompress_s",
    "throughput_GiBps",
]
P50_FIELDS = [
    "source_table",
    "column",
    # a DECIMAL source column is measured once per storage representation, and the two are
    # different data in different throughput buckets, so they must not share a group
    "table_name",
    "decimal_type",
    "column_kind",
    "sql_type",
    "nvcomp_physical_type",
    "mapping_reason",
    "format",
    "backend",
    "column_part",
    "n_samples",
    "measured_ratio",
    "uncompressed_bytes",
    "compressed_bytes",
    "decode_status",
    "throughput_GiBps_p50",
]


def merge_duration_ns(intervals: list[tuple[int, int]]) -> int:
    """Return the duration of the union of half-open CUPTI timestamp intervals."""
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    start, end = intervals[0]
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def clip_to_ranges(
    activities: list[tuple[int, int]], ranges: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Keep the part of each activity that falls inside one of the NVTX ranges.

    An activity that overlaps a range is clipped to it rather than dropped. Requiring full
    containment instead looks safer but silently discards whole decodes: NVTX marker timestamps come
    from the host clock and kernel activity timestamps from the device clock, so a decode can be
    recorded as ending a few microseconds after the range that owns it closed. On a long range the
    skew is invisible, but customer.c_acctbal under cascaded produced a 2.99 ms range around a
    2.06 ms decode kernel whose end landed 14 us past the range, and every one of its samples was
    counted as "compressed data but no decode activity".

    Clipping cannot inflate a measurement -- an activity already inside a range keeps its full
    duration, so every previously reported number is unchanged -- and the caller takes the union of
    what comes back, so overlapping ranges cannot double-count.

    An activity is charged to the first range it overlaps and no further, which is safe only
    because no activity spans two of them: the engine's decompress_batch synchronizes the stream
    before returning, so a buffer's range closes after that buffer's device work has finished and
    the next range opens on an idle stream. If that synchronization ever goes away -- overlapping
    the decodes to hide latency is the obvious reason to drop it -- a kernel could straddle two
    ranges, the part inside the second would be dropped here, and that buffer's throughput would
    come out too high rather than failing visibly. Match the loop to the engine if that changes.
    """
    clipped = []
    for start, end in activities:
        for range_start, range_end in ranges:
            if end <= range_start or start >= range_end:
                continue
            clipped.append((max(start, range_start), min(end, range_end)))
            break
    return clipped


def read_scoped_activity(
    conn: sqlite3.Connection,
) -> dict[tuple[int, int, str], dict[str, int | float]]:
    """Measure CUPTI GPU activity owned by each decompressed buffer.

    Keyed by (experiment, run, column_part), one entry per buffer range the engine opened.
    """
    markers: dict[tuple[int, int, int, str], list[tuple[int, int]]] = defaultdict(list)
    for row in conn.execute(
        "SELECT mra_experiment_id, mra_run_number, mra_gpu_info_id, mra_name, "
        "mra_start_time, mra_end_time "
        "FROM gqe_run_cupti_marker_activity WHERE mra_name IN "
        f"({', '.join('?' * len(BUFFER_RANGES))})",
        tuple(BUFFER_RANGES),
    ):
        markers[(row[0], row[1], row[2], BUFFER_RANGES[row[3]])].append((row[4], row[5]))

    # Two buffers' ranges overlapping in time means the engine decoded them concurrently, and an
    # activity inside the overlap cannot be attributed to either. That cannot happen while
    # decompress_batch synchronizes the stream between buffers, but it is what removing that
    # synchronization to overlap decodes would produce, so detect it and refuse to report those
    # buffers rather than silently charge the work to whichever range is examined first.
    overlapped: set[tuple[int, int, str]] = set()
    spans_by_run: dict[tuple[int, int, int], list[tuple[int, int, str]]] = defaultdict(list)
    for (experiment, run, gpu, part), ranges in markers.items():
        spans_by_run[(experiment, run, gpu)].extend((s, e, part) for s, e in ranges)
    for (experiment, run, _gpu), spans in spans_by_run.items():
        spans.sort()
        for (_, end, part), (next_start, _, next_part) in zip(spans, spans[1:]):
            if next_start < end and part != next_part:
                overlapped.add((experiment, run, part))
                overlapped.add((experiment, run, next_part))

    activities: dict[tuple[int, int, int], list[tuple[int, int]]] = defaultdict(list)
    for row in conn.execute(
        "SELECT ka_experiment_id, ka_run_number, ka_gpu_info_id, ka_start_time, ka_end_time "
        "FROM gqe_run_cupti_kernel_activity"
    ):
        activities[(row[0], row[1], row[2])].append((row[3], row[4]))
    for row in conn.execute(
        "SELECT mda_experiment_id, mda_run_number, mda_gpu_info_id, "
        "mda_start_time, mda_end_time "
        "FROM gqe_run_cupti_mem_decompress_activity"
    ):
        activities[(row[0], row[1], row[2])].append((row[3], row[4]))

    # Kernel and DE-engine work can overlap. Count elapsed GPU time once.
    intervals: dict[tuple[int, int, str], list[tuple[int, int]]] = defaultdict(list)
    for key, ranges in markers.items():
        scoped = clip_to_ranges(activities.get(key[:3], []), ranges)
        intervals[(key[0], key[1], key[3])].extend(scoped)

    return {
        key: {"overlapped": key in overlapped, "decompress_s": merge_duration_ns(spans) / 1e9}
        for key, spans in intervals.items()
    }


def physical_type(
    meta: dict[str, str], column_part: str, uncompressed_bytes: int
) -> tuple[str, str]:
    """The nvCOMP physical type and mapping reason for one buffer of a column.

    The manifest describes a source column, but GQE compresses a string column as two independent
    buffers, and only the character payload uses the column's type. The offsets are their own
    compression unit whose width cuDF chooses: INT32 normally, INT64 once the character payload
    passes INT32_MAX bytes. Both widths occur on sf1k, so the width is measured here -- an offset
    array holds one element per row -- rather than assumed.
    """
    if column_part != "offset":
        return meta["nvcomp_physical_type"], meta.get("mapping_reason", "")
    rows = int(meta["rows"])
    if rows <= 0:
        raise SystemExit(f"{meta['table_name']}: manifest reports {rows} rows, cannot size offsets")
    width = round(uncompressed_bytes / rows)
    if width not in STRING_OFFSET_ELEMENT_TYPES:
        raise SystemExit(
            f"{meta['table_name']} offsets: {uncompressed_bytes} bytes over {rows} rows is "
            f"{uncompressed_bytes / rows:.2f} bytes each, which is neither INT32 nor INT64"
        )
    return (
        STRING_OFFSET_ELEMENT_TYPES[width],
        STRING_OFFSET_MAPPING_REASON.format(width=width),
    )


def load_manifest(path: Path) -> dict[str, dict[str, str]]:
    """The extractor manifest, indexed by the generated table name each row describes."""
    return {row["table_name"]: row for row in read_manifest(path)}


def select_databases(runs_dir: Path | None, databases: list[Path] | None) -> list[Path]:
    """The run databases to report on: the named files, or every .db3 under ``runs_dir``."""
    if databases is not None:
        missing = [path for path in databases if not path.is_file()]
        if missing:
            raise SystemExit(f"run database(s) do not exist: {', '.join(map(str, missing))}")
        return sorted(databases)
    found = sorted(runs_dir.glob("*.db3"))
    if not found:
        raise SystemExit(f"no .db3 files under {runs_dir}")
    return found


def read_h2d_transfers(conn: sqlite3.Connection, database: str) -> list[tuple[str, int, int, int]]:
    """The host-to-device copies of one run database as (database, run, bytes, duration_ns)."""
    return [
        (database, *row)
        for row in conn.execute(
            "SELECT mca_run_number, mca_bytes, mca_end_time - mca_start_time "
            "FROM gqe_run_cupti_memcpy_activity WHERE mca_memcpy_kind = ?",
            (MEMCPY_KIND_HTOD,),
        )
    ]


def read_run_info(conn: sqlite3.Connection) -> dict[str, set[str]]:
    """The conditions one run database recorded, as a set of values per RUN_INFO_KEYS entry."""
    return {
        key: {str(value) for (value,) in conn.execute(query)}
        for key, query in RUN_INFO_QUERIES.items()
    }


def write_calibration_db(
    path: Path,
    raw: list[dict],
    h2d_transfers: list[tuple[str, int, int, int]],
    run_info: dict[str, set[str]],
) -> None:
    """Write the raw samples, host-to-device copies and run conditions as the SQLite input of
    GQE's calibration. A calibration describes one GPU, so the runs must name exactly one."""
    gpu_names = sorted(run_info["gpu_names"])
    if len(gpu_names) != 1:
        raise SystemExit(
            f"the runs must measure one GPU to calibrate it, but they recorded {gpu_names or 'none'}"
        )
    dates = sorted(run_info["dates"])
    path.unlink(missing_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(CALIBRATION_DB_SCHEMA)
        conn.executemany(
            f"INSERT INTO raw_samples VALUES ({', '.join('?' * len(RAW_FIELDS))})",
            [tuple(row[field] for field in RAW_FIELDS) for row in raw],
        )
        conn.executemany("INSERT INTO h2d_transfers VALUES (?, ?, ?, ?)", h2d_transfers)
        conn.execute(
            "INSERT INTO run_info VALUES (?, ?, ?, ?, ?, ?)",
            (
                gpu_names[0],
                ", ".join(sorted(run_info["hostnames"])),
                dates[0] if dates else "",
                dates[-1] if dates else "",
                ", ".join(sorted(run_info["gqe_revisions"])),
                ", ".join(sorted(run_info["zone_map_partition_sizes"], key=int)),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def read_db(
    path: Path,
) -> tuple[list[dict], list[tuple[str, int, int, int]], dict[str, set[str]]]:
    """The measured buffers of one run database, its host-to-device copies and its conditions."""
    conn = sqlite3.connect(str(path))
    try:
        conn.row_factory = sqlite3.Row
        scoped_activity = read_scoped_activity(conn)
        no_activity = {
            "overlapped": False,
            "decompress_s": 0.0,
        }
        rows = []
        for db_row in conn.execute(QUERY):
            row = dict(db_row)
            # An engine with per-unit statistics (gqe#488) names the string parts "chars" and
            # "offsets"; the buffer ranges and the rest of this report use "char" and "offset".
            row["column_part"] = _UNIT_PART_NAMES.get(row["column_part"], row["column_part"])
            run = (row["experiment_id"], row["repeat_num"])
            activity = scoped_activity.get((*run, row["column_part"]))
            rows.append(row | (activity or no_activity))
        return rows, read_h2d_transfers(conn, path.name), read_run_info(conn)
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--runs-dir", type=Path, help="directory of per-(format, backend) .db3 files"
    )
    source.add_argument("--databases", type=Path, nargs="+", help="the .db3 files to report on")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="dataset_manifest.csv from gqe-decompression-extract",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    add_log_level_argument(parser)
    args = parser.parse_args()
    configure_logging(args)

    manifest = load_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dbs = select_databases(args.runs_dir, args.databases)

    raw: list[dict] = []
    h2d_transfers: list[tuple[str, int, int, int]] = []
    run_info: dict[str, set[str]] = {key: set() for key in RUN_INFO_KEYS}
    capture_failures: list[str] = []
    overlapping_parts: set[str] = set()
    skipped_no_manifest = 0
    for db in dbs:
        db_rows, db_h2d_transfers, db_run_info = read_db(db)
        h2d_transfers.extend(db_h2d_transfers)
        for key, values in db_run_info.items():
            run_info[key] |= values
        for row in db_rows:
            table_name = row["bucket_name"].lstrip("Q")
            meta = manifest.get(table_name)
            if meta is None:
                skipped_no_manifest += 1
                continue
            uncompressed = row["uncompressed_bytes"] or 0
            if row["compressed_slices"] == 0:
                # Compression was attempted but did not beat the configured ratio threshold, so
                # GQE stored this buffer verbatim and there is no decode throughput to report.
                decode_status = "stored_raw"
                decompress_s = None
                throughput = None
            elif row["overlapped"]:
                decode_status = "overlapping_ranges"
                decompress_s = None
                throughput = None
                overlapping_parts.add(row["column_part"])
            elif row["decompress_s"] <= 0:
                decode_status = "capture_missing"
                decompress_s = None
                throughput = None
                capture_failures.append(
                    f"{db.name}: {row['bucket_name']} run {row['repeat_num']} "
                    f"({row['column_part']}): compressed data but no scoped CUPTI decode activity"
                )
            else:
                decode_status = "decoded"
                decompress_s = row["decompress_s"]
                throughput = uncompressed / decompress_s / BYTES_PER_GIB
            buffer_physical_type, buffer_mapping_reason = physical_type(
                meta, row["column_part"], uncompressed
            )
            raw.append(
                {
                    "source_table": meta["source_table"],
                    "column": meta["column"],
                    "table_name": table_name,
                    "decimal_type": meta.get("decimal_type", ""),
                    "column_kind": meta["column_kind"],
                    "sql_type": meta["sql_type"],
                    "nvcomp_physical_type": buffer_physical_type,
                    "mapping_reason": buffer_mapping_reason,
                    "format": row["format"],
                    "backend": row["backend"],
                    "column_part": row["column_part"],
                    "repeat_num": row["repeat_num"],
                    "measured_ratio": row["measured_ratio"],
                    "uncompressed_bytes": uncompressed,
                    "compressed_bytes": row["compressed_bytes"],
                    "decode_status": decode_status,
                    "decompress_s": decompress_s,
                    "throughput_GiBps": throughput,
                }
            )

    if not raw:
        raise SystemExit("no measurements matched the manifest; check --runs-dir/--manifest pair")
    if overlapping_parts:
        logger.warning(
            "%s buffers carry no throughput because their decompression ranges overlap in time, "
            "so an activity inside the overlap cannot be attributed to one buffer; this engine "
            "decodes buffers concurrently and the suite needs correlation-based attribution to "
            "measure it",
            ", ".join(sorted(overlapping_parts)),
        )
    if capture_failures:
        examples = "\n".join(f"  {failure}" for failure in capture_failures[:10])
        remainder = len(capture_failures) - min(len(capture_failures), 10)
        suffix = f"\n  ... and {remainder} more" if remainder else ""
        raise SystemExit(
            f"CUPTI coverage failure in {len(capture_failures)} sample(s):\n{examples}{suffix}"
        )

    raw_path = args.output_dir / "cr_tp_raw_samples.csv"
    with raw_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(raw)

    calibration_path = args.output_dir / "cr_tp.db3"
    write_calibration_db(calibration_path, raw, h2d_transfers, run_info)

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in raw:
        groups[
            (
                r["source_table"],
                r["column"],
                r["table_name"],
                r["format"],
                r["backend"],
                r["column_part"],
            )
        ].append(r)

    p50_rows = []
    for _, rows in sorted(groups.items()):
        tps = [r["throughput_GiBps"] for r in rows if r["throughput_GiBps"] is not None]
        head = rows[0]
        p50_rows.append(
            {
                "source_table": head["source_table"],
                "column": head["column"],
                "table_name": head["table_name"],
                "decimal_type": head["decimal_type"],
                "column_kind": head["column_kind"],
                "sql_type": head["sql_type"],
                "nvcomp_physical_type": head["nvcomp_physical_type"],
                "mapping_reason": head["mapping_reason"],
                "format": head["format"],
                "backend": head["backend"],
                "column_part": head["column_part"],
                "n_samples": len(rows),
                "measured_ratio": statistics.mean(r["measured_ratio"] for r in rows),
                "uncompressed_bytes": head["uncompressed_bytes"],
                "compressed_bytes": head["compressed_bytes"],
                "decode_status": head["decode_status"],
                "throughput_GiBps_p50": statistics.median(tps) if tps else None,
            }
        )

    p50_path = args.output_dir / "cr_tp_p50.csv"
    with p50_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=P50_FIELDS)
        writer.writeheader()
        writer.writerows(p50_rows)

    n_str = sum(1 for r in p50_rows if r["column_kind"] == "string")
    logger.info("raw samples : %6d -> %s", len(raw), raw_path)
    logger.info("p50 groups  : %6d -> %s", len(p50_rows), p50_path)
    logger.info("calibration : %6d h2d copies -> %s", len(h2d_transfers), calibration_path)
    logger.info(
        "              (%d string-column parts, %d fixed-width)", n_str, len(p50_rows) - n_str
    )
    if skipped_no_manifest:
        logger.warning("%d rows had no manifest entry and were skipped", skipped_no_manifest)


if __name__ == "__main__":
    main()
