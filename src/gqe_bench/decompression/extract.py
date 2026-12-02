#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize every TPC-H column as a standalone single-column parquet input.

Each (table, column) becomes its own one-column table so the decompression benchmark can measure
that column's compression ratio and decode throughput in isolation.

String columns are included. Note that GQE stores a string column as *two* buffers -- the
character data and the offset array -- and reports them as separate `column_part` rows
("char" and "offset") rather than the single "value" row a fixed-width column produces. Any
aggregation over the results therefore has to key on column_part as well, or the two halves get
averaged together into a meaningless number.

All paths are arguments; nothing host-specific is baked in.

Usage:
  gqe-decompression-extract --dataset-dir DIR --output-dir DIR

DATASET_DIR must contain one subdirectory per TPC-H table (customer/, lineitem/, ...) of
.parquet files.

Example:
  gqe-decompression-extract --dataset-dir /scratch/tpch/sf1k --output-dir /scratch/out/columns
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from gqe_bench.logger import add_log_level_argument, configure_logging

logger = logging.getLogger(__name__)

# Parquet files sampled per table.
FILES_PER_TABLE = 4

FIXED_WIDTH = "fixed_width"
STRING = "string"

# A string column reaches nvCOMP as two buffers with two different physical types. The character
# payload goes in as the column's own type, but the offsets are a separate compression unit -- see
# ``compressed_sliced_string_column::compress`` in gqe's src/storage/sliced_columns.cpp, which reads
# ``_offset_buffer.element_type`` rather than the column type. Reporting both parts under the
# column's type files every offset measurement into the wrong throughput bucket.
#
# The offsets are not always INT32. cuDF widens them to INT64 once a column's character payload
# passes INT32_MAX bytes, which on sf1k happens to five columns -- and they are the five largest
# offset buffers there is, 45% of all offset bytes. The width is recoverable from the measurement
# itself (offset bytes / rows), so derive it rather than assuming.
STRING_OFFSET_ELEMENT_TYPES = {4: "INT", 8: "LONGLONG"}
STRING_OFFSET_MAPPING_REASON = "offset buffer is {width}-byte, independent of the column type"

# A DECIMAL column has no single answer here: ``GQE_DECIMAL_TYPE`` decides whether GQE stores it
# as FLOAT64 or as DECIMAL64, and the two land in different throughput buckets -- FLOAT64 has no
# case in ``get_optimal_nvcomp_data_type`` and falls through to CHAR, while DECIMAL64 is mapped to
# LONGLONG. Their bit patterns are nothing alike either: a fixed-point DECIMAL64 is a small integer
# with leading zeros that bitpacking eats, a FLOAT64 spreads an exponent across a 52-bit mantissa.
# So both are extracted and measured, and the manifest records which ``decimal_type`` each dataset
# has to be run with. Measuring one and letting it stand for the other would fill a bucket with
# numbers from data the engine never puts there.
#
# suffix, arrow cast (None keeps the source decimal), nvcomp physical type, why it lands there
DECIMAL_REPRESENTATIONS = (
    ("double", "float64", "CHAR", "FLOAT64 has no case in get_optimal_nvcomp_data_type"),
    ("decimal", None, "LONGLONG", "DECIMAL64 maps to NVCOMP_TYPE_LONGLONG"),
)

# TPC-H schema. sql_type is what goes into the generated single-column DDL; nvcomp_physical_type
# records how GQE will actually hand the buffer to nvCOMP, which is what the throughput tables are
# keyed on.
TABLES: dict[str, dict[str, tuple[str, str, str]]] = {
    "customer": {
        "c_custkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "c_name": ("VARCHAR", "CHAR", STRING),
        "c_address": ("VARCHAR", "CHAR", STRING),
        "c_nationkey": ("INT", "INT", FIXED_WIDTH),
        "c_phone": ("VARCHAR", "CHAR", STRING),
        "c_acctbal": ("DECIMAL", "", FIXED_WIDTH),
        "c_mktsegment": ("VARCHAR", "CHAR", STRING),
        "c_comment": ("VARCHAR", "CHAR", STRING),
    },
    "lineitem": {
        "l_orderkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "l_partkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "l_suppkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "l_linenumber": ("INT", "INT", FIXED_WIDTH),
        "l_quantity": ("DECIMAL", "", FIXED_WIDTH),
        "l_extendedprice": ("DECIMAL", "", FIXED_WIDTH),
        "l_discount": ("DECIMAL", "", FIXED_WIDTH),
        "l_tax": ("DECIMAL", "", FIXED_WIDTH),
        "l_returnflag": ("VARCHAR", "CHAR", STRING),
        "l_linestatus": ("VARCHAR", "CHAR", STRING),
        "l_shipdate": ("INT", "INT", FIXED_WIDTH),  # date32
        "l_commitdate": ("INT", "INT", FIXED_WIDTH),
        "l_receiptdate": ("INT", "INT", FIXED_WIDTH),
        "l_shipinstruct": ("VARCHAR", "CHAR", STRING),
        "l_shipmode": ("VARCHAR", "CHAR", STRING),
        "l_comment": ("VARCHAR", "CHAR", STRING),
    },
    "nation": {
        "n_nationkey": ("INT", "INT", FIXED_WIDTH),
        "n_name": ("VARCHAR", "CHAR", STRING),
        "n_regionkey": ("INT", "INT", FIXED_WIDTH),
        "n_comment": ("VARCHAR", "CHAR", STRING),
    },
    "orders": {
        "o_orderkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "o_custkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "o_orderstatus": ("VARCHAR", "CHAR", STRING),
        "o_totalprice": ("DECIMAL", "", FIXED_WIDTH),
        "o_orderdate": ("INT", "INT", FIXED_WIDTH),  # date32
        "o_orderpriority": ("VARCHAR", "CHAR", STRING),
        "o_clerk": ("VARCHAR", "CHAR", STRING),
        "o_shippriority": ("INT", "INT", FIXED_WIDTH),
        "o_comment": ("VARCHAR", "CHAR", STRING),
    },
    "part": {
        "p_partkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "p_name": ("VARCHAR", "CHAR", STRING),
        "p_mfgr": ("VARCHAR", "CHAR", STRING),
        "p_brand": ("VARCHAR", "CHAR", STRING),
        "p_type": ("VARCHAR", "CHAR", STRING),
        "p_size": ("INT", "INT", FIXED_WIDTH),
        "p_container": ("VARCHAR", "CHAR", STRING),
        "p_retailprice": ("DECIMAL", "", FIXED_WIDTH),
        "p_comment": ("VARCHAR", "CHAR", STRING),
    },
    "partsupp": {
        "ps_partkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "ps_suppkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "ps_availqty": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "ps_supplycost": ("DECIMAL", "", FIXED_WIDTH),
        "ps_comment": ("VARCHAR", "CHAR", STRING),
    },
    "region": {
        "r_regionkey": ("INT", "INT", FIXED_WIDTH),
        "r_name": ("VARCHAR", "CHAR", STRING),
        "r_comment": ("VARCHAR", "CHAR", STRING),
    },
    "supplier": {
        "s_suppkey": ("BIGINT", "LONGLONG", FIXED_WIDTH),
        "s_name": ("VARCHAR", "CHAR", STRING),
        "s_address": ("VARCHAR", "CHAR", STRING),
        "s_nationkey": ("INT", "INT", FIXED_WIDTH),
        "s_phone": ("VARCHAR", "CHAR", STRING),
        "s_acctbal": ("DECIMAL", "", FIXED_WIDTH),
        "s_comment": ("VARCHAR", "CHAR", STRING),
    },
}

MANIFEST_FIELDS = [
    "table_name",
    "column",
    "sql_type",
    # exactly the nvCOMP enum the engine will use: CHAR, INT or LONGLONG, nothing else. Consumers
    # group by this, so a value that is not an enumerator (the old "CHAR-fallback") shows up as an
    # extra bucket that the engine does not have.
    "nvcomp_physical_type",
    # why the column lands in that bucket, for the cases where it is not obvious from the SQL type
    "mapping_reason",
    # the GQE_DECIMAL_TYPE this dataset must be run with; empty when the column is not a DECIMAL
    "decimal_type",
    "rows",
    "logical_bytes",
    "parquet_path",
    "source_table",
    "column_kind",
]


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Read and validate the extractor manifest."""
    if not path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"manifest is empty: {path}")

    required = {"table_name", "sql_type"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")

    seen: set[str] = set()
    for row in rows:
        name = row["table_name"]
        if not _IDENTIFIER.fullmatch(name):
            raise ValueError(f"unsafe generated table name in manifest: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate table name in manifest: {name}")
        seen.add(name)
    return rows


def extract_table(
    table_dir: Path,
    table_name: str,
    columns: dict[str, tuple[str, str, str]],
    output_dir: Path,
) -> list[dict]:
    files = sorted(table_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {table_dir}")

    # Sample across the file range rather than taking the first N. lineitem/orders are clustered
    # by month, so consecutive files share a value distribution; a strided sample is closer to the
    # whole-table distribution at a fraction of the read cost.
    step = max(1, len(files) // FILES_PER_TABLE)
    sample_files = files[::step][:FILES_PER_TABLE]
    logger.info("%s: sampling %d of %d files", table_name, len(sample_files), len(files))

    rows: list[dict] = []
    for col_name, (sql_type, physical, kind) in columns.items():
        # Keep the chunks as read. Combining them into one array would overflow the 32-bit offsets
        # of a string column once a file holds more than 2 GiB of characters, and would copy it.
        chunks = []
        for f in sample_files:
            arr = pq.read_table(f, columns=[col_name]).column(0)
            if pa.types.is_date32(arr.type):
                arr = pc.cast(arr, pa.int32())
            chunks.extend(arr.chunks)
        combined = pa.chunked_array(chunks, type=arr.type)

        # A DECIMAL source column becomes one dataset per storage representation; everything else
        # becomes exactly one.
        if pa.types.is_decimal(combined.type):
            variants = DECIMAL_REPRESENTATIONS
        else:
            variants = [("", None, physical, "")]

        for suffix, cast_to, phys, reason in variants:
            values = pc.cast(combined, pa.float64()) if cast_to == "float64" else combined
            out_table = pa.table({"col": values})
            out_name = f"tpch_{table_name}_{col_name}" + (f"_{suffix}" if suffix else "")
            out_path = output_dir / out_name / f"{out_name}.parquet"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                out_table,
                out_path,
                compression="NONE",
                use_dictionary=False,
                write_statistics=False,
            )
            rows.append(
                {
                    "table_name": out_name,
                    "column": col_name,
                    "sql_type": sql_type,
                    "nvcomp_physical_type": phys,
                    "mapping_reason": reason,
                    "decimal_type": suffix,
                    "rows": out_table.num_rows,
                    "logical_bytes": out_table.nbytes,
                    "parquet_path": str(out_path),
                    "source_table": table_name,
                    "column_kind": kind,
                }
            )
            label = f"{col_name} [{suffix}]" if suffix else col_name
            logger.info(
                "  %-28s %-12s %12d rows  %7.2f GiB",
                label,
                kind,
                out_table.num_rows,
                out_table.nbytes / (1 << 30),
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize TPC-H columns as single-column parquet benchmark inputs.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="TPC-H root containing one subdirectory per table (lineitem/, orders/, ...)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    add_log_level_argument(parser)
    args = parser.parse_args()
    configure_logging(args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for table_name in TABLES:
        rows.extend(
            extract_table(
                args.dataset_dir / table_name,
                table_name,
                TABLES[table_name],
                args.output_dir,
            )
        )

    manifest = args.output_dir / "dataset_manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    n_str = sum(1 for r in rows if r["column_kind"] == STRING)
    logger.info(
        "wrote manifest for %d columns (%d fixed-width, %d string) across %d tables to %s",
        len(rows),
        len(rows) - n_str,
        n_str,
        len(TABLES),
        manifest,
    )


if __name__ == "__main__":
    main()
