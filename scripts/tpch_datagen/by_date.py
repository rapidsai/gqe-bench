# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Date-ranked logical groups and files sized by row count."""

from pathlib import Path

from .clustering_layout import Layout, Partition

DEFAULT_ROWS_PER_ROW_GROUP = 10_000_000


def prepare_table(table, date_column, key_column, inputs, options) -> Layout:
    rows_per_group = options.rows_per_row_group
    # Fill files in date order, then form logical groups within each file.
    membership = f"""SELECT * EXCLUDE (_row_id),
                   _row_id // $chunk_rows AS _file_id,
                   (_row_id % $chunk_rows) // $rows_per_group AS row_group_id
        FROM (
            SELECT row_number() OVER (ORDER BY {date_column}, {key_column}) - 1 AS _row_id,
                   *
            FROM read_parquet($source, hive_partitioning=false)
        ) ranked"""
    return Layout(
        membership_query=membership,
        parameters={"rows_per_group": rows_per_group, "chunk_rows": options.chunk_size},
        partition_columns=("_file_id",),
        projection="* EXCLUDE (row_group_id)",
        order_by=f"row_group_id, {key_column}",
        row_group_size=rows_per_group,
    )


def get_partitions(staging: Path, table: str, options) -> list[Partition]:
    paths = sorted(
        (int(path.name.split("=")[1]), path) for path in staging.glob("_file_id=*") if path.is_dir()
    )
    width = len(str(paths[-1][0])) if paths else 1
    return [
        Partition(path, f"{table}__row_group_{file_id:0{width}d}.snappy.parquet")
        for file_id, path in paths
    ]
