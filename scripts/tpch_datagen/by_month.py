# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Month membership and orderkey-sorted output layout."""

from pathlib import Path

from .clustering_layout import Layout, Partition


def prepare_table(table, date_column, key_column, inputs, options) -> Layout:
    return Layout(
        membership_query=f"""SELECT *, year({date_column}) AS _year,
            month({date_column}) AS _month
            FROM read_parquet($source, hive_partitioning=false)""",
        partition_columns=("_year", "_month"),
        projection="*",
        order_by=key_column,
        row_group_size=options.rows_per_row_group,
    )


def get_months(staging: Path) -> list[tuple[int, int, Path]]:
    return sorted(
        (int(path.parent.name.split("=")[1]), int(path.name.split("=")[1]), path)
        for path in staging.glob("_year=*/_month=*")
    )


def get_partitions(staging: Path, table: str, options) -> list[Partition]:
    return [
        Partition(path, f"{table}__{year}-{month:02}.snappy.parquet")
        for year, month, path in get_months(staging)
    ]
