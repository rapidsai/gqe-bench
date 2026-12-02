# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for record_storage_stats against a database built from the real DDL."""

import importlib.resources
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from gqe_bench.recording import (
    _GQE_EXTENSION_DDL,
    DataDimensions,
    _GqeConnection,
    record_storage_stats,
)


@pytest.fixture
def edb(tmp_path: Path) -> Iterator[_GqeConnection]:
    """A _GqeConnection on a database built from the real DDL."""
    base_ddl = (
        importlib.resources.files("database_benchmarking_tools.sql")
        .joinpath("create_experiment_db.sql")
        .read_text(encoding="utf-8")
    )
    conn = _GqeConnection(str(tmp_path / "test.db3"), "testhost")
    conn._cursor.executescript(base_ddl)
    conn._cursor.executescript(_GQE_EXTENSION_DDL)
    conn._cursor.execute("INSERT INTO query_info (q_id, q_name) VALUES (1, 'Q1')")
    conn.commit()
    yield conn


def _unit(column: str, part: str, row_group: int, fmt: str, backend: str, compressed: int) -> dict:
    return {
        "table_name": "lineitem",
        "column_name": column,
        "part": part,
        "row_group": row_group,
        "element_type": "INT32",
        "format": fmt,
        "backend": backend,
        "uncompressed_size": 400,
        "compressed_size": compressed,
    }


def _record(edb: _GqeConnection, no_candidates: bool = False) -> int:
    table_stats = pd.DataFrame(
        [
            {"table_name": "lineitem", "num_rows": 100, "num_row_groups": 2, "num_columns": 2},
            {"table_name": "empty", "num_rows": 0, "num_row_groups": 0, "num_columns": 1},
        ]
    )
    unit_stats = pd.DataFrame(
        [
            _unit("l_orderkey", "value", 0, "ans", "sm", 100),
            _unit("l_orderkey", "value", 1, "lz4", "de", 200),
            _unit("l_comment", "chars", 0, "none", "none", 400),
        ]
    )
    key = {"table_name": "lineitem", "column_name": "l_orderkey", "part": "value"}
    candidate_stats = pd.DataFrame(
        [
            {**key, "row_group": 0, "format": "ans", "backend": "sm", "compressed_size": 100},
            {**key, "row_group": 0, "format": "lz4", "backend": "sm", "compressed_size": 200},
            {**key, "row_group": 1, "format": "lz4", "backend": "de", "compressed_size": 200},
        ]
    )
    if no_candidates:
        # An empty result arrives from the engine without any columns.
        candidate_stats = pd.DataFrame()
    return record_storage_stats(
        edb, DataDimensions(1, 1), 1, table_stats, unit_stats, candidate_stats
    )


def _rows(cursor: sqlite3.Cursor, sql: str) -> list[tuple]:
    cursor.execute(sql)
    return cursor.fetchall()


def test_units_and_candidates_are_recorded(edb: _GqeConnection) -> None:
    """Every unit of a table with row groups is a row, with its candidates under it."""
    assert _record(edb) == 3
    cursor = edb._cursor
    assert _rows(cursor, "SELECT ts_table_name FROM gqe_table_stats") == [("lineitem",)]
    assert _rows(
        cursor,
        "SELECT us_column_name, us_row_group, us_format, us_backend, uc_format, uc_backend,"
        " uc_compressed_bytes FROM gqe_unit_candidate_stats"
        " JOIN gqe_unit_stats ON uc_unit_stats_id = us_id ORDER BY us_row_group, uc_format",
    ) == [
        ("l_orderkey", 0, "ans", "sm", "ans", "sm", 100),
        ("l_orderkey", 0, "ans", "sm", "lz4", "sm", 200),
        ("l_orderkey", 1, "lz4", "de", "lz4", "de", 200),
    ]


def test_unit_without_candidates_is_recorded(edb: _GqeConnection) -> None:
    """A plan replay has no candidates; its units are still recorded."""
    assert _record(edb, no_candidates=True) == 3
    assert _rows(edb._cursor, "SELECT COUNT(*) FROM gqe_unit_candidate_stats") == [(0,)]


def test_column_stats_sum_the_units_of_a_column_part(edb: _GqeConnection) -> None:
    """gqe_column_stats sums the row groups of a part and counts those stored compressed."""
    _record(edb)
    assert _rows(
        edb._cursor,
        "SELECT cs_column_name, cs_column_part, cs_compressed_bytes, cs_uncompressed_bytes,"
        " cs_slices, cs_compressed_slices FROM gqe_column_stats ORDER BY cs_column_name",
    ) == [("l_comment", "chars", 400, 400, 1, 0), ("l_orderkey", "value", 300, 800, 2, 2)]


def test_stored_formats_are_a_distribution(edb: _GqeConnection) -> None:
    """A column whose units won in different formats reports one row per format and backend."""
    _record(edb)
    assert _rows(
        edb._cursor,
        "SELECT us_format, us_backend, units, compressed_bytes FROM gqe_unit_formats_per_column"
        " WHERE us_column_name = 'l_orderkey' ORDER BY us_format",
    ) == [("ans", "sm", 1, 100), ("lz4", "de", 1, 200)]
    assert _rows(
        edb._cursor,
        "SELECT us_format, units FROM gqe_unit_formats_per_table ORDER BY us_format",
    ) == [("ans", 1), ("lz4", 1), ("none", 1)]
    assert _rows(
        edb._cursor,
        "SELECT uc_format, uc_backend, candidates, compressed_bytes"
        " FROM gqe_unit_candidates_per_table ORDER BY uc_format, uc_backend",
    ) == [("ans", "sm", 1, 100), ("lz4", "de", 1, 200), ("lz4", "sm", 1, 200)]
