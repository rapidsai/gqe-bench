#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

"""
Tests for the benchmark suite system.

Usage:
    pytest gqe_bench/tests/test_suites.py -v
"""

import sqlite3
from pathlib import Path

import pytest

from gqe_bench.query_source import QuerySource
from gqe_bench.suites import get_suite
from gqe_bench.suites.base import NoBuiltInDDL, Suite
from gqe_bench.suites.tpcds import TpcdsSuite
from gqe_bench.suites.tpch import TpchSuite


class TestSuiteRegistry:
    """Tests for suite registration and lookup."""

    def test_tpch_registered(self) -> None:
        assert get_suite(TpchSuite.NAME) is TpchSuite

    def test_tpcds_registered(self) -> None:
        assert get_suite(TpcdsSuite.NAME) is TpcdsSuite

    def test_unknown_falls_back(self) -> None:
        assert get_suite("unknown") is Suite


class TestTpchSuite:
    """Tests for the TPC-H suite."""

    def test_sql_queries_count(self) -> None:
        assert len(get_suite(TpchSuite.NAME).available_queries(QuerySource.SQL, None)) == 22

    def test_handcoded_queries_count(self) -> None:
        assert len(get_suite(TpchSuite.NAME).available_queries(QuerySource.HANDCODED, None)) == 31

    def test_query_filter(self) -> None:
        qs = get_suite(TpchSuite.NAME).available_queries(QuerySource.SQL, ["1", "5", "10"])
        assert qs == ["1", "5", "10"]

    def test_tables(self) -> None:
        tables = get_suite(TpchSuite.NAME).tables(Path("/ds"))
        assert len(tables) == 8
        assert tables[0] == ("customer", Path("/ds/customer"))

    def test_schema_default_emits_builtin_ddl(self) -> None:
        ddl = get_suite(TpchSuite.NAME).schema(None)
        assert "CREATE TABLE lineitem" in ddl
        assert "l_returnflag CHAR(1) NOT NULL" in ddl  # one-byte char column
        assert "TINYINT" not in ddl
        assert "BIGINT" in ddl  # default identifier_type

    def test_schema_override_returns_normalized_file_content(self, tmp_path: Path) -> None:
        custom = tmp_path / "custom.sql"
        custom.write_text("CREATE TABLE t (id INT);")
        assert get_suite(TpchSuite.NAME).schema(custom) == "CREATE TABLE t (\n  id INT\n);\n"

    def test_to_ddl_round_trip(self) -> None:
        suite = get_suite(TpchSuite.NAME)
        ddl = suite.to_ddl()
        props = suite.read_dataset_properties(ddl)
        assert props["char_type"] == "char"
        assert props["identifier_type"] == "int64"
        assert props["not_null"] is False

    def test_to_ddl_emits_primary_keys(self) -> None:
        ddl = get_suite(TpchSuite.NAME).to_ddl()
        expected_pks = {
            "part": "p_partkey",
            "supplier": "s_suppkey",
            "customer": "c_custkey",
            "orders": "o_orderkey",
            "nation": "n_nationkey",
            "region": "r_regionkey",
        }
        for col in expected_pks.values():
            assert f"PRIMARY KEY ({col})" in ddl, f"missing PRIMARY KEY ({col})"

        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(ddl)
            for table, pk_col in expected_pks.items():
                rows = list(conn.execute(f"PRAGMA table_info({table})"))
                pk_columns = [r[1] for r in rows if r[5] >= 1]
                assert pk_columns == [pk_col], f"{table}: expected PK [{pk_col}], got {pk_columns}"
            for non_pk_table in ("partsupp", "lineitem"):
                rows = list(conn.execute(f"PRAGMA table_info({non_pk_table})"))
                pk_columns = [r[1] for r in rows if r[5] >= 1]
                assert pk_columns == [], f"{non_pk_table}: expected no PK, got {pk_columns}"
        finally:
            conn.close()

    def test_read_dataset_properties_char_type_char1(self) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_returnflag CHAR(1) NOT NULL, l_linestatus CHARACTER(1) NOT NULL);"
            " CREATE TABLE orders (o_orderstatus CHAR(1) NOT NULL);"
        )
        props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["char_type"] == "char"

    def test_read_dataset_properties_char_type_char_other_length(self) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_returnflag CHAR(2) NOT NULL, l_linestatus CHAR(2) NOT NULL);"
            " CREATE TABLE orders (o_orderstatus CHAR(2) NOT NULL);"
        )
        props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["char_type"] == "text"

    def test_read_dataset_properties_char_type_varchar(self) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_returnflag VARCHAR NOT NULL, l_linestatus VARCHAR NOT NULL);"
            " CREATE TABLE orders (o_orderstatus VARCHAR NOT NULL);"
        )
        props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["char_type"] == "text"

    def test_read_dataset_properties_char_type_mixed_warns(self, caplog) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_returnflag CHAR(1) NOT NULL, l_linestatus VARCHAR NOT NULL);"
            " CREATE TABLE orders (o_orderstatus CHAR(1) NOT NULL);"
        )
        with caplog.at_level("WARNING"):
            props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["char_type"] == "text"
        assert any("Mixed" in rec.message for rec in caplog.records)

    def test_read_dataset_properties_identifier_type_int32(self) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_orderkey INTEGER NOT NULL, l_returnflag CHAR(1) NOT NULL,"
            " l_linestatus CHAR(1) NOT NULL);"
            " CREATE TABLE orders (o_orderstatus CHAR(1) NOT NULL);"
        )
        props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["identifier_type"] == "int32"

    def test_read_dataset_properties_identifier_type_int64(self) -> None:
        ddl = (
            "CREATE TABLE lineitem (l_orderkey BIGINT NOT NULL, l_returnflag CHAR(1) NOT NULL,"
            " l_linestatus CHAR(1) NOT NULL);"
            " CREATE TABLE orders (o_orderstatus CHAR(1) NOT NULL);"
        )
        props = get_suite(TpchSuite.NAME).read_dataset_properties(ddl)
        assert props["identifier_type"] == "int64"

    def test_query_sql_tpch(self) -> None:
        suite = get_suite(TpchSuite.NAME)
        for i in range(1, 23):
            sql = suite.query_sql(str(i))
            assert "SELECT" in sql.upper(), f"Q{i} missing SELECT"

    def test_solution_file_variant_mapping(self) -> None:
        suite = get_suite(TpchSuite.NAME)
        assert suite.solution_file("Q3_fused_filter", Path("/sol")) == Path("/sol/q3.parquet")
        assert suite.solution_file("10_fused_filter", Path("/sol")) == Path("/sol/q10.parquet")
        assert suite.solution_file("Q1", Path("/sol")) == Path("/sol/q1.parquet")

    def test_solution_file_none_without_dir(self) -> None:
        assert get_suite(TpchSuite.NAME).solution_file("Q1", None) is None

    def test_query_file_with_sql_dir(self) -> None:
        assert get_suite(TpchSuite.NAME).query_file("3", Path("/sql")) == Path("/sql/q3.sql")

    def test_query_file_without_sql_dir_returns_none(self) -> None:
        assert get_suite(TpchSuite.NAME).query_file("3", None) is None

    def test_base_query_name_maps_variants(self) -> None:
        suite = get_suite(TpchSuite.NAME)
        assert suite.base_query_name("2_fused_filter") == "2"
        assert suite.base_query_name("q10_fused_filter") == "10"
        assert suite.base_query_name("3") == "3"


class TestTpcdsSuite:
    """Tests for the TPC-DS suite."""

    def test_sql_queries_count(self) -> None:
        assert len(get_suite(TpcdsSuite.NAME).available_queries(QuerySource.SQL, None)) == 103

    def test_handcoded_queries_raise(self) -> None:
        with pytest.raises(ValueError, match="Unsupported query source"):
            get_suite(TpcdsSuite.NAME).available_queries(QuerySource.HANDCODED, None)

    def test_query_filter(self) -> None:
        qs = get_suite(TpcdsSuite.NAME).available_queries(QuerySource.SQL, ["1", "5", "10"])
        assert qs == ["1", "5", "10"]

    def test_tables(self) -> None:
        tables = get_suite(TpcdsSuite.NAME).tables(Path("/ds"))
        assert len(tables) == 24
        assert tables[0] == ("call_center", Path("/ds/call_center"))

    def test_schema_default_emits_builtin_ddl(self) -> None:
        ddl = get_suite(TpcdsSuite.NAME).schema(None)
        assert "CREATE TABLE store_sales" in ddl
        assert "BIGINT" in ddl

    def test_to_ddl_emits_primary_keys(self) -> None:
        ddl = get_suite(TpcdsSuite.NAME).to_ddl()
        expected_pks = {
            "call_center": "cc_call_center_sk",
            "catalog_page": "cp_catalog_page_sk",
            "customer": "c_customer_sk",
            "customer_address": "ca_address_sk",
            "customer_demographics": "cd_demo_sk",
            "date_dim": "d_date_sk",
            "household_demographics": "hd_demo_sk",
            "income_band": "ib_income_band_sk",
            "item": "i_item_sk",
            "promotion": "p_promo_sk",
            "reason": "r_reason_sk",
            "ship_mode": "sm_ship_mode_sk",
            "store": "s_store_sk",
            "time_dim": "t_time_sk",
            "warehouse": "w_warehouse_sk",
            "web_page": "wp_web_page_sk",
            "web_site": "web_site_sk",
        }
        for col in expected_pks.values():
            assert f"PRIMARY KEY ({col})" in ddl, f"missing PRIMARY KEY ({col})"

        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(ddl)
            for table, pk_col in expected_pks.items():
                rows = list(conn.execute(f"PRAGMA table_info({table})"))
                pk_columns = [r[1] for r in rows if r[5] >= 1]
                assert pk_columns == [pk_col], f"{table}: expected PK [{pk_col}], got {pk_columns}"
            for non_pk_table in (
                "catalog_returns",
                "catalog_sales",
                "inventory",
                "store_returns",
                "store_sales",
                "web_returns",
                "web_sales",
            ):
                rows = list(conn.execute(f"PRAGMA table_info({non_pk_table})"))
                pk_columns = [r[1] for r in rows if r[5] >= 1]
                assert pk_columns == [], f"{non_pk_table}: expected no PK, got {pk_columns}"
        finally:
            conn.close()

    def test_query_sql_tpcds(self) -> None:
        suite = get_suite(TpcdsSuite.NAME)
        for name in suite.available_queries(QuerySource.SQL, None):
            sql = suite.query_sql(name)
            assert "SELECT" in sql.upper(), f"Q{name} missing SELECT"

    def test_solution_file_mapping(self) -> None:
        suite = get_suite(TpcdsSuite.NAME)
        assert suite.solution_file("14a", Path("/sol")) == Path("/sol/q14a.parquet")
        assert suite.solution_file("3", Path("/sol")) == Path("/sol/q3.parquet")

    def test_query_file_with_sql_dir(self) -> None:
        assert get_suite(TpcdsSuite.NAME).query_file("3", Path("/sql")) == Path("/sql/q3.sql")

    def test_expand_query_names_splits_templates(self) -> None:
        suite = get_suite(TpcdsSuite.NAME)
        assert suite.expand_query_names(["14", "1", "23b"]) == ["14a", "14b", "1", "23b"]


class TestBaseSuite:
    """Tests for the base Suite fallback."""

    def test_unsupported_source_raises(self) -> None:
        with pytest.raises(ValueError):
            get_suite("unknown").available_queries(QuerySource.HANDCODED, None)

    def test_query_sql_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            get_suite("unknown").query_sql("1")

    def test_tables_lists_subdirs(self, tmp_path: Path) -> None:
        (tmp_path / "alpha").mkdir()
        (tmp_path / "beta").mkdir()
        (tmp_path / "file.txt").touch()
        names = [t[0] for t in get_suite("unknown").tables(tmp_path)]
        assert "alpha" in names
        assert "beta" in names
        assert "file.txt" not in names

    def test_schema_no_builtin_raises(self) -> None:
        with pytest.raises(NoBuiltInDDL):
            get_suite("unknown").schema(None)

    def test_schema_override_missing_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            get_suite("unknown").schema(Path("/nonexistent.sql"))

    def test_base_query_name_is_identity(self) -> None:
        assert get_suite("unknown").base_query_name("2_fused_filter") == "2_fused_filter"


class TestNarrowDdl:
    """Tests for narrow_ddl column projection of a CREATE TABLE script."""

    _DDL = (
        "CREATE TABLE t (\n"
        "  a BIGINT NOT NULL,\n"
        "  b VARCHAR NOT NULL,\n"
        "  c INTEGER NOT NULL,\n"
        "  PRIMARY KEY (a)\n"
        ");\n"
    )

    def test_keeps_only_required_columns_in_order_with_types(self) -> None:
        from gqe_bench.suites.base import narrow_ddl

        out = narrow_ddl(self._DDL, {"t": {"a", "c"}})
        assert "a BIGINT NOT NULL" in out
        assert "c INTEGER NOT NULL" in out
        assert "b VARCHAR" not in out
        # Surviving single-column PK is preserved.
        assert "PRIMARY KEY (a)" in out
        # Column order follows the DDL (a before c).
        assert out.index("a BIGINT") < out.index("c INTEGER")

    def test_keeps_pk_column_even_when_not_required(self) -> None:
        from gqe_bench.suites.base import narrow_ddl

        out = narrow_ddl(self._DDL, {"t": {"b", "c"}})
        assert "PRIMARY KEY (a)" in out
        assert "a BIGINT NOT NULL" in out
        assert "b VARCHAR NOT NULL" in out

    def test_table_absent_from_map_keeps_all_columns(self) -> None:
        from gqe_bench.suites.base import narrow_ddl

        out = narrow_ddl(self._DDL, {})
        assert "a BIGINT NOT NULL" in out
        assert "b VARCHAR NOT NULL" in out
        assert "c INTEGER NOT NULL" in out


class TestDecimalTypeSplit:
    """The DDL declares DECIMAL for every run and the engine resolves it; only the
    plan-side types follow the knob. These two assertions are that split."""

    def _schemas(self) -> tuple[object, object]:
        from gqe_bench.suites.tpch.table_schema import TpchTableSchema

        return (
            TpchTableSchema("int64", "double"),
            TpchTableSchema("int64", "decimal"),
        )

    def test_ddl_is_identical_across_representations(self) -> None:
        double_schema, decimal_schema = self._schemas()
        assert double_schema.to_ddl() == decimal_schema.to_ddl()

    def test_ddl_declares_decimal_not_double(self) -> None:
        double_schema, _ = self._schemas()
        ddl = double_schema.to_ddl()
        assert "l_quantity DECIMAL(15,2) NOT NULL" in ddl
        assert "DOUBLE PRECISION" not in ddl

    def test_column_types_follow_the_representation(self) -> None:
        from gqe_bench.physical_plan.expression import DataType, DataTypeId

        double_schema, decimal_schema = self._schemas()
        assert double_schema.column_types("lineitem", ["l_quantity"]) == [
            DataType(DataTypeId.FLOAT64)
        ]
        assert decimal_schema.column_types("lineitem", ["l_quantity"]) == [
            DataType(DataTypeId.DECIMAL64, -2)
        ]

    def test_non_decimal_columns_are_unaffected(self) -> None:
        from gqe_bench.physical_plan.expression import DataType, DataTypeId

        double_schema, decimal_schema = self._schemas()
        for schema in (double_schema, decimal_schema):
            assert schema.column_types("lineitem", ["l_orderkey"]) == [DataType(DataTypeId.INT64)]

    def test_unknown_representation_raises(self) -> None:
        from gqe_bench.suites.tpch.table_schema import TpchTableSchema

        with pytest.raises(ValueError, match="Unknown decimal_type"):
            TpchTableSchema("int64", "fixed")


def _qep_plan(name: str) -> object:
    from gqe_bench.schema import QEP_TASKGRAPH_EXECUTION_BACKEND
    from gqe_bench.suites.tpch.queries.registry import lookup
    from gqe_bench.suites.tpch.table_schema import TpchTableSchema

    return lookup(name)(TpchTableSchema("int64", "double"), 1000.0, QEP_TASKGRAPH_EXECUTION_BACKEND)


def _relations(root: object, kind: type) -> list:
    """Every relation of ``kind`` reachable from ``root``, each shared one once."""
    seen, found, stack = set(), [], [root]
    while stack:
        relation = stack.pop()
        if id(relation) in seen:
            continue
        seen.add(id(relation))
        if isinstance(relation, kind):
            found.append(relation)
        for child in ("input", "left_table", "right_table", "probe_input", "build_input"):
            if hasattr(relation, child):
                stack.append(getattr(relation, child))
    return found


def _scanned_table(relation: object) -> str:
    """The table a chain of filters, projections, Bloom filters and joins' left inputs reads."""
    from gqe_bench.physical_plan.relation import (
        BloomFilterRelation,
        BroadcastJoinRelation,
        ReadRelation,
    )

    while not isinstance(relation, ReadRelation):
        if isinstance(relation, BloomFilterRelation):
            relation = relation.probe_input
        elif isinstance(relation, BroadcastJoinRelation):
            relation = relation.left_table
        else:
            relation = relation.input
    return relation.table


class TestQ4BloomFirst:
    """`4_bloom_first` filters the `lineitem` scan with the orders keys ahead of its predicate."""

    def test_places_one_filter(self) -> None:
        from gqe_bench.physical_plan.relation import BloomFilterRelation

        assert len(_relations(_qep_plan("4_bloom_first"), BloomFilterRelation)) == 1

    def test_filter_sits_between_the_scan_and_the_predicate(self) -> None:
        from gqe_bench.physical_plan.relation import (
            BloomFilterRelation,
            BroadcastJoinRelation,
            FilterRelation,
            ReadRelation,
        )

        join = _qep_plan("4_bloom_first")
        while not isinstance(join, BroadcastJoinRelation):
            join = join.input
        predicate = join.right_table
        assert isinstance(predicate, FilterRelation)
        bloom = predicate.input
        assert isinstance(bloom, BloomFilterRelation)
        assert isinstance(bloom.probe_input, ReadRelation)
        assert bloom.probe_input.table == "lineitem"
        # The filter builds on the very relation the join builds on, so it is scanned once.
        assert bloom.build_input is join.left_table


class TestJoinBloomVariants:
    """The `_bloom` variants reduce each join's probe input by the keys of its build input."""

    @pytest.mark.parametrize(
        "name, scans",
        [
            ("3", []),
            ("3_bloom", ["lineitem", "orders"]),
            ("12", []),
            ("12_bloom", ["orders"]),
            ("21", []),
            ("21_bloom", ["lineitem", "lineitem", "lineitem", "orders", "supplier"]),
        ],
    )
    def test_filters_build_on_their_joins_build_inputs(self, name: str, scans: list[str]) -> None:
        from gqe_bench.physical_plan.relation import BloomFilterRelation, BroadcastJoinRelation

        plan = _qep_plan(name)
        blooms = _relations(plan, BloomFilterRelation)
        assert sorted(_scanned_table(bloom.probe_input) for bloom in blooms) == scans
        joins = _relations(plan, BroadcastJoinRelation)
        inputs = {id(join.left_table) for join in joins} | {id(join.right_table) for join in joins}
        for bloom in blooms:
            # The filter builds on the relation a join builds on, so that side is planned once.
            assert id(bloom.build_input) in inputs
            assert bloom.filter_bytes is None
            assert not bloom.nulls_equal


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
