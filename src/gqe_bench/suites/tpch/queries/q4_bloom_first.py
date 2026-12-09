# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gqe_bench.physical_plan.expression import (
    ColumnReference as CR,
)
from gqe_bench.physical_plan.expression import (
    DateLiteral,
)
from gqe_bench.physical_plan.relation import Relation
from gqe_bench.schema import QEP_TASKGRAPH_EXECUTION_BACKEND
from gqe_bench.suites.tpch.table_schema import TpchTableSchema


def build_plan(
    schema: TpchTableSchema,
    scale_factor: float = 1.0,
    execution_backend: str = QEP_TASKGRAPH_EXECUTION_BACKEND,
) -> Relation:
    """Build `q4.py`'s plan with a Bloom filter of the orders keys ahead of the lineitem predicate.

    The predicate (`l_commitdate < l_receiptdate`) keeps about 63% of `lineitem`,
    while the filter keeps about 5% at 64 MiB. Here the filter tests every
    `lineitem` row first, and the predicate then sees only its survivors. The
    predicate evaluates fewer rows only where those survivors are compacted
    first, which early materialization (`use_late_materialization` off) does.

    QEP only, as the legacy backend cannot execute a Bloom filter relation.
    """
    orders = schema.read(
        "orders",
        ["o_orderkey", "o_orderdate", "o_orderpriority"],
        (CR(4) >= DateLiteral("1993-07-01")) & (CR(4) < DateLiteral("1993-10-01")),
    )
    # `orders` has columns ["o_orderkey", "o_orderpriority"]. It is the same object the Bloom
    # filter and the semi join build on, so its scan is emitted once and feeds both builds.
    orders = orders.filter(
        (CR(1) >= DateLiteral("1993-07-01")) & (CR(1) < DateLiteral("1993-10-01")),
        [0, 2],
    )

    # `lineitem` has columns ["l_orderkey", "l_commitdate", "l_receiptdate"]
    lineitem = schema.read(
        "lineitem",
        ["l_orderkey", "l_commitdate", "l_receiptdate"],
        (CR(11) < CR(12)),
    )
    lineitem = lineitem.bloom_filter(orders, probe_key_indices=[0], build_key_indices=[0])

    # l_commitdate < l_receiptdate
    # After this operation, `lineitem` has column ["l_orderkey"]
    lineitem = lineitem.filter(CR(1) < CR(2), [0])

    # exists (select * from lineitem where l_orderkey = o_orderkey)
    # After this operation, `orders` has column ["o_orderpriority"]
    orders = orders.broadcast_join(lineitem, CR(0) == CR(2), [1], "left_semi", True)

    orders = orders.aggregate([CR(0)], [("count_all", CR(0))], perfect_hashing=False)

    return orders.sort([(CR(0), "ascending", "before")])
