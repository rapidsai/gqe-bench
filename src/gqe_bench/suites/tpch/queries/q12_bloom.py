# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gqe_bench.physical_plan.relation import Relation
from gqe_bench.schema import QEP_TASKGRAPH_EXECUTION_BACKEND
from gqe_bench.suites.tpch.queries import q12
from gqe_bench.suites.tpch.table_schema import TpchTableSchema


def build_plan(
    schema: TpchTableSchema,
    scale_factor: float = 1.0,
    execution_backend: str = QEP_TASKGRAPH_EXECUTION_BACKEND,
) -> Relation:
    """Build TPC-H Q12 with Bloom filter relations on its joins. See `q12.build_plan`.

    QEP only, as the legacy backend cannot execute a Bloom filter relation.
    """
    return q12.build_plan(schema, scale_factor, execution_backend, bloom_filters=True)
