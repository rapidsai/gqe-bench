# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Benchmark-suite adapter for generated one-column decompression queries."""

from gqe_bench.query_source import QuerySource
from gqe_bench.suites.base import Suite


class DecompressionSuite(Suite):
    """Resolve explicitly named SQL files generated from a column manifest."""

    NAME = "decompression"

    @classmethod
    def available_queries(
        cls, query_source: QuerySource, query_filter: list[str] | None
    ) -> list[str]:
        if query_source != QuerySource.SQL:
            raise ValueError("the decompression suite supports SQL queries only")
        if query_filter is None:
            return []
        if not query_filter:
            raise ValueError("the decompression suite requires an explicit query list")
        return query_filter
