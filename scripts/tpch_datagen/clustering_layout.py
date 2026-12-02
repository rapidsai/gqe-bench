# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Data contracts shared by clustering methods and their executor."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    """Method SQL and writer settings; resource policy belongs to the runner."""

    membership_query: str
    partition_columns: tuple[str, ...]
    projection: str
    order_by: str
    parameters: dict[str, object] = field(default_factory=dict)
    row_group_size: int | None = None


@dataclass(frozen=True)
class Partition:
    path: Path
    filename: str
