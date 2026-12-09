# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Select available CPUs for generation, formatting and clustering."""

import os

from pyhwloc import from_this_system
from pyhwloc.bitmap import Bitmap


def available_cpus() -> list[int]:
    """Return the allowed Linux logical CPU IDs in numeric order."""
    return sorted(os.sched_getaffinity(0))


def physical_core_count(cpus: list[int]) -> int:
    """Count physical cores intersecting the allowed logical CPUs."""
    with from_this_system(load=True) as topology:
        topology.restrict(Bitmap.from_pyseq(cpus), flags=0)
        return topology.n_cores()
