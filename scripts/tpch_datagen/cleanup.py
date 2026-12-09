# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

"""Delete discarded inputs in one background worker, draining before exit."""

import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


class BackgroundCleanup:
    def __init__(self, cpus: list[int] | None = None):
        # A lazily started worker must not inherit a query caller's single CPU.
        def bind():
            if cpus is not None:
                os.sched_setaffinity(0, cpus)

        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="tpch-cleanup", initializer=bind
        )
        self.pending = []

    def __enter__(self):
        return self

    def submit(self, path: Path) -> None:
        self.pending.append((path, self.executor.submit(remove_path, path)))

    def __exit__(self, exc_type, exc_value, traceback):
        started = time.monotonic()
        self.executor.shutdown(wait=True)
        errors = []
        for path, future in self.pending:
            try:
                future.result()
            except Exception as error:
                logging.error("Background deletion failed for %s: %s", path, error)
                errors.append(error)
        logging.info("Background cleanup exit wait: %.3fs", time.monotonic() - started)
        if errors and exc_type is None:
            raise errors[0]
