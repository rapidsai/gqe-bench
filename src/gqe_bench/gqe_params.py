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

"""Parameter generation for sweep and pretuned modes."""

import itertools
import logging
import re
from argparse import Namespace
from collections import defaultdict
from functools import cache
from pathlib import Path

from gqe_bench.arguments import get_query_execution_params
from gqe_bench.query_source import QuerySource
from gqe_bench.schema import (
    DATA_INFO_MAPPING,
    NUM_GPUS,
    Q_NAME,
    Q_SOURCE,
    QEP_TASKGRAPH_EXECUTION_BACKEND,
    QUERY_PARAMS_MAPPING,
    SCALE_FACTOR,
    DataInfo,
    DataLoadGroup,
    Query,
    QueryParams,
    query_best_parameters,
)
from gqe_bench.suites import get_suite

logger = logging.getLogger(__name__)

# The GQE policy that binds the shared memory segment to the nodes of shmem_nodes.
_NODE_BOUND_POLICY = "strict_node_bound"


def _warn_shmem_dependencies(args: Namespace) -> None:
    """Warn about a sweep that pairs shmem_nodes with a policy that cannot use it."""
    policies = args.shmem_policy or [DATA_INFO_MAPPING.field_default("shmem_policy")]
    has_nodes = any(args.shmem_nodes or [])
    binds_nodes = _NODE_BOUND_POLICY in policies

    if has_nodes and not binds_nodes:
        logger.warning(
            "shmem_nodes=%s only applies to the %s policy, and GQE rejects it for %s",
            args.shmem_nodes,
            _NODE_BOUND_POLICY,
            policies,
        )
    if binds_nodes and not has_nodes:
        logger.warning("shmem_policy=%s requires shmem_nodes to be set", _NODE_BOUND_POLICY)
    if has_nodes and binds_nodes and len(policies) > 1:
        logger.warning(
            "shmem_nodes=%s is swept with every shmem_policy in %s, and GQE rejects the "
            "combinations with a policy other than %s",
            args.shmem_nodes,
            policies,
            _NODE_BOUND_POLICY,
        )


def _warn_field_dependencies(args: Namespace) -> None:
    """Warn about sweep fields that only take effect with a companion field."""
    _warn_shmem_dependencies(args)

    compression_level = args.compression_level
    use_cpu = args.use_cpu_compression
    default_level = DATA_INFO_MAPPING.field_default("compression_level")

    if (
        compression_level is not None
        and compression_level != [default_level]
        and (use_cpu is None or True not in use_cpu)
    ):
        logger.warning(
            "compression_level=%s has no effect without use_cpu_compression=True",
            compression_level,
        )

    auto_selection = args.auto_compression_selection
    selection_on = auto_selection is not None and True in auto_selection
    for name in (
        "auto_compression_profile",
        "auto_compression_memcpy_bw_gibps",
        "auto_compression_sm_advantage",
    ):
        values = getattr(args, name)
        default = DATA_INFO_MAPPING.field_default(name)
        if values is not None and values != [default] and not selection_on:
            logger.warning(
                "%s=%s has no effect without auto_compression_selection=True", name, values
            )

    plans = args.compression_format_plan_path
    default_plan = DATA_INFO_MAPPING.field_default("compression_format_plan_path")
    if plans is not None and plans != [default_plan] and not selection_on:
        logger.warning(
            "compression_format_plan_path=%s has no effect without "
            "auto_compression_selection=True",
            plans,
        )

    profiles = args.auto_compression_profile
    if selection_on and (profiles is None or "" in profiles):
        logger.warning(
            "auto_compression_selection=True needs auto_compression_profile; the engine rejects "
            "selection without one"
        )

    zone_map = args.zone_map_partition_size
    pruning = args.use_partition_pruning

    if zone_map is not None and (pruning is None or True not in pruning):
        logger.warning(
            "zone_map_partition_size=%s has no effect without use_partition_pruning=True",
            zone_map,
        )
    if pruning is not None and True in pruning and zone_map is None:
        logger.warning(
            "use_partition_pruning=True requires zone_map_partition_size to be set",
        )

    compile_time_pruning = args.use_compile_time_pruning
    pruning_disabled = pruning is None or True not in pruning

    if compile_time_pruning is not None and True in compile_time_pruning and pruning_disabled:
        logger.warning(
            "use_compile_time_pruning=True has no effect without use_partition_pruning=True",
        )


def _prune(query: Query, qp: QueryParams, di: DataInfo, *, num_gpus: int = 1) -> bool:
    """Return True if this (Query, QueryParams) combination should be skipped."""
    if num_gpus > 1 and qp.execution_backend == QEP_TASKGRAPH_EXECUTION_BACKEND:
        logger.warning("Skipping qep_task_graph because it does not support multiple GPUs")
        return True
    if qp.read_use_zero_copy and qp.num_partitions != di.num_row_groups:
        return True
    if qp.read_use_zero_copy and di.storage_device_kind == "parquet_file":
        return True
    # Automatic selection stores compressed columns even when no format is configured, so it
    # excludes the same execution parameters a configured format does.
    stores_compressed = di.compression_format != "none" or di.auto_compression_selection
    if qp.read_use_zero_copy and stores_compressed:
        return True
    if qp.num_workers > qp.num_partitions:
        return True
    if stores_compressed and qp.use_overlap_mtx:
        return True
    # Perfect hash doesn't support hash map cache; one must be on, other off (gqe#161)
    # Performance is extremely bad with neither enabled
    if qp.join_use_perfect_hash == qp.join_use_hash_map_cache:
        return True
    # Perfect hash unsupported in SQL pipeline; handcoded sets it per-operator (gqe#161)
    if query.source == QuerySource.SQL and (
        qp.join_use_perfect_hash or qp.aggregation_use_perfect_hash
    ):
        return True
    # Large SF + few partitions hits cuDF type limits; Q11/Q20 exempt (gqe#221)
    if di.scale_factor > 500 and qp.num_partitions < 4:
        base_num = re.match(r"q?(\d+)", query.name)
        if base_num and int(base_num.group(1)) not in (11, 20):
            return True
    # scatter_aggregate has no fixed-point output path, so perfect-hash
    # aggregation throws on decimal columns. Drop the combination until the
    # engine supports it.
    if di.decimal_type == "decimal" and qp.aggregation_use_perfect_hash:
        return True
    return False


def generate_sweep_groups(args: Namespace, schema_ddl: str) -> list[DataLoadGroup]:
    """Generate DataLoadGroups from sweep config via Cartesian product."""
    _warn_field_dependencies(args)
    suite = get_suite(args.suite_name)
    # Reuse immutable payload bytes for identical resolver inputs within this sweep.
    resolve_content = cache(suite.resolve_content)

    # Validate query sources before parsing the DDL — keeps the failure mode
    # of an unsupported suite/source combination as ValueError, not whatever
    # downstream parse error the DDL might raise.
    query_sources = args.query_source
    for qs in query_sources:
        try:
            suite.available_queries(qs, None)
        except (ValueError, NotImplementedError):
            raise ValueError(f"Suite '{args.suite_name}' does not support query source '{qs}'")

    dataset_props = suite.read_dataset_properties(schema_ddl)
    dataset_props["scale_factor"] = suite.infer_scale_factor(args.dataset)
    dataset_props["location"] = str(args.dataset)  # dataset path as DataInfo key

    # Query identities only; the payload is built per data configuration below.
    query_ids = [
        (qs, name) for qs in query_sources for name in suite.available_queries(qs, args.queries)
    ]
    if not query_ids:
        raise ValueError(f"No queries found for suite '{args.suite_name}'")

    # A query's payload depends on the decimal representation, which is a DataInfo
    # field, so it is resolved where the query meets its DataInfo. Keyed by query so
    # one unproducible query reports once rather than once per data configuration.
    problems: dict[tuple[QuerySource, str], str] = {}

    data_sweep_lists = [getattr(args, f) for f in DATA_INFO_MAPPING.sweep_fields]

    # Grouping key: (DataInfo, None) bundles all queries of a DataInfo into one
    # group (load_all_data=true). (DataInfo, base_query_name) emits one group per
    # (DataInfo, base query), so a base query and its variants (e.g. 2 and
    # 2_fused_filter) load together once instead of reloading identical data.
    groups: dict[tuple[DataInfo, str | None], list[tuple[Query, QueryParams]]] = defaultdict(list)

    # Three levels: one data configuration, times every query, times every
    # execution-parameter combination for that query.
    for data_combo in itertools.product(*data_sweep_lists):
        data_kwargs = dict(zip(DATA_INFO_MAPPING.sweep_fields, data_combo))
        data_kwargs.update(dataset_props)
        data_info = DataInfo(**data_kwargs)

        for query_source, name in query_ids:
            qp_overrides = get_query_execution_params(args, name)
            query_sweep_lists = [qp_overrides[f] for f in QUERY_PARAMS_MAPPING.sweep_fields]

            # Per-query overrides replace the global sweep lists for matched queries.
            for query_combo in itertools.product(*query_sweep_lists):
                qp = QueryParams(**dict(zip(QUERY_PARAMS_MAPPING.sweep_fields, query_combo)))
                # Resolved here rather than up front because a handcoded plan's
                # payload depends on both data_info.decimal_type and the execution
                # backend. SQL content is unchanged across parameter combinations.
                try:
                    content = resolve_content(
                        name,
                        query_source,
                        suite.query_file(name, args.sql),
                        dataset_props.get("scale_factor"),
                        dataset_props["identifier_type"],
                        args.load_all_data,
                        data_info.decimal_type,
                        qp.execution_backend,
                    )
                except ValueError as e:
                    problems[(query_source, name)] = f"{query_source.value} query '{name}': {e}"
                    break
                query = Query(
                    name=name,
                    source=query_source,
                    reference_file=suite.solution_file(name, args.solution),
                    content=content,
                )
                if not _prune(query, qp, data_info, num_gpus=args.num_gpus):
                    key = (
                        data_info,
                        None if args.load_all_data else suite.base_query_name(query.name),
                    )
                    groups[key].append((query, qp))

    if problems:
        raise ValueError("Cannot produce queries:\n  " + "\n  ".join(problems.values()))

    return [DataLoadGroup(data_info=di, queries=list(pairs)) for (di, _), pairs in groups.items()]


def generate_pretuned_groups(args: Namespace, schema_ddl: str) -> list[DataLoadGroup]:
    """Generate DataLoadGroups from prior sweep results."""
    swept = Path(args.swept_sqlite)
    db_paths = sorted(swept.glob("*.db3")) if swept.is_dir() else [swept]
    best_params = query_best_parameters(db_paths)

    if not best_params:
        raise ValueError(f"No best parameters found in {args.swept_sqlite}")

    args.num_gpus = best_params[0][NUM_GPUS]

    suite = get_suite(args.suite_name)
    solution_dir = args.solution

    # Dataset-intrinsic DataInfo fields -- identifier_type, char_type, not_null --
    # describe the dataset being read now rather than anything the sweep varied, so they
    # come from the DDL, exactly as in generate_sweep_groups.
    #
    # The prior sweep's DB cannot supply them: DATA_INFO_MAPPING covers
    # gqe_data_info_ext (de_*) plus two overrides, while these live on data_info (d_*).
    # Extracting the row alone therefore leaves all three at None, and the failure that
    # follows is silent rather than an error:
    #
    #   - The table DDL pins identifier_type=int64, so the data loads as int64.
    #   - The handcoded plan is built from TpchTableSchema(identifier_type=None), so its
    #     key columns take a different width.
    #   - Reading those columns faults in CUDA with a misaligned or illegal address,
    #     which looks like the known RMM race (gqe#314) but is fully deterministic.
    #
    # Only handcoded plans are affected. SQL queries resolve their types from the schema
    # registered with the engine, so they pass and mask the problem.
    dataset_props = suite.read_dataset_properties(schema_ddl)

    # See generate_sweep_groups for the keying scheme.
    groups: dict[tuple[DataInfo, str | None], list[tuple[Query, QueryParams]]] = defaultdict(list)

    query_filter = args.queries
    source_filter = args.query_source

    for row in best_params:
        q_name = row[Q_NAME]
        if query_filter and q_name not in query_filter:
            continue
        query_source = QuerySource.from_db(row.get(Q_SOURCE, QuerySource.SQL))
        if source_filter and query_source not in source_filter:
            continue
        data_kwargs = DATA_INFO_MAPPING.extract(row)
        data_kwargs["location"] = str(args.dataset)  # dataset path as DataInfo key
        # FLOAT end-to-end so fractional SFs (0.01, 0.1) survive the round-trip.
        data_kwargs["scale_factor"] = row.get(SCALE_FACTOR) or suite.infer_scale_factor(
            args.dataset
        )
        # Applied last, mirroring generate_sweep_groups. read_dataset_properties returns
        # only the dataset-intrinsic fields, so this cannot clobber location or
        # scale_factor resolved above.
        data_kwargs.update(dataset_props)
        data_info = DataInfo(**data_kwargs)

        qp = QueryParams(**QUERY_PARAMS_MAPPING.extract(row))
        content = suite.resolve_content(
            q_name,
            query_source,
            suite.query_file(q_name, args.sql),
            data_info.scale_factor,
            data_info.identifier_type,
            args.load_all_data,
            data_info.decimal_type,
            qp.execution_backend,
        )
        query = Query(
            name=q_name,
            source=query_source,
            reference_file=suite.solution_file(q_name, solution_dir),
            content=content,
        )

        key = (data_info, None if args.load_all_data else query.name)
        groups[key].append((query, qp))

    return [DataLoadGroup(data_info=di, queries=list(pairs)) for (di, _), pairs in groups.items()]


def generate_groups(args: Namespace, schema_ddl: str) -> list[DataLoadGroup]:
    """Generate DataLoadGroups — dispatches to sweep or pretuned.

    ``schema_ddl`` is consumed by ``generate_sweep_groups`` and
    ``generate_pretuned_groups`` alike: it is the source of truth for the
    dataset-intrinsic DataInfo fields, which the prior sweep DB does not carry.
    """
    if args.swept_sqlite:
        return generate_pretuned_groups(args, schema_ddl)
    return generate_sweep_groups(args, schema_ddl)
