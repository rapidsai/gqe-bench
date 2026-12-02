-- Add GQE as a system-under-test

BEGIN TRANSACTION;

-- GQE system-under-test information
--
-- Insert a SUT entry for GQE with a constant, globally unique primary key.
INSERT INTO sut_info(s_id, s_name) VALUES (2717457836325482278, 'gqe');

-- GQE parameters information
--
-- A dimension table that describes the GQE parameters passed to an experiment.
--
-- DESIGN CONTRACT — DEFAULT clauses and INSERT behavior:
--   DEFAULT values on columns below are READ by gqe_bench's argument parser
--   (via PRAGMA table_info) to provide CLI/config sweep defaults. Changing a
--   DEFAULT here changes the default sweep behavior in Python.
--
--   All INSERTs MUST always provide every column value explicitly. No INSERT may
--   rely on DEFAULT for actual row data. This invariant is enforced by
--   sql_generator.insert_or_ignore, which includes all dataclass fields. If this
--   invariant is violated, DDL defaults silently appear in benchmark data instead
--   of raising errors.
CREATE TABLE gqe_parameters(
  p_id INTEGER PRIMARY KEY,
  p_sut_info_id INTEGER NOT NULL,
  p_execution_backend TEXT NOT NULL DEFAULT 'legacy_task_graph',
  p_num_workers INTEGER NOT NULL DEFAULT 1,
  p_num_partitions INTEGER NOT NULL DEFAULT 8,
  p_use_overlap_mtx INTEGER NOT NULL DEFAULT 1,
  -- Exactly one of this and p_join_use_perfect_hash must be true; the sweep prunes the rest.
  p_join_use_hash_map_cache INTEGER NOT NULL DEFAULT 1,
  -- Engine default is true, but zero-copy is only valid when num_partitions ==
  -- num_row_groups with no compression and in-memory storage; the sweep prunes
  -- any other zero-copy combo, so a default of 1 prunes the entire plan space.
  p_read_use_zero_copy INTEGER NOT NULL DEFAULT 0,
  p_join_use_unique_keys INTEGER NOT NULL DEFAULT 1,
  p_join_use_perfect_hash INTEGER NOT NULL DEFAULT 0,
  p_join_use_mark_join INTEGER NOT NULL DEFAULT 1,
  p_use_partition_pruning INTEGER NOT NULL DEFAULT 0,
  p_use_compile_time_pruning INTEGER NOT NULL DEFAULT 0,
  p_filter_use_like_shift_and INTEGER NOT NULL DEFAULT 1,
  p_aggregation_use_perfect_hash INTEGER NOT NULL DEFAULT 0,
  p_use_ast_jit INTEGER NOT NULL DEFAULT 0,
  -- Each parameter combination should be unique within the experiment database.
  UNIQUE (
    p_sut_info_id,
    p_execution_backend,
    p_num_workers,
    p_num_partitions,
    p_use_overlap_mtx,
    p_join_use_hash_map_cache,
    p_read_use_zero_copy,
    p_join_use_unique_keys,
    p_join_use_perfect_hash,
    p_join_use_mark_join,
    p_use_partition_pruning,
    p_use_compile_time_pruning,
    p_filter_use_like_shift_and,
    p_aggregation_use_perfect_hash,
    p_use_ast_jit
  ),
  FOREIGN KEY (p_sut_info_id) REFERENCES sut_info(s_id)
);

-- GQE extended data information.
--
-- A dimension table that extends `data_info` with data parameters specific to
-- GQE. See DESIGN CONTRACT on gqe_parameters above — the same rules apply here.
CREATE TABLE gqe_data_info_ext(
  de_id INTEGER PRIMARY KEY,
  de_data_info_id INTEGER NOT NULL,
  de_shmem_policy TEXT NOT NULL DEFAULT 'single_arena_unplaced',
  -- NUMA node list such as '0,2-3'. Empty for a policy that takes none.
  de_shmem_nodes TEXT NOT NULL DEFAULT '',
  de_num_row_groups INTEGER NOT NULL DEFAULT 14,
  de_compression_format TEXT NOT NULL DEFAULT 'none',
  de_compression_chunk_size INTEGER NOT NULL DEFAULT 131072,
  de_zone_map_partition_size INTEGER NOT NULL DEFAULT 200000, -- legacy default from gqe-python v1; TODO: determine sane default
  de_compression_ratio_threshold REAL NOT NULL DEFAULT 1.0,
  de_secondary_compression_format TEXT NOT NULL DEFAULT 'none',
  de_secondary_compression_ratio_threshold REAL NOT NULL DEFAULT 2.5,
  de_secondary_compression_multiplier_threshold REAL NOT NULL DEFAULT 1.5,
  -- JSON plan of the format of every compression unit, replayed instead of choosing the formats
  -- (gqe: compression_format_plan_path). The empty string means no plan. A plan is made offline
  -- from a load's gqe_unit_stats, and replays only on the data and row groups it was made for.
  -- It comes before de_decompression_backend and de_auto_compression_selection: the sweep sets
  -- the fields in this order and gqe validates after each SET, and it accepts selection with the
  -- backend de only once the plan path is set.
  de_compression_format_plan_path TEXT NOT NULL DEFAULT '',
  de_decompression_backend TEXT NOT NULL DEFAULT 'auto',
  de_use_cpu_compression INTEGER NOT NULL DEFAULT 0,
  de_compression_level INTEGER NOT NULL DEFAULT 10,
  -- Automatic per-buffer format selection (gqe: auto_compression_selection). A boolean flag
  -- whose name does not follow the use_ convention because it must match the engine
  -- parameter; schema.py lists it explicitly.
  de_auto_compression_selection INTEGER NOT NULL DEFAULT 0,
  -- Calibration profile of the cost model, e.g. 'gb200'. Required by the engine when
  -- selection is on; the empty string is the engine's "no profile".
  de_auto_compression_profile TEXT NOT NULL DEFAULT '',
  -- Overrides of the profile's host-to-device bandwidth (GiB/s) and SM advantage. -1 is the
  -- engine's default and means the profile's value.
  de_auto_compression_memcpy_bw_gibps REAL NOT NULL DEFAULT -1.0,
  de_auto_compression_sm_advantage REAL NOT NULL DEFAULT -1.0,
  UNIQUE (
    de_data_info_id,
    de_shmem_policy,
    de_shmem_nodes,
    de_num_row_groups,
    de_compression_format,
    de_compression_chunk_size,
    de_zone_map_partition_size,
    de_compression_ratio_threshold,
    de_secondary_compression_format,
    de_secondary_compression_ratio_threshold,
    de_secondary_compression_multiplier_threshold,
    de_decompression_backend,
    de_use_cpu_compression,
    de_compression_level,
    de_auto_compression_selection,
    de_auto_compression_profile,
    de_auto_compression_memcpy_bw_gibps,
    de_auto_compression_sm_advantage,
    de_compression_format_plan_path
  ),
  FOREIGN KEY (de_data_info_id) REFERENCES data_info(d_id)
);

-- GQE Table statistics information.
--
-- A fact table that contains metadata about tables used during query execution. It depends on the gqe data parameters,
-- but not on the query run parameters. It references the gqe_data_info_ext table to associate the statistics with a specific data configuration.
--
-- Note that table statistics are query-specific (ts_query_name) because different queries access different subsets of the same table if load_all_data is not enabled.
-- A query may only read certain columns or certain row groups (row group pruning based on filters). This query-specific association allows us to understand the actual
-- data footprint and I/O costs for each query.
CREATE TABLE gqe_table_stats(
  ts_id INTEGER PRIMARY KEY,
  ts_data_info_ext_id INTEGER NOT NULL,
  ts_query_info_id INTEGER NOT NULL,
  ts_table_name TEXT NOT NULL,
  ts_columns INTEGER NOT NULL,
  ts_rows INTEGER NOT NULL,
  ts_row_groups INTEGER NOT NULL,
  UNIQUE (
    ts_data_info_ext_id,
    ts_query_info_id,
    ts_table_name
  ),
  FOREIGN KEY (ts_data_info_ext_id) REFERENCES gqe_data_info_ext(de_id),
  FOREIGN KEY (ts_query_info_id) REFERENCES query_info(q_id)
);

-- GQE compression unit statistics.

-- A fact table with one row per compression unit: one part of one column in one row group, which the
-- engine compresses and stores in a single format. It references the gqe_table_stats table of the
-- load it was recorded for.
--
-- us_column_part is 'value' for a fixed-width column, 'chars' and 'offsets' for a string column and
-- 'null_mask' for the null mask of a compressed column. us_format is 'none' for a unit stored
-- uncompressed, which then has no decode backend: us_backend is 'none'.
CREATE TABLE gqe_unit_stats(
  us_id INTEGER PRIMARY KEY,
  us_gqe_table_stats_id INTEGER NOT NULL,
  us_column_name TEXT NOT NULL,
  us_column_part TEXT NOT NULL,
  us_row_group INTEGER NOT NULL,
  us_element_type TEXT NOT NULL,
  us_format TEXT NOT NULL,
  us_backend TEXT NOT NULL,
  us_uncompressed_bytes INTEGER NOT NULL,
  us_compressed_bytes INTEGER NOT NULL,
  us_compression_ratio REAL GENERATED ALWAYS AS (CAST(us_uncompressed_bytes AS REAL) / us_compressed_bytes) VIRTUAL,
  UNIQUE (
    us_gqe_table_stats_id,
    us_column_name,
    us_column_part,
    us_row_group
  ),
  FOREIGN KEY (us_gqe_table_stats_id) REFERENCES gqe_table_stats(ts_id)
);

-- GQE compression unit candidate statistics.

-- A fact table with one row per format a compression unit was compressed with while its format was
-- chosen, including the stored one. Its uncompressed size is the unit's. A unit whose format a plan
-- gave, or that was restored from a snapshot, has no candidates. Automatic selection compresses LZ4
-- and Snappy once for each backend, so those formats can appear twice for a unit, told apart by the
-- backend whose pass compressed them ('auto' outside automatic selection).
CREATE TABLE gqe_unit_candidate_stats(
  uc_id INTEGER PRIMARY KEY,
  uc_unit_stats_id INTEGER NOT NULL,
  uc_format TEXT NOT NULL,
  uc_backend TEXT NOT NULL,
  uc_compressed_bytes INTEGER NOT NULL,
  FOREIGN KEY (uc_unit_stats_id) REFERENCES gqe_unit_stats(us_id)
);

-- GQE Column statistics information.

-- The units of each column part of a table, summed over the row groups. A column part is
-- compressed in slices, one per row group, so cs_slices counts the units and cs_compressed_slices
-- those stored compressed.
CREATE VIEW gqe_column_stats AS
  SELECT
    us_gqe_table_stats_id AS cs_gqe_table_stats_id,
    us_column_name AS cs_column_name,
    us_column_part AS cs_column_part,
    SUM(us_compressed_bytes) AS cs_compressed_bytes,
    SUM(us_uncompressed_bytes) AS cs_uncompressed_bytes,
    CAST(SUM(us_uncompressed_bytes) AS REAL) / SUM(us_compressed_bytes) AS cs_compression_ratio,
    COUNT(*) AS cs_slices,
    SUM(us_format != 'none') AS cs_compressed_slices
    FROM gqe_unit_stats
    GROUP BY us_gqe_table_stats_id,
             us_column_name,
             us_column_part
                ;

-- Add reference to gqe_data_info_ext in experiment table.
ALTER TABLE experiment ADD COLUMN e_data_info_ext_id INTEGER NOT NULL REFERENCES gqe_data_info_ext(de_id);

-- A unified view of general and GQE-extended data information.
CREATE VIEW gqe_data_info AS
  SELECT *
    FROM data_info
         JOIN gqe_data_info_ext ON d_id = de_data_info_id
                ;

-- GQE metric information.
--
-- A dimension table for describing profiler metrics, typically obtained from
-- CUPTI.
CREATE TABLE gqe_metric_info (
  m_id INTEGER PRIMARY KEY,
  m_name TEXT NOT NULL,
  UNIQUE (m_name)
);

-- GQE extended run.
--
-- A fact table that extends `run` with profiler metrics, typically obtained
-- from CUPTI.
CREATE TABLE gqe_run_ext(
  re_id INTEGER PRIMARY KEY,
  re_experiment_id INTEGER NOT NULL,
  re_run_number INTEGER NOT NULL,
  re_metric_info_id INTEGER NOT NULL,
  re_metric_value REAL NOT NULL,
  -- Source GPU for per-rank rows; NULL for cross-rank-aggregated rows.
  --
  -- Stage timing rows (`task_graph_generation`, `task_graph_execution`,
  -- `output_generation`) carry NULL because the value is reduced
  -- min(start)/max(end) across ranks. CUPTI counter rows carry the source
  -- rank's `gpu_info_id` so per-rank counter values are distinguishable.
  re_gpu_info_id INTEGER,
  FOREIGN KEY (re_experiment_id, re_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (re_metric_info_id) REFERENCES gqe_metric_info(m_id),
  FOREIGN KEY (re_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- GQE time breakdown per run, per GPU.
--
-- A fact table that stores the CUPTI activity time breakdown for a single
-- run on a single GPU. Each column corresponds to a fixed, well-defined GQE
-- time breakdown metric. Multi-GPU runs produce one row per (run, gpu).
CREATE TABLE gqe_run_time_breakdown (
  tb_id INTEGER PRIMARY KEY,
  tb_experiment_id INTEGER NOT NULL,
  tb_run_number INTEGER NOT NULL,
  -- Source GPU. Each (experiment, run, gpu) has exactly one breakdown row.
  tb_gpu_info_id INTEGER NOT NULL,
  tb_in_memory_read_task_s REAL NOT NULL,
  tb_compute_kernel_s REAL NOT NULL,
  tb_io_kernel_s REAL NOT NULL,
  tb_memcpy_s REAL NOT NULL,
  tb_mem_decompress_s REAL NOT NULL,
  tb_merged_io_activity_s REAL NOT NULL,
  UNIQUE (tb_experiment_id, tb_run_number, tb_gpu_info_id),
  FOREIGN KEY (tb_experiment_id, tb_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (tb_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- GQE raw CUPTI activity events per run.
--
-- The CUPTI activity timeline is stored as one fact table per event type so
-- that every column on every row is meaningful. Compared to
-- gqe_run_time_breakdown which stores aggregated durations, these tables
-- preserve the full event timeline so that arbitrary breakdowns can be
-- reconstructed and analyzed offline.
--
-- All event tables share the same (experiment_id, run_number, gpu_info_id,
-- start_time, end_time) columns. start_time / end_time are CUPTI timestamps in
-- nanoseconds. gpu_info_id attributes the event to the physical GPU that
-- emitted it, so multi-GPU runs can be analysed per-device. Per-type tables
-- carry only the fields that are meaningful for that event type, and gain new
-- fields independently as more CUPTI activity attributes are captured.

-- CUpti_ActivityKernel (concurrent kernel) events per run.
CREATE TABLE gqe_run_cupti_kernel_activity (
  ka_id INTEGER PRIMARY KEY,
  ka_experiment_id INTEGER NOT NULL,
  ka_run_number INTEGER NOT NULL,
  ka_gpu_info_id INTEGER NOT NULL,
  ka_name TEXT NOT NULL,
  ka_start_time INTEGER NOT NULL,
  ka_end_time INTEGER NOT NULL,
  FOREIGN KEY (ka_experiment_id, ka_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (ka_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- CUpti_ActivityMemcpy events per run.
-- mca_memcpy_kind carries the CUpti_ActivityMemcpyKind value.
-- mca_bytes is the number of bytes transferred by the memcpy.
CREATE TABLE gqe_run_cupti_memcpy_activity (
  mca_id INTEGER PRIMARY KEY,
  mca_experiment_id INTEGER NOT NULL,
  mca_run_number INTEGER NOT NULL,
  mca_gpu_info_id INTEGER NOT NULL,
  mca_memcpy_kind INTEGER NOT NULL,
  mca_bytes INTEGER NOT NULL,
  mca_start_time INTEGER NOT NULL,
  mca_end_time INTEGER NOT NULL,
  FOREIGN KEY (mca_experiment_id, mca_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (mca_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- CUpti_ActivityMarker (NVTX range) events per run.
CREATE TABLE gqe_run_cupti_marker_activity (
  mra_id INTEGER PRIMARY KEY,
  mra_experiment_id INTEGER NOT NULL,
  mra_run_number INTEGER NOT NULL,
  mra_gpu_info_id INTEGER NOT NULL,
  mra_name TEXT NOT NULL,
  mra_start_time INTEGER NOT NULL,
  mra_end_time INTEGER NOT NULL,
  FOREIGN KEY (mra_experiment_id, mra_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (mra_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- CUpti_ActivityMemDecompress events per run.
-- mda_source_bytes is the number of bytes read and decompressed in the batch operation.
CREATE TABLE gqe_run_cupti_mem_decompress_activity (
  mda_id INTEGER PRIMARY KEY,
  mda_experiment_id INTEGER NOT NULL,
  mda_run_number INTEGER NOT NULL,
  mda_gpu_info_id INTEGER NOT NULL,
  mda_source_bytes INTEGER NOT NULL,
  mda_start_time INTEGER NOT NULL,
  mda_end_time INTEGER NOT NULL,
  FOREIGN KEY (mda_experiment_id, mda_run_number) REFERENCES run(r_experiment_id, r_number),
  FOREIGN KEY (mda_gpu_info_id) REFERENCES gpu_info(g_id)
);

-- Run lifecycle (assumed-fail protocol)
--
-- The NVTX plugin records every run pessimistically: a `failed_run` row
-- carrying the UNVALIDATED_RUN_MSG sentinel (see cmake/codegen.cmake),
-- committed atomically with the run's `gqe_run_ext` / profiling rows. After
-- result validation succeeds, the Python harness promotes that row into a
-- `run` row.
--
-- The harness is the single source of both run-keyed values. It assigns run
-- numbers in its repeat loop and posts them to the plugin through the shm
-- header alongside the experiment id. It derives `r_duration_s` (build +
-- execute) from the stage rows at promotion.
--
-- Consequences:
--
--   * A harness killed mid-run (e.g. Slurm walltime) leaves the pessimistic
--     `failed_run` in place, so an unvalidated run never counts as a trial in
--     the views below; the experiment surfaces in `gqe_flakey_experiments`.
--   * During a live sweep, the in-flight run transiently appears in
--     `failed_run` with the sentinel message.
--   * The `gqe_run_*` satellite tables' FKs reference `run`, which exists
--     only after promotion; before it (and permanently, for runs whose
--     harness died) those rows are pending against the `failed_run` side of
--     the specialization. SQLite does not enforce FKs on the writing
--     connections, but a manual PRAGMA foreign_key_check will report these.
--
-- GQE unioned run + failed_run view
--
-- This view is an intermediary used to generate other views, where all run info is desired.
CREATE VIEW _gqe_all_runs as
  SELECT * from
  (SELECT r_experiment_id, r_number from run
  UNION ALL
  SELECT fr_experiment_id AS r_experiment_id, fr_number AS r_number from failed_run)
  as run_keys
  LEFT JOIN run USING (r_experiment_id, r_number)
  LEFT JOIN failed_run on r_experiment_id = fr_experiment_id and r_number = fr_number;

-- A short description of a GQE run.
--
-- A virtual view that joins runs with their experiment description and
-- parameters.
CREATE VIEW gqe_run_parameters AS
  SELECT q_suite, q_name, d_scale_factor, _gqe_all_runs.*, gqe_parameters.*, gqe_data_info_ext.*
    FROM _gqe_all_runs
         JOIN experiment ON r_experiment_id = e_id
         JOIN gqe_parameters ON gqe_parameters.p_id = e_parameters_id
             AND gqe_parameters.p_sut_info_id = e_sut_info_id
         JOIN gqe_data_info_ext ON e_data_info_ext_id = gqe_data_info_ext.de_id
         JOIN data_info ON d_id = gqe_data_info_ext.de_data_info_id
         JOIN query_info ON e_query_info_id = q_id
                ;

-- All information about a GQE run.
--
-- Note: this view fans out across the GPUs an experiment ran on. An
-- experiment that used N GPUs produces N rows per run, one per GPU. Aggregate
-- (e.g. GROUP BY r_experiment_id, r_number) if you want per-run totals.
CREATE VIEW gqe_run_all_info AS
  SELECT * FROM
    _gqe_all_runs
         JOIN experiment ON _gqe_all_runs.r_experiment_id = experiment.e_id
         JOIN sut_info ON s_id = e_sut_info_id
         JOIN gqe_parameters ON gqe_parameters.p_id = e_parameters_id
             AND gqe_parameters.p_sut_info_id = e_sut_info_id
         JOIN experiment_gpu ON eg_experiment_id = experiment.e_id
         JOIN gpu_info ON g_id = eg_gpu_info_id
         JOIN hw_info ON h_id = g_hw_info_id
         JOIN data_info ON d_id = e_data_info_id
         JOIN gqe_data_info_ext ON de_id = e_data_info_ext_id
         JOIN build_info ON b_id = e_build_info_id
         JOIN query_info ON q_id = e_query_info_id
                 ;

-- Base summary view of experiment containing averaging statistics
-- Used to generate several other views
-- The first run of each experiment is filtered out as a warm-up run.
CREATE VIEW _gqe_data_base_view AS
    SELECT
      e_id,
      q_name,
      q_suite,
      q_source,
      e_sample_size,
      p_execution_backend,
      p_num_workers,
      p_num_partitions,
      p_use_overlap_mtx,
      p_join_use_hash_map_cache,
      p_read_use_zero_copy,
      p_join_use_unique_keys,
      p_join_use_perfect_hash,
      p_join_use_mark_join,
      p_use_partition_pruning,
      p_use_compile_time_pruning,
      p_filter_use_like_shift_and,
      p_aggregation_use_perfect_hash,
      p_use_ast_jit,
      d_storage_device_kind,
      d_format,
      d_location,
      d_not_null,
      d_identifier_type,
      d_char_type,
      d_decimal_type,
      d_scale_factor,
      de_data_info_id,
      de_shmem_policy,
      de_shmem_nodes,
      de_num_row_groups,
      de_compression_format,
      de_compression_chunk_size,
      de_zone_map_partition_size,
      de_compression_ratio_threshold,
      de_secondary_compression_format,
      de_secondary_compression_ratio_threshold,
      de_secondary_compression_multiplier_threshold,
      de_decompression_backend,
      de_use_cpu_compression,
      de_compression_level,
      de_auto_compression_selection,
      de_auto_compression_profile,
      de_auto_compression_memcpy_bw_gibps,
      de_auto_compression_sm_advantage,
      de_compression_format_plan_path,
      avg(r_duration_s) AS r_avg_duration_s,
      min(r_duration_s) AS r_min_duration_s,
      max(r_duration_s) AS r_max_duration_s,
      count(r_duration_s) AS successful_trials
      FROM
        experiment
        JOIN run ON e_id = r_experiment_id
        JOIN gqe_parameters ON e_parameters_id = p_id
        JOIN data_info ON d_id = e_data_info_id
        JOIN gqe_data_info_ext ON de_id = e_data_info_ext_id
        JOIN query_info ON e_query_info_id = q_id
     WHERE r_number > 0
     GROUP BY
      e_id,
      q_name,
      q_suite,
      e_sample_size,
      p_execution_backend,
      p_num_workers,
      p_num_partitions,
      p_use_overlap_mtx,
      p_join_use_hash_map_cache,
      p_read_use_zero_copy,
      p_join_use_unique_keys,
      p_join_use_perfect_hash,
      p_join_use_mark_join,
      p_use_partition_pruning,
      p_use_compile_time_pruning,
      p_filter_use_like_shift_and,
      p_aggregation_use_perfect_hash,
      p_use_ast_jit,
      d_scale_factor,
      d_storage_device_kind,
      d_format,
      d_location,
      d_not_null,
      d_identifier_type,
      d_char_type,
      d_decimal_type,
      de_data_info_id,
      de_shmem_policy,
      de_shmem_nodes,
      de_num_row_groups,
      de_compression_format,
      de_compression_chunk_size,
      de_zone_map_partition_size,
      de_compression_ratio_threshold,
      de_secondary_compression_format,
      de_secondary_compression_ratio_threshold,
      de_secondary_compression_multiplier_threshold,
      de_decompression_backend,
      de_use_cpu_compression,
      de_compression_level,
      de_auto_compression_selection,
      de_auto_compression_profile,
      de_auto_compression_memcpy_bw_gibps,
      de_auto_compression_sm_advantage,
      de_compression_format_plan_path;

-- Best GQE optimization parameters per query and per decimal type.
--
-- The parameters that result in the lowest average query duration. These
-- parameters are gathered along with statistics over their query duration.
CREATE VIEW gqe_best_parameters AS
  SELECT
    _gqe_data_base_view.*
    FROM
      _gqe_data_base_view
      JOIN (
        SELECT
          q_name,
          d_decimal_type,
          min(r_avg_duration_s) AS min_duration
          FROM
            _gqe_data_base_view
         GROUP BY
      q_name,
      d_decimal_type
      ) AS min_data ON _gqe_data_base_view.q_name = min_data.q_name
          AND _gqe_data_base_view.d_decimal_type IS min_data.d_decimal_type
          AND r_avg_duration_s = min_duration
   ORDER BY _gqe_data_base_view.q_suite,
            CAST(rtrim(substr(_gqe_data_base_view.q_name, 2, 2), '_') AS INTEGER),
            ltrim(substr(_gqe_data_base_view.q_name, 4), '_'),
            _gqe_data_base_view.d_scale_factor,
            _gqe_data_base_view.e_id
            ;

-- Best GQE optimization parameters per query and per decimal type with successful runs.
--
-- The same as best_parameters but excludes experiments where all runs did not validate
CREATE VIEW gqe_best_parameters_validated AS
  SELECT
    (SELECT count(*)
       FROM experiment_gpu
      WHERE eg_experiment_id = _gqe_data_base_view.e_id) AS num_gpus,
    _gqe_data_base_view.*
    FROM
      _gqe_data_base_view
      JOIN (
        SELECT
          q_name,
          d_decimal_type,
          min(r_avg_duration_s) AS min_duration
          FROM
            _gqe_data_base_view
          WHERE (successful_trials+1) = e_sample_size
         GROUP BY
      q_name,
      d_decimal_type
      ) AS min_data ON _gqe_data_base_view.q_name = min_data.q_name
          AND _gqe_data_base_view.d_decimal_type IS min_data.d_decimal_type
          AND r_avg_duration_s = min_duration
   WHERE (_gqe_data_base_view.successful_trials+1) = _gqe_data_base_view.e_sample_size
   ORDER BY _gqe_data_base_view.q_suite,
            CAST(rtrim(substr(_gqe_data_base_view.q_name, 2, 2), '_') AS INTEGER),
            ltrim(substr(_gqe_data_base_view.q_name, 4), '_'),
            _gqe_data_base_view.d_scale_factor,
            _gqe_data_base_view.e_id
            ;

-- Experiments that succeed sometimes but some runs fail
CREATE VIEW gqe_flakey_experiments AS
  SELECT
   _gqe_data_base_view.*
   FROM
   _gqe_data_base_view
   WHERE (successful_trials+1) < e_sample_size
   ORDER BY _gqe_data_base_view.q_suite,
            CAST(rtrim(substr(_gqe_data_base_view.q_name, 2, 2), '_') AS INTEGER),
            ltrim(substr(_gqe_data_base_view.q_name, 4), '_'),
            _gqe_data_base_view.d_scale_factor,
            _gqe_data_base_view.e_id
            ;

-- Failed experiments along with their GQE parameters.
CREATE VIEW failed_experiments AS
  SELECT *
    FROM experiment
         JOIN gqe_parameters ON experiment.e_parameters_id = gqe_parameters.p_id
         JOIN data_info ON d_id = e_data_info_id
         JOIN gqe_data_info_ext ON de_id = e_data_info_ext_id
         JOIN query_info ON e_query_info_id = q_id
      WHERE experiment.e_id NOT IN
            (SELECT run.r_experiment_id
               FROM run)
            ;

-- GQE Compression statistics view.
--
-- A denormalized view that joins table-level and column-level statistics to provide
-- a complete picture of compression effectiveness for each column in each table used
-- by a query. This view combines metadata from gqe_table_stats (table context like
-- row count and table name) with detailed compression metrics from gqe_column_stats
-- (compressed/uncompressed sizes, compression ratios...).
--
-- This column-level granularity is useful for analyzing which specific columns benefit
-- most from compression and understanding the storage characteristics of the data
-- processed by each query.
CREATE VIEW gqe_compression_stats AS
  SELECT
    ts_data_info_ext_id,
    ts_table_name,
    ts_rows,
    cs_column_name,
    cs_column_part,
    cs_compressed_bytes,
    cs_uncompressed_bytes,
    cs_compression_ratio,
    cs_slices,
    cs_compressed_slices,
    q_name,
    q_suite,
    q_source,
    d_scale_factor
    FROM gqe_table_stats ts
    JOIN gqe_column_stats cs ON ts.ts_id = cs.cs_gqe_table_stats_id
    JOIN query_info q ON ts.ts_query_info_id = q.q_id
    JOIN gqe_data_info_ext de ON ts.ts_data_info_ext_id = de.de_id
    JOIN data_info d ON de.de_data_info_id = d.d_id
                ;

-- GQE Compression statistics per table.
--
-- An aggregated view that rolls up column-level compression statistics to the table
-- level for each query. This view aggregates the stats across
-- all columns in each table to provide table-wide compression metrics.
--
-- Helpful for understanding the overall compression efficiency of each table used in a
-- query, identifying the compression effectiveness across different tables.
CREATE VIEW gqe_compression_stats_per_table AS
  SELECT
    ts_data_info_ext_id,
    ts_table_name,
    q_name,
    q_suite,
    q_source,
    d_scale_factor,
    SUM(cs_compressed_bytes) AS total_compressed_bytes,
    SUM(cs_uncompressed_bytes) AS total_uncompressed_bytes,
    CAST(SUM(cs_uncompressed_bytes) AS REAL) / SUM(cs_compressed_bytes) AS avg_compression_ratio,
    SUM(cs_slices) AS total_slices,
    SUM(cs_compressed_slices) AS total_compressed_slices
    FROM gqe_compression_stats
    GROUP BY ts_data_info_ext_id,
             ts_table_name,
             q_name,
             q_suite,
             q_source,
             d_scale_factor
                ;

-- GQE Compression statistics per data configuration.
--
-- A highly aggregated view that rolls up table-level compression statistics to the
-- data configuration level for each query. This view aggregates compression stats across
-- all tables used by a query to provide overall compression effectiveness for the
-- entire query's data footprint.
--
-- Helpful for comparing different data configurations (compression formats, chunk sizes,
-- etc.) and understanding the total compression efficiency of a
-- complete query execution across all its tables based on different data configurations.
CREATE VIEW gqe_compression_stats_per_data_info AS
  SELECT DISTINCT
    ts_data_info_ext_id,
    q_name,
    q_suite,
    d_scale_factor,
    SUM(cs_compressed_bytes) AS total_compressed_bytes,
    SUM(cs_uncompressed_bytes) AS total_uncompressed_bytes,
    CAST(SUM(cs_uncompressed_bytes) AS REAL) / SUM(cs_compressed_bytes) AS avg_compression_ratio,
    SUM(cs_slices) AS total_slices,
    SUM(cs_compressed_slices) AS total_compressed_slices
    FROM gqe_compression_stats
    GROUP BY ts_data_info_ext_id,
             q_name,
             q_suite,
             q_source,
             d_scale_factor
                ;

-- GQE stored formats per column part.
--
-- A column part holds one unit per row group, and each unit can be stored in a different format and
-- decoded on a different backend. This view reports that choice as a distribution: the units of
-- each column part per stored format and backend, with their bytes.
CREATE VIEW gqe_unit_formats_per_column AS
  SELECT
    ts_data_info_ext_id,
    ts_table_name,
    q_name,
    us_column_name,
    us_column_part,
    us_format,
    us_backend,
    COUNT(*) AS units,
    SUM(us_uncompressed_bytes) AS uncompressed_bytes,
    SUM(us_compressed_bytes) AS compressed_bytes
    FROM gqe_unit_stats us
    JOIN gqe_table_stats ts ON us.us_gqe_table_stats_id = ts.ts_id
    JOIN query_info q ON ts.ts_query_info_id = q.q_id
    GROUP BY ts_data_info_ext_id,
             ts_table_name,
             q_name,
             us_column_name,
             us_column_part,
             us_format,
             us_backend
                ;

-- GQE stored formats per table.
--
-- The distribution of gqe_unit_formats_per_column over all the columns of a table.
CREATE VIEW gqe_unit_formats_per_table AS
  SELECT
    ts_data_info_ext_id,
    ts_table_name,
    q_name,
    us_format,
    us_backend,
    SUM(units) AS units,
    SUM(uncompressed_bytes) AS uncompressed_bytes,
    SUM(compressed_bytes) AS compressed_bytes
    FROM gqe_unit_formats_per_column
    GROUP BY ts_data_info_ext_id,
             ts_table_name,
             q_name,
             us_format,
             us_backend
                ;

-- GQE candidate formats per table.
--
-- What every candidate format of each backend would have stored for the units of a table, next to
-- what was stored, so a format that lost can be compared with the ones that won.
CREATE VIEW gqe_unit_candidates_per_table AS
  SELECT
    ts_data_info_ext_id,
    ts_table_name,
    q_name,
    uc_format,
    uc_backend,
    COUNT(*) AS candidates,
    SUM(us_uncompressed_bytes) AS uncompressed_bytes,
    SUM(uc_compressed_bytes) AS compressed_bytes,
    CAST(SUM(us_uncompressed_bytes) AS REAL) / SUM(uc_compressed_bytes) AS compression_ratio
    FROM gqe_unit_candidate_stats uc
    JOIN gqe_unit_stats us ON uc.uc_unit_stats_id = us.us_id
    JOIN gqe_table_stats ts ON us.us_gqe_table_stats_id = ts.ts_id
    JOIN query_info q ON ts.ts_query_info_id = q.q_id
    GROUP BY ts_data_info_ext_id,
             ts_table_name,
             q_name,
             uc_format,
             uc_backend
                ;

COMMIT TRANSACTION;
