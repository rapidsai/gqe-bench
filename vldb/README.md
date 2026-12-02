# TPC-H experiments of the VLDB 2027 submission

This directory has the configurations of the GQE experiments of our VLDB 2027
submission. With the same hardware, you can repeat each experiment.

- `configs/`: one gqe-bench configuration per experiment, and the
  configurations of the loads that the compression plans were made from.
- `plans/`: the compression plans that the configurations load.
- `CALIBRATION.md`: how the calibration tables and the compression plans were
  made.

## Hardware

Each configuration names its system: GB200 NVL4, GB200 DevKit, or DGX B200.
The experiments use one B200 GPU unless the name contains `2gpu`.

## 1. Build the container

Build the GQE image from a GQE checkout of the branch `vldb-2027-submission`,
as "Setting up your build environment" in GQE's `CONTRIBUTING.md` describes
(`docker build -t gqe .`). Our runs used an image built from GQE's `Dockerfile`
with the same pinned versions.

Run the container with the settings of "System setup" below.

## 2. Build gqe-bench and GQE

In the container, in this repository. By default, gqe-bench gets GQE from the
branch `vldb-2027-submission` of https://github.com/rapidsai/gqe:

```bash
uv pip install --system -e . -C cmake.define.GQE_FETCH_ENGINE=ON \
  -C cmake.define.CMAKE_CUDA_ARCHITECTURES=100-real
```

`GQE_GIT_TAG` and `GQE_GIT_REPOSITORY` are CMake cache variables; use a fresh
build directory if you built gqe-bench before.

To use a local GQE checkout of that branch:

```bash
uv pip install --system -e . -C cmake.define.GQE_FETCH_ENGINE=ON \
  -C cmake.define.GQE_SOURCE_DIR=<path to gqe> \
  -C cmake.define.CMAKE_CUDA_ARCHITECTURES=100-real
```

## 3. Generate the dataset

Generate TPC-H at scale factor 1000, with `orders` and `lineitem` clustered by
month. The output path must contain `sf1000` (step 4 reads the scale factor
from it):

```bash
python scripts/generate_tpch_dataset.py --scale-factor 1000 --cluster by-month \
  --output <dir>/tpch_sf1000_clustered_by_month --work-dir <scratch dir>
```

## 4. Generate the reference answers

Write the 22 TPC-H queries of DuckDB to `q1.sql` … `q22.sql`, then run them on
the dataset:

```bash
mkdir -p <sql dir> <answers dir>
python3 -c "import duckdb, sys; con = duckdb.connect(); con.execute('INSTALL tpch; LOAD tpch'); [open(f'{sys.argv[1]}/q{n}.sql', 'w').write(q) for n, q in con.execute('SELECT query_nr, query FROM tpch_queries()').fetchall()]" <sql dir>
python scripts/generate_validation_files.py <dir>/tpch_sf1000_clustered_by_month <sql dir> <answers dir>
```

## 5. Mount the directories

The configurations use these container paths:

| Container path | Content |
|---|---|
| `/tpch-sf1k-clustered` | the dataset of step 3 |
| `/solution_sf1k` | the reference answers of step 4 |
| `/output` | a directory for the result databases |
| `/benchmarking` | this directory (`vldb`) |

## 6. Run an experiment

```bash
numactl --membind=<NUMA nodes with CPUs> gqe-bench --json /benchmarking/configs/<config>.json5
```

gqe-bench sweeps the parameters of the configuration, validates each run, and
writes a SQLite database to `/output`. The view `gqe_best_parameters_validated`
gives the fastest validated parameter set of each query.

Some experiments are split into more than one configuration, by
`num_partitions` or by query range.

gqe-bench applies two rules to each sweep:

- When the data is stored compressed, it removes `use_overlap_mtx: true`.
- `join_use_perfect_hash` and `join_use_hash_map_cache` exclude each other.

## System setup

Our runs used these settings:

- Container: `docker run --gpus all --cap-add=sys_nice --ulimit memlock=-1:-1
  -v /dev/shm:/dev/shm ...`. GQE sizes its shared segment as the smaller of
  99 % of `/dev/shm` and 90 % of the CPU memory.
- Before each run: `sync; sysctl vm.drop_caches=3` (GQE checks the segment
  against the free memory of its NUMA nodes, and the page cache is not free),
  and `rm -f /dev/shm/*gqe*` (segments of an earlier run).
- Environment of gqe-bench:
  - `ulimit -l unlimited`
  - `GQE_INITIAL_QUERY_MEMORY` and `GQE_MAX_QUERY_MEMORY`: 90 % of the GPU
    memory, aligned to 256 bytes
  - `NVSHMEM_SYMMETRIC_SIZE`: 1.01 × that value
  - `NVSHMEM_DISABLE_CUDA_VMM=true` (the decompression engine needs it)
- gqe-bench runs under `numactl --membind=<the NUMA nodes with CPUs>`.
- DGX B200 only: `GQE_MAX_TASK_MANAGER_MEMORY=548682072064` (511 GiB).
- No huge pages and no locked GPU clocks.

## Configuration names

The load configs are named `paper_recording_<configuration>_<plans>_<system>_<date>`.

`paper_<plain|breakdown>_<configuration>_<plans>_<options>_<system>_<date>`:

- `plain`: no time breakdown; `breakdown`: CUPTI time breakdown.
- `<plans>`: `handcoded` physical plans, or `sql`.
- `<options>`: for example `np28` (`num_partitions`) or `q1-7` (queries).

## Experiments and the paper

| System | Configuration | Configs | Used in |
|---|---|---|---|
| DGX B200 | breakdown_golap_ratio_ctprune | `paper_breakdown_golap_ratio_ctprune_handcoded_np14-28_b200_20261126.json5`<br>`paper_breakdown_golap_ratio_ctprune_handcoded_np4-8_b200_20261126.json5`<br>`paper_breakdown_golap_ratio_ctprune_handcoded_np56_b200_20261126.json5`<br>`paper_breakdown_golap_ratio_ctprune_sql_b200_20261126.json5` | Figure 11, text |
| DGX B200 | breakdown_golap_scan_ctprune | `paper_breakdown_golap_scan_ctprune_handcoded_np14-28_b200_20261126.json5`<br>`paper_breakdown_golap_scan_ctprune_handcoded_np4-8_b200_20261126.json5`<br>`paper_breakdown_golap_scan_ctprune_handcoded_np56_b200_20261126.json5`<br>`paper_breakdown_golap_scan_ctprune_sql_b200_20261126.json5` | Figure 11, text |
| DGX B200 | breakdown_hybrid_mu45_ctprune_devkitplan | `paper_breakdown_hybrid_mu45_ctprune_devkitplan_handcoded_np14-28_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu45_ctprune_devkitplan_handcoded_np4-8_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu45_ctprune_devkitplan_handcoded_np56_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu45_ctprune_devkitplan_sql_b200_20261126.json5` | Figure 11, text |
| DGX B200 | breakdown_hybrid_mu4p5_ctprune | `paper_breakdown_hybrid_mu4p5_ctprune_handcoded_np14-28_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_handcoded_np4-8_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_handcoded_np56_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_sql_b200_20261126.json5` | Figure 10a, Figure 10b, Figure 11, text |
| DGX B200 | breakdown_hybrid_mu4p5_ctprune_nvl4plan | `paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_handcoded_np14-28_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_handcoded_np4-8_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_handcoded_np56_b200_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_sql_b200_20261126.json5` | Figure 11, text |
| DGX B200 | breakdown_uncomp_ctprune | `paper_breakdown_uncomp_ctprune_handcoded_np14-28_q1-7_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np14-28_q18-22_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np14-28_q9-17_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np4-8_q1-7_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np4-8_q18-22_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np4-8_q9-17_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np56_q1-7_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np56_q18-22_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np56_q9-17_b200_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_sql_b200_20261126.json5` | Figure 10a, Figure 10b, text |
| GB200 DevKit | breakdown_golap_ratio_ctprune | `paper_breakdown_golap_ratio_ctprune_handcoded_gb200_devkit_20261126.json5`<br>`paper_breakdown_golap_ratio_ctprune_sql_gb200_devkit_20261126.json5` | Figure 11, text |
| GB200 DevKit | breakdown_hybrid_mu45_ctprune | `paper_breakdown_hybrid_mu45_ctprune_handcoded_gb200_devkit_20261126.json5`<br>`paper_breakdown_hybrid_mu45_ctprune_sql_gb200_devkit_20261126.json5` | Figure 10a, Figure 10b, Figure 11, text |
| GB200 DevKit | breakdown_hybrid_mu4p5_ctprune_b200plan | `paper_breakdown_hybrid_mu4p5_ctprune_b200plan_handcoded_gb200_devkit_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_b200plan_sql_gb200_devkit_20261126.json5` | Figure 11, text |
| GB200 DevKit | breakdown_hybrid_mu4p5_ctprune_nvl4plan | `paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_handcoded_gb200_devkit_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_nvl4plan_sql_gb200_devkit_20261126.json5` | Figure 11, text |
| GB200 DevKit | breakdown_uncomp_ctprune | `paper_breakdown_uncomp_ctprune_handcoded_np14_gb200_devkit_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np28_gb200_devkit_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np4_gb200_devkit_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np56_gb200_devkit_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np8_gb200_devkit_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_sql_gb200_devkit_20261126.json5` | Figure 10a, Figure 10b, text |
| GB200 NVL4 | breakdown_de_only_mu4p5_ctprune | `paper_breakdown_de_only_mu4p5_ctprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_de_only_mu4p5_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 8, Table 3, text |
| GB200 NVL4 | breakdown_golap_ratio_ctprune | `paper_breakdown_golap_ratio_ctprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_golap_ratio_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 11, text |
| GB200 NVL4 | breakdown_hybrid_mu45_ctprune_devkitplan | `paper_breakdown_hybrid_mu45_ctprune_devkitplan_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_hybrid_mu45_ctprune_devkitplan_sql_gb200_nvl4_20261126.json5` | Figure 11, text |
| GB200 NVL4 | breakdown_hybrid_mu4p5_ctnoprune | `paper_breakdown_hybrid_mu4p5_ctnoprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctnoprune_sql_gb200_nvl4_20261126.json5` | Figure 9a, Figure 9b, text |
| GB200 NVL4 | breakdown_hybrid_mu4p5_ctprune | `paper_breakdown_hybrid_mu4p5_ctprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 8, Figure 9a, Figure 9b, Figure 10a, Figure 10b, Figure 11, Figure 12a, Figure 12b, Table 3, text |
| GB200 NVL4 | breakdown_hybrid_mu4p5_ctprune_b200plan | `paper_breakdown_hybrid_mu4p5_ctprune_b200plan_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_hybrid_mu4p5_ctprune_b200plan_sql_gb200_nvl4_20261126.json5` | Figure 11, text |
| GB200 NVL4 | breakdown_hybrid_mu5p375_ctprune_2gpu | `paper_breakdown_hybrid_mu5p375_ctprune_2gpu_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_hybrid_mu5p375_ctprune_2gpu_sql_gb200_nvl4_20261126.json5` | Figure 12a, Figure 12b, text |
| GB200 NVL4 | breakdown_sm_only_mu4p5_ctprune | `paper_breakdown_sm_only_mu4p5_ctprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_breakdown_sm_only_mu4p5_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 8, Table 3, text |
| GB200 NVL4 | breakdown_uncomp_ctnoprune | `paper_breakdown_uncomp_ctnoprune_handcoded_np14_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctnoprune_handcoded_np28_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctnoprune_handcoded_np4_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctnoprune_handcoded_np56_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctnoprune_handcoded_np8_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctnoprune_sql_gb200_nvl4_20261126.json5` | Figure 9a, Figure 9b, Figure 12a, Figure 12b, text |
| GB200 NVL4 | breakdown_uncomp_ctprune | `paper_breakdown_uncomp_ctprune_handcoded_np14_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np28_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np4_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np56_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_handcoded_np8_gb200_nvl4_20261126.json5`<br>`paper_breakdown_uncomp_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 8, Figure 9a, Figure 9b, Figure 10a, Figure 10b, Table 3, text |
| GB200 NVL4 | plain_hybrid_mu4p5_ctnoprune | `paper_plain_hybrid_mu4p5_ctnoprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_plain_hybrid_mu4p5_ctnoprune_sql_gb200_nvl4_20261126.json5` | Figure 7b, Figure 9a, Figure 9b, text |
| GB200 NVL4 | plain_hybrid_mu4p5_ctprune | `paper_plain_hybrid_mu4p5_ctprune_handcoded_gb200_nvl4_20261126.json5`<br>`paper_plain_hybrid_mu4p5_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 7a, Figure 7b, Figure 9a, Figure 9b, Figure 12a, Figure 12b, text |
| GB200 NVL4 | plain_hybrid_mu5p375_ctprune_2gpu | `paper_plain_hybrid_mu5p375_ctprune_2gpu_handcoded_gb200_nvl4_20261126.json5`<br>`paper_plain_hybrid_mu5p375_ctprune_2gpu_sql_gb200_nvl4_20261126.json5` | Figure 12a, Figure 12b, text |
| GB200 NVL4 | plain_uncomp_ctnoprune | `paper_plain_uncomp_ctnoprune_handcoded_np14_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctnoprune_handcoded_np28_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctnoprune_handcoded_np4_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctnoprune_handcoded_np56_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctnoprune_handcoded_np8_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctnoprune_sql_gb200_nvl4_20261126.json5` | Figure 7b, Figure 9a, Figure 9b, text |
| GB200 NVL4 | plain_uncomp_ctprune | `paper_plain_uncomp_ctprune_handcoded_np14_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctprune_handcoded_np28_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctprune_handcoded_np4_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctprune_handcoded_np56_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctprune_handcoded_np8_gb200_nvl4_20261126.json5`<br>`paper_plain_uncomp_ctprune_sql_gb200_nvl4_20261126.json5` | Figure 7b, Figure 9a, Figure 9b, text |

## Load configurations

These configurations made the loads that the compression plans were made from
(see `CALIBRATION.md`):

- `configs/paper_recording_hybrid_prune_handcoded_gb200_nvl4_20261111.json5`
- `configs/paper_recording_hybrid_prune_handcoded_b200_20261117.json5`
- `configs/paper_recording_hybrid_prune_nvl4profile_handcoded_gb200_devkit_20261114.json5`

## Not covered by this branch

- Figure 4 (decompression microbenchmark): `CALIBRATION.md` has the
  measurement method, but there are no configurations for the figure.
- Figure 5 (pruning transfer): a separate microbenchmark.
- Figure 6 (compression ratios by layout): other dataset layouts.
- Figure 7a, the DuckDB and Sirius bars: baselines. The GQE bars are covered.
- The interconnect bandwidth was measured with nvbandwidth, see `CALIBRATION.md` for details.
