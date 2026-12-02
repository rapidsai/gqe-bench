# Calibration and compression plans

## Calibration tables

GQE selects compression formats with calibration tables
(`src/optimizer/calibration_tables_<profile>.cpp` in GQE). The configurations
name a table with `auto_compression_profile`. The method is in
`docs/tuning/automatic-compression-calibration.md` in GQE.

### Measurements

Run in the container, in this repository, on the system of the table:

```bash
gqe-decompression-extract --dataset-dir <dataset> --output-dir <out>/data

# GPU-compressed formats
numactl --membind=<NUMA nodes with CPUs> gqe-decompression-bench --data-dir <out>/data \
  --output-dir <out>/gpu --zone-map-partition-size 10000000 \
  --shmem-policy per_node_arenas_bound_overflow --repeat 7 \
  --formats ans bitcomp bitpacking cascaded snappy
gqe-decompression-report --runs-dir <out>/gpu/runs --manifest <out>/data/dataset_manifest.csv \
  --output-dir <out>/gpu/report

# LZ4 compressed on the CPU at level 12, decoded on the decompression engine and on the SMs
numactl --membind=<NUMA nodes with CPUs> gqe-decompression-bench --data-dir <out>/data \
  --output-dir <out>/lz4hc --zone-map-partition-size 10000000 \
  --shmem-policy per_node_arenas_bound_overflow --repeat 7 \
  --formats lz4 --backends de sm --use-cpu-compression --compression-level 12
gqe-decompression-report --runs-dir <out>/lz4hc/runs --manifest <out>/data/dataset_manifest.csv \
  --output-dir <out>/lz4hc/report
```

Each report directory has a `cr_tp.db3`. The paper's measurements used earlier
revisions of GQE with the same method.

### Tables

The tables use the p50 of T_DE / T_SM as the SM advantage (`build_p50.py`).
`scripts/calibration/build_p50.py` differs from
`scripts/calibration/build_calibration_tables.py` only in line 269.

Run in GQE, with a Python whose SQLite has `percentile_cont`:

| Table | Command |
|---|---|
| `b200` | `python3 scripts/calibration/build_p50.py <out>/gpu/report/cr_tp.db3 <out>/lz4hc/report/cr_tp.db3 --profile b200 --calibrated-on "NVIDIA B200" --output-dir <dir>` |
| `gb200` | `python3 scripts/calibration/build_p50.py <out>/gpu/report/cr_tp.db3 <out>/lz4hc/report/cr_tp.db3 --profile gb200 --calibrated-on "NVIDIA GB200" --sm-formats ans,bitcomp,bitpacking,cascaded,snappy,lz4 --output-dir <dir>` |
| `gb200_devkit` | `python3 scripts/calibration/build_p50.py <out>/gpu/report/cr_tp.db3 <out>/lz4hc/report/cr_tp.db3 --profile gb200_devkit --calibrated-on "NVIDIA GB200" --output-dir <dir>` |

Our GB200 NVL4 table was made from one report that merged the GPU and LZ4 runs.

## Interconnect bandwidth

The interconnect bandwidths in the paper's text are one GPU's host-to-device
copy bandwidth, measured with [nvbandwidth](https://github.com/NVIDIA/nvbandwidth)
(`host_to_device_memcpy_ce`). Run on the system, with only one GPU copying and
the process bound to the NUMA node of that GPU's Grace CPU:

```bash
numactl --cpunodebind=<node> --membind=<node> nvbandwidth \
  -t host_to_device_memcpy_ce -b <buffer MiB> --disableAffinity
```

## Compression plans

The configurations with `compression_format_plan_path` load a plan from
`plans/`. Each plan was made from the database of a load configuration
(`configs/paper_recording_*.json5`) with a planner of GQE
(`docs/storage-aware-compression.md`).

The loads were recorded with an earlier revision of GQE. The experiments use
the plans in `plans/`. A load on this branch can give different plans.

Run in GQE, with the database of the load configuration of the same name:

`plans/de_only_mu4p5_gb200_nvl4_20261117/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_handcoded_gb200_nvl4_20261111.db3 --calibration-source src/optimizer/calibration_tables_gb200.cpp --bandwidth-gibps 197.0767 --sm-factor 4.5 --de-only --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/de_only_mu4p5_gb200_nvl4_20261117
```

`plans/golap_ratio_b200_20261118/plan.json`:

```bash
python3 scripts/storage_aware/golap_plan.py --load-db paper_recording_hybrid_prune_handcoded_b200_20261117.db3 --objective ratio --calibration-source src/optimizer/calibration_tables_b200.cpp --bandwidth-gibps 51.8881 --output-dir plans/golap_ratio_b200_20261118
```

`plans/golap_scan_b200_20261121/plan.json`:

```bash
python3 scripts/storage_aware/golap_plan.py --load-db paper_recording_hybrid_prune_handcoded_b200_20261117.db3 --objective scan --calibration-source src/optimizer/calibration_tables_b200.cpp --bandwidth-gibps 51.8881 --output-dir plans/golap_scan_b200_20261121
```

`plans/hybrid_mu45_gb200_devkit_20261117/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_nvl4profile_handcoded_gb200_devkit_20261114.db3 --calibration-source src/optimizer/calibration_tables_gb200_devkit.cpp --bandwidth-gibps 347.4452 --sm-factor 4.5 --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/hybrid_mu45_gb200_devkit_20261117
```

`plans/hybrid_mu4p5_b200_20261117/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_handcoded_b200_20261117.db3 --calibration-source src/optimizer/calibration_tables_b200.cpp --bandwidth-gibps 51.8881 --sm-factor 4.5 --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/hybrid_mu4p5_b200_20261117
```

`plans/hybrid_mu4p5_gb200_nvl4_20261116/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_handcoded_gb200_nvl4_20261111.db3 --calibration-source src/optimizer/calibration_tables_gb200.cpp --bandwidth-gibps 197.0767 --sm-factor 4.5 --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/hybrid_mu4p5_gb200_nvl4_20261116
```

`plans/hybrid_mu5p375_2gpu_gb200_nvl4_20261116/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_handcoded_gb200_nvl4_20261111.db3 --calibration-source src/optimizer/calibration_tables_gb200.cpp --bandwidth-gibps 170.2085 --sm-factor 5.375 --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/hybrid_mu5p375_2gpu_gb200_nvl4_20261116
```

`plans/sm_only_mu4p5_gb200_nvl4_20261117/plan.json`:

```bash
python3 scripts/storage_aware/pipelined_milp.py plan-units --load-db paper_recording_hybrid_prune_handcoded_gb200_nvl4_20261111.db3 --calibration-source src/optimizer/calibration_tables_gb200.cpp --bandwidth-gibps 197.0767 --sm-factor 4.5 --sm-only --pool-gib 443.0 --reserve-gib 13.0 --mip-rel-gap 0.0001 --output-dir plans/sm_only_mu4p5_gb200_nvl4_20261117
```

