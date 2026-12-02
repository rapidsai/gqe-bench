# Decompression throughput benchmark

This workflow measures compression ratio and decompression throughput on real TPC-H columns using
GQE's CLI/server execution path.

## Ownership

GQE owns the engine behavior and the per-buffer `Decompressing data` / `chars` / `offsets` NVTX
ranges in `src/storage/compression.cpp`. A range encloses one buffer's decode work and excludes data
loading and the downstream `COUNT` operator. This workflow needs a GQE that has them
(Devtech-Compute/gqe!723).

gqe-bench owns the benchmark workflow:

- `gqe-decompression-extract` materializes each source column as a one-column parquet table.
- `gqe-decompression-bench` generates DDL and `COUNT(col)` SQL, starts the normal
  node-manager/task-manager/CLI stack, and runs each valid format/backend pair.
- `gqe-decompression-report` scopes CUPTI kernel and hardware mem-decompress activities to the
  engine NVTX range, unions overlapping intervals, and writes raw and p50 CSV files.

No kernel-name classification is used. ANS and every other SM decoder are captured because all
kernel activities overlapping a buffer range are clipped to it and included. DE activity is read from
CUPTI mem-decompress records. H2D staging occurs before the range and is intentionally excluded.

CLI/server uses `shared_segment_memory` storage because process-local `device_memory` descriptors
cannot cross from the node manager to a task manager. Compressed bytes are copied to a device
staging buffer and synchronized before the decompression range, so that H2D is not in decode TP.

## Run

First extract columns. Reusing an existing extracted directory and manifest is supported.

```bash
gqe-decompression-extract \
  --dataset-dir /data/tpch/sf1k_id64_clustered_by_month \
  --output-dir /output/cr_tp/data
```

Then run the CLI benchmark and build its reports.

```bash
gqe-decompression-bench \
  --data-dir /output/cr_tp/data \
  --output-dir /output/cr_tp/cli \
  --repeat 5
```

No environment setup is required. `gqe-decompression-bench` fills in what a decode measurement
needs before it starts a server, and leaves alone anything already set in the environment:

| Variable | Filled with | Why |
| --- | --- | --- |
| `NVSHMEM_DISABLE_CUDA_VMM` | `true` | Left unset, NVSHMEM builds its symmetric heap through CUDA VMM and the engine's memory pool lands in VMM-mapped memory. The hardware decompression engine cannot write there, so **every DE decode fails with nvCOMP `code=12`** while the same buffers decode correctly on the SM. |
| `GQE_MAX_QUERY_MEMORY`, `GQE_INITIAL_QUERY_MEMORY` | 90% of GPU 0's total memory | The engine otherwise derives the pool from *free* memory, which moves between runs and makes throughput depend on what touched the GPU first. |
| `NVSHMEM_SYMMETRIC_SIZE` | pool x 1.01 | The symmetric heap has to hold the pool plus NVSHMEM's own bookkeeping. |
| `RLIMIT_MEMLOCK` | unlimited | NVSHMEM pins host memory; the default 64 KiB ceiling is far too low. |

Setting any of these yourself overrides the default, and the run prints which values it filled in
and which it inherited. The `code=12` failure is worth spelling out because it surfaces as an
opaque nvCOMP error at query time, long after the misconfiguration.

The runner fixes the measurement topology to one GPU, one worker, one partition, shared-memory
storage, and no overlap. Repetition zero is warmup. The supported matrix is:

- LZ4 and Snappy: `auto`, `de`, and `sm`. On a GPU with no hardware decompression engine (for example RTX PRO 6000) the `de` backend is detected and skipped, and `--backends de` is rejected.
- Bitpacking: `sm`
- all other formats: `auto`

Use `--formats`, `--backends`, and `--queries` for a smoke subset. For example:

```bash
gqe-decompression-bench \
  --data-dir /output/cr_tp/data \
  --output-dir /output/cr_tp/cli-smoke \
  --queries tpch_lineitem_l_tax tpch_lineitem_l_orderkey \
  --formats ans --backends auto --repeat 3
```

Existing run databases are not replaced unless `--force` is passed.

Four options change how the data is compressed and stored for the run; none of them is set by default:

| Option | Effect |
| --- | --- |
| `--use-cpu-compression` | Compress LZ4 on the CPU (LZ4HC) instead of on the GPU. Only LZ4 supports it, so `--formats` defaults to `lz4` and any other format is an error. |
| `--compression-level 1-12` | The LZ4 CPU compression level. It only takes effect with `--use-cpu-compression`. |
| `--zone-map-partition-size N` | Rows per compressed slice, so that the buffers match what the engine stores. The default is gqe-bench's 200000; a calibration uses 10000000. |
| `--shmem-policy {single_arena_unplaced,per_node_arenas_bound_overflow}` | The layout of the shared memory segment: one unplaced arena, gqe-bench's default, or one arena per NUMA node. The policy decides where the pages of the host copy sit, so it changes the host-to-device bandwidth that `h2d_transfers` records. |

LZ4 compressed on the CPU reaches a higher compression ratio than LZ4 compressed on the GPU, and
its decode throughput at the same ratio differs. A calibration for sweeps that use
`use_cpu_compression` therefore measures LZ4 with `--use-cpu-compression --compression-level 12` and
every other format without it, in separate runs whose databases the generator merges:

```bash
gqe-decompression-bench --data-dir /output/cr_tp/data --output-dir /output/cr_tp/gpu \
  --formats ans bitcomp bitpacking cascaded snappy \
  --zone-map-partition-size 10000000 --shmem-policy per_node_arenas_bound_overflow --repeat 7
gqe-decompression-bench --data-dir /output/cr_tp/data --output-dir /output/cr_tp/lz4hc \
  --formats lz4 --backends de sm --use-cpu-compression --compression-level 12 \
  --zone-map-partition-size 10000000 --shmem-policy per_node_arenas_bound_overflow --repeat 7
```

The report step writes `cr_tp_raw_samples.csv`, `cr_tp_p50.csv` and `cr_tp.db3` to `<output-dir>/report`. `cr_tp.db3` holds the raw samples as the SQLite table `raw_samples` (the columns of the CSV, throughput in GiB/s) every host-to-device copy CUPTI recorded as `h2d_transfers`, and the conditions of the runs as the one-row `run_info`: the GPU's product name, the hosts, the first and last date, the GQE revision and the zone map partition size. The runs must all measure one GPU. It is the input of GQE's `scripts/calibration/build_calibration_tables.py`, which derives a GPU's decode-throughput tables, copy bandwidth and SM advantage from it and takes the GPU name and the header of the generated tables from `run_info`.

## Metric

For each measured repetition and column buffer:

```text
throughput GiB/s = uncompressed bytes / union(scoped GPU activity intervals) / 2^30
```

String character and offset buffers are reported separately. A buffer that GQE stored raw has no
decode throughput. A compressed buffer with no scoped CUPTI activity is a hard report failure.
A buffer whose range overlaps another buffer's is reported as `overlapping_ranges` with no
throughput: the engine decoded them concurrently, so an activity inside the overlap belongs to
neither range alone. That cannot happen while the engine synchronizes between buffers, and the
check exists so that removing that synchronization surfaces here instead of quietly shifting the
numbers.
