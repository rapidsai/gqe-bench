/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cupti_activity.h>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace gqe_bench::cupti {

namespace detail {
class activity_profiler_impl;
}  // namespace detail

/** @brief Half-open time interval used by the internal merge / sum-duration helpers. */
struct event_interval {
  int64_t start_ns;
  int64_t end_ns;
};

/** @brief A GPU kernel activity record: half-open `[start_ns, end_ns)` interval and kernel name. */
struct kernel_event {
  int64_t start_ns;
  int64_t end_ns;
  std::string name;
};

/** @brief A memcpy activity record: half-open `[start_ns, end_ns)` interval and
 * `CUpti_ActivityMemcpyKind` discriminator. */
struct memcpy_event {
  int64_t start_ns;
  int64_t end_ns;
  uint8_t kind;  // CUpti_ActivityMemcpyKind
  uint64_t bytes;
};

/** @brief An NVTX marker activity record: half-open `[start_ns, end_ns)` interval and marker name.
 */
struct marker_event {
  int64_t start_ns;
  int64_t end_ns;
  std::string name;
};

/** @brief A mem-decompress activity record: half-open `[start_ns, end_ns)` interval. Observed only
 * on GB200 hardware. */
struct mem_decompress_event {
  int64_t start_ns;
  int64_t end_ns;
  // The number of bytes to be read and decompressed in the batch operation.
  uint64_t source_bytes;
};

/** @brief Container for activity records of every kind captured during one measurement window. */
struct activity_records {
  std::vector<kernel_event> kernels;
  std::vector<memcpy_event> memcopies;
  std::vector<marker_event> markers;
  std::vector<mem_decompress_event> mem_decompress;
};

/** @brief Activity time breakdown across the categories computed by
 * `activity_profiler::get_time_breakdown`. */
struct time_breakdown {
  double in_memory_read_task_s;
  double compute_kernel_s;
  double io_kernel_s;
  double memcpy_s;
  double mem_decompress_s;
  double merged_io_activity_s;
};

/**
 * @brief CUPTI Activity API session.
 *
 * Captures GPU execution events (kernels, memcpy, NVTX markers) as
 * timestamped records within a user-defined measurement window.
 *
 * Only one activity_session may exist at a time (process-global callbacks).
 *
 * Usage:
 *   activity_profiler profiler({CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
 *                               CUPTI_ACTIVITY_KIND_MARKER});
 *   profiler.start();
 *   // ... GPU work ...
 *   auto records = profiler.stop();
 *   auto time_breakdown = profiler.get_time_breakdown(records);
 */
class activity_profiler {
 public:
  /**
   * @brief Construct and enable the session.
   *
   * Registers CUPTI buffer callbacks and enables the requested activity kinds.
   * Equivalent to setup() in user_range_profiler.
   *
   * The default kinds include CUPTI_ACTIVITY_KIND_RUNTIME although its records are discarded:
   * without it, CUPTI emits no MEMCPY record for the first memcpy on each newly created thread
   * (the engine spawns worker threads per stage), and reports no dropped records either. Observed
   * with CUPTI 12 and 13 on GB200.
   */
  explicit activity_profiler(std::vector<CUpti_ActivityKind> kinds = {
                               CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                               CUPTI_ACTIVITY_KIND_MEMCPY,
                               CUPTI_ACTIVITY_KIND_MARKER,
                               CUPTI_ACTIVITY_KIND_MEM_DECOMPRESS,
                               CUPTI_ACTIVITY_KIND_RUNTIME});

  /**
   * @brief Destruct and disable the session.
   *
   * Disables all activity kinds and unregisters callbacks.
   * Equivalent to teardown() in user_range_profiler.
   */
  ~activity_profiler();

  activity_profiler(activity_profiler const&)            = delete;
  activity_profiler& operator=(activity_profiler const&) = delete;

  /**
   * @brief Begin a measurement window.
   *
   * Flushes and discards any records accumulated before this call,
   * giving a clean baseline. Equivalent to start() in user_range_profiler.
   */
  void start();

  /**
   * @brief End a measurement window and return collected records.
   *
   * Flushes all pending CUPTI buffers and returns every event captured
   * since start(). Equivalent to stop() in user_range_profiler.
   */
  [[nodiscard]] activity_records stop();

  /**
   * @brief Get the activity time breakdown during the measurement window.
   *
   * Captured activity intervals would be filtered and merged to avoid double counting.
   * (E.g for multiple workers, different in_memory_read_task nvtx markers would overlap, and we
   * only want to calculate the merged duration).
   * The time would then be summed for each type of activity.
   *
   * @param records The activity records captured since the last start().
   * @return The activity time breakdown.
   */
  [[nodiscard]] static time_breakdown get_time_breakdown(
    activity_records& records,
    const std::vector<std::string>& io_kernel_filter_list = {
      "adjust_offsets_kernel", "fused_concatenate", "decompression_kernel"});

 private:
  std::unique_ptr<detail::activity_profiler_impl> _impl;
};

}  // namespace gqe_bench::cupti
