// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include <arrow/io/file.h>
#include <arrow/python/pyarrow.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/thread_pool.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <parquet/file_reader.h>
#include <parquet/properties.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace {
void check(const arrow::Status& status)
{
  if (!status.ok()) {
    py::gil_scoped_acquire acquire;
    arrow::py::internal::check_status(status);
    throw py::error_already_set();
  }
}

template <typename T>
T unwrap(arrow::Result<T> result)
{
  check(result.status());
  return std::move(result).ValueOrDie();
}

using Pool               = arrow::internal::ThreadPool;
using Sink               = arrow::io::FileOutputStream;
using Writer             = parquet::arrow::FileWriter;
using Reader             = parquet::arrow::FileReader;
using WriterBuilder      = parquet::WriterProperties::Builder;
using ArrowWriterBuilder = parquet::ArrowWriterProperties::Builder;
using Generator          = arrow::AsyncGenerator<std::shared_ptr<arrow::RecordBatch>>;
using BatchFuture        = arrow::Future<std::shared_ptr<arrow::RecordBatch>>;
}  // namespace

PYBIND11_MODULE(_gqe_tpch_parquet, module)
{
  if (arrow::py::import_pyarrow() < 0) throw py::error_already_set();

  py::class_<Pool, std::shared_ptr<Pool>>(module, "ThreadPool")
    .def_static("make", [](int threads) { return unwrap(Pool::Make(threads)); })
    .def(
      "shutdown",
      [](Pool& pool, bool wait) { check(pool.Shutdown(wait)); },
      py::arg("wait"),
      py::call_guard<py::gil_scoped_release>());

  py::enum_<parquet::Compression::type>(module, "Compression")
    .value("SNAPPY", parquet::Compression::SNAPPY);

  py::class_<parquet::WriterProperties, std::shared_ptr<parquet::WriterProperties>>(
    module, "WriterProperties");
  py::class_<WriterBuilder>(module, "WriterPropertiesBuilder")
    .def(py::init<>())
    .def("disable_dictionary",
         py::overload_cast<>(&WriterBuilder::disable_dictionary),
         py::return_value_policy::reference_internal)
    .def("compression",
         py::overload_cast<parquet::Compression::type>(&WriterBuilder::compression),
         py::return_value_policy::reference_internal)
    .def("max_row_group_length",
         &WriterBuilder::max_row_group_length,
         py::return_value_policy::reference_internal)
    .def("build", &WriterBuilder::build);

  py::class_<parquet::ArrowWriterProperties, std::shared_ptr<parquet::ArrowWriterProperties>>(
    module, "ArrowWriterProperties");
  py::class_<ArrowWriterBuilder>(module, "ArrowWriterPropertiesBuilder")
    .def(py::init<>())
    .def("store_schema",
         &ArrowWriterBuilder::store_schema,
         py::return_value_policy::reference_internal)
    .def("set_use_threads",
         &ArrowWriterBuilder::set_use_threads,
         py::return_value_policy::reference_internal)
    .def(
      "set_executor",
      [](ArrowWriterBuilder& builder, Pool& pool) { return builder.set_executor(&pool); },
      py::return_value_policy::reference_internal,
      py::keep_alive<1, 2>())
    // Arrow stores a raw executor pointer. Properties retain the builder/pool.
    .def("build", &ArrowWriterBuilder::build, py::keep_alive<0, 1>());

  py::class_<Sink, std::shared_ptr<Sink>>(module, "FileOutputStream")
    .def_static(
      "open",
      [](const std::string& path) { return unwrap(Sink::Open(path)); },
      py::call_guard<py::gil_scoped_release>())
    .def(
      "close", [](Sink& sink) { check(sink.Close()); }, py::call_guard<py::gil_scoped_release>());

  py::class_<Writer>(module, "FileWriter")
    .def_static(
      "open",
      [](py::handle schema,
         const std::shared_ptr<Sink>& sink,
         const std::shared_ptr<parquet::WriterProperties>& properties,
         const std::shared_ptr<parquet::ArrowWriterProperties>& arrow_properties) {
        auto native_schema = unwrap(arrow::py::unwrap_schema(schema.ptr()));
        py::gil_scoped_release release;
        return unwrap(Writer::Open(
          *native_schema, arrow::default_memory_pool(), sink, properties, arrow_properties));
      },
      py::keep_alive<0, 2>(),
      py::keep_alive<0, 4>())
    .def(
      "new_buffered_row_group",
      [](Writer& writer) { check(writer.NewBufferedRowGroup()); },
      py::call_guard<py::gil_scoped_release>())
    .def("write_record_batch",
         [](Writer& writer, py::handle batch) {
           auto native_batch = unwrap(arrow::py::unwrap_batch(batch.ptr()));
           py::gil_scoped_release release;
           check(writer.WriteRecordBatch(*native_batch));
         })
    .def(
      "close",
      [](Writer& writer) { check(writer.Close()); },
      py::call_guard<py::gil_scoped_release>());

  py::class_<parquet::ArrowReaderProperties>(module, "ArrowReaderProperties")
    .def(py::init<>())
    .def("set_use_threads", &parquet::ArrowReaderProperties::set_use_threads)
    .def("set_pre_buffer", &parquet::ArrowReaderProperties::set_pre_buffer);
  py::class_<parquet::ParquetFileReader>(module, "ParquetFileReader")
    .def("close", &parquet::ParquetFileReader::Close, py::call_guard<py::gil_scoped_release>());
  py::class_<parquet::arrow::FileReaderBuilder>(module, "FileReaderBuilder")
    .def(py::init<>())
    .def(
      "open_file",
      [](parquet::arrow::FileReaderBuilder& builder, const std::string& path) {
        check(builder.OpenFile(path));
      },
      py::call_guard<py::gil_scoped_release>())
    .def("properties",
         &parquet::arrow::FileReaderBuilder::properties,
         py::return_value_policy::reference_internal)
    .def(
      "build",
      [](parquet::arrow::FileReaderBuilder& builder) {
        return std::shared_ptr<Reader>(unwrap(builder.Build()));
      },
      py::call_guard<py::gil_scoped_release>());
  py::class_<Reader, std::shared_ptr<Reader>>(module, "FileReader")
    .def("parquet_reader", &Reader::parquet_reader, py::return_value_policy::reference_internal)
    .def(
      "get_record_batch_generator",
      [](const std::shared_ptr<Reader>& reader,
         const std::vector<int>& groups,
         const std::vector<int>& columns,
         Pool& pool,
         int64_t readahead) {
        return unwrap(reader->GetRecordBatchGenerator(reader, groups, columns, &pool, readahead));
      },
      py::keep_alive<0, 1>(),
      py::keep_alive<0, 4>(),
      py::call_guard<py::gil_scoped_release>());

  py::class_<Generator>(module, "RecordBatchGenerator")
    .def(
      "__call__",
      [](Generator& generator) { return generator(); },
      py::keep_alive<0, 1>(),
      py::call_guard<py::gil_scoped_release>());
  py::class_<BatchFuture>(module, "RecordBatchFuture")
    .def("result", [](const BatchFuture& future) -> py::object {
      std::shared_ptr<arrow::RecordBatch> batch;
      {
        py::gil_scoped_release release;
        batch = unwrap(future.result());
      }
      if (!batch) return py::none();
      auto* wrapped = arrow::py::wrap_batch(batch);
      if (!wrapped) throw py::error_already_set();
      return py::reinterpret_steal<py::object>(wrapped);
    });
}
