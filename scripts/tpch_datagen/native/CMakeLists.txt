# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Arrow CONFIG REQUIRED)
find_package(Parquet CONFIG REQUIRED)

# Find the supplied PyArrow headers and library without importing PyArrow in the
# build interpreter. An isolated interpreter can use the base installation.
find_path(PYARROW_INCLUDE_DIR arrow/python/pyarrow.h
          HINTS "${Python_SITEARCH}/pyarrow/include"
                "${Python_STDLIB}/site-packages/pyarrow/include" REQUIRED)
find_library(
  TPCH_ARROW_PYTHON_LIBRARY
  NAMES arrow_python
  HINTS "${PYARROW_INCLUDE_DIR}/.." REQUIRED)

python_add_library(_gqe_tpch_parquet MODULE WITH_SOABI _parallel_parquet.cpp)
target_include_directories(_gqe_tpch_parquet PRIVATE "${PYARROW_INCLUDE_DIR}")
target_link_libraries(
  _gqe_tpch_parquet PRIVATE pybind11::headers Parquet::parquet_shared
                            Arrow::arrow_shared "${TPCH_ARROW_PYTHON_LIBRARY}")
set_target_properties(
  _gqe_tpch_parquet PROPERTIES INSTALL_RPATH
                               "$ORIGIN/../pyarrow;$ORIGIN/../../..")
# The package build installs under gqe_bench/_artifacts; the Python extension
# belongs in the enclosing gqe_bench package for wheel and editable installs.
install(TARGETS _gqe_tpch_parquet LIBRARY DESTINATION ..)
