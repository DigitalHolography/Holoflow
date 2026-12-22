# Copyright 2026 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(TARGET holonp_test)

find_package(Python3 COMPONENTS Interpreter REQUIRED) # Generates each expected output once per build tree.

# abs_test.cu is compiled by NVCC (host code only, no kernels) so that the
# linker correctly resolves device code from the holonp static library.
set(SOURCES
    abs_test.cu
    add_test.cu
    arange_test.cu
    argmax_test.cu
    asarray_test.cu
    ascontiguousarray_test.cu
    concatenate_test.cu
    conj_test.cu
    cooperative_test.cc
    copy_test.cu
    complexity_test.cu
    divide_test.cu
    edge_cases_test.cu
    empty_test.cu
    equal_test.cu
    exp_test.cu
    fft2_test.cu
    fft_test.cu
    fftshift_test.cu
    irfft2_test.cu
    irfft_test.cu
    max_test.cu
    matmul_test.cu
    mean_test.cu
    meshgrid_test.cu
    min_test.cu
    new_ops_test.cu
    multiply_test.cu
    reshape_test.cu
    rfft2_test.cu
    rfft_test.cu
    slice_test.cu
    square_test.cu
    subtract_test.cu
    transpose_test.cu
    where_test.cu
    zeros_test.cu
    support/reference_ops.cc
    support/python_oracle.cc
    support/tensor_test_buffer.cc
    support/sync_task_runner.cc
)

add_executable(${TARGET} ${SOURCES})

target_include_directories(${TARGET}
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/support
)

set(HOLONP_ORACLE_CACHE_DIR "${CMAKE_CURRENT_BINARY_DIR}/oracle_cache" CACHE PATH
    "Directory for generated NumPy reference fixtures")

target_compile_definitions(${TARGET}
    PRIVATE
    "HOLONP_TEST_ORACLE_SCRIPT=\"${CMAKE_CURRENT_SOURCE_DIR}/python/oracle.py\""
    "HOLOFLOW_TEST_PYTHON_EXECUTABLE=\"${Python3_EXECUTABLE}\""
    "HOLONP_ORACLE_CACHE_DIR=\"${HOLONP_ORACLE_CACHE_DIR}\""
)

target_link_libraries(${TARGET}
    PRIVATE
    holonp
    GTest::gtest_main
)

holoflow_discover_tests(${TARGET}
    LABELS gpu
    TIMEOUT 120
    BATCH_TIMEOUT 180
    RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}"
)
