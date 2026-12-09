# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(binary_dir "${root}/build/msvc-multi")
if(NOT EXISTS "${binary_dir}/CMakeCache.txt")
    message(FATAL_ERROR "Configure the msvc-multi preset first")
endif()
if(NOT DEFINED TARGET)
    set(TARGET _fusion_gpu)
endif()
if(NOT "${TARGET}" MATCHES "^_fusion_gpu(_min_dev)?$")
    message(FATAL_ERROR "Expected _fusion_gpu or _fusion_gpu_min_dev")
endif()
file(LOCK "${binary_dir}/fusion-study-build.lock" GUARD PROCESS TIMEOUT 1800)
execute_process(COMMAND "${CMAKE_COMMAND}" --build --preset build-Release --target "${TARGET}"
                WORKING_DIRECTORY "${root}" COMMAND_ERROR_IS_FATAL ANY)
