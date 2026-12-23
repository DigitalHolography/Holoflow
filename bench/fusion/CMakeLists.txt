# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
find_package(CUDAToolkit REQUIRED)
find_package(cufftdx REQUIRED CONFIG PATHS "${mathdx_DIR}/../cufftdx")
find_package(Python3 3.14 COMPONENTS Interpreter Development.Module REQUIRED)
add_library(fusion_study_common OBJECT gpu.cc projection_reference.cu oct.cu
    spatial_contrast_reference.cu pctclip_sort.cu abs_max.cu min_max_mean.cu)
target_link_libraries(fusion_study_common PUBLIC holonp holotask CUDA::cuda_driver
    PRIVATE pybind11::module numpy scipy INTERFACE "$<LINK_ONLY:numpy>" "$<LINK_ONLY:scipy>")
target_include_directories(fusion_study_common PRIVATE ${PROJECT_SOURCE_DIR}/src/holotask/src/syncs)
target_compile_definitions(fusion_study_common PRIVATE FUSION_CUFFTDX_VERSION="${cufftdx_VERSION}")
set_target_properties(fusion_study_common PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)

add_library(fusion_study_dx OBJECT fresnel_dx.cu bidirectional.cu pca_chirp_dx.cu)
target_link_libraries(fusion_study_dx PRIVATE curaii cufftdx::cufftdx)
math(EXPR fusion_dx_sm "${FRESNEL_BENCH_CUDA_ARCH} * 10")
target_compile_definitions(fusion_study_dx PRIVATE FUSION_DX_SM=${fusion_dx_sm})
set_target_properties(fusion_study_dx PROPERTIES CUDA_ARCHITECTURES "${FRESNEL_BENCH_CUDA_ARCH}" POSITION_INDEPENDENT_CODE ON)

pybind11_add_module(_fusion_gpu MODULE min_schedules.cu $<TARGET_OBJECTS:fusion_study_dx>)
target_link_libraries(_fusion_gpu PRIVATE fusion_study_common)
set_target_properties(_fusion_gpu PROPERTIES LINKER_LANGUAGE CXX)

set(FUSION_MIN_DEV_DTYPE "" CACHE STRING "Enable a focused Min study build for one dtype")
set_property(CACHE FUSION_MIN_DEV_DTYPE PROPERTY STRINGS "" F32 CF32 U8 U16)
if(FUSION_MIN_DEV_DTYPE)
    if(NOT FUSION_MIN_DEV_DTYPE MATCHES "^(F32|CF32|U8|U16)$")
        message(FATAL_ERROR "FUSION_MIN_DEV_DTYPE must be F32, CF32, U8 or U16")
    endif()
    set(FUSION_MIN_DEV_ARCH "native" CACHE STRING "CUDA architecture for the focused Min schedules")
    string(TOLOWER "${FUSION_MIN_DEV_DTYPE}" dev_dtype)
    pybind11_add_module(_fusion_gpu_min_dev MODULE min_schedules.cu $<TARGET_OBJECTS:fusion_study_dx>)
    target_link_libraries(_fusion_gpu_min_dev PRIVATE fusion_study_common)
    target_compile_definitions(_fusion_gpu_min_dev PRIVATE FUSION_MIN_DEV_DTYPE=${dev_dtype})
    set_target_properties(_fusion_gpu_min_dev PROPERTIES
        EXCLUDE_FROM_ALL TRUE LINKER_LANGUAGE CXX OUTPUT_NAME _fusion_gpu
        CUDA_ARCHITECTURES "${FUSION_MIN_DEV_ARCH}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/min-dev/$<CONFIG>"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/min-dev/$<CONFIG>"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/min-dev/$<CONFIG>")
endif()
if(ENABLE_TESTING)
    add_test(NAME FusionCorpus COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_corpus.py")
    set_tests_properties(FusionCorpus PROPERTIES LABELS fast)
    add_test(NAME FusionPlayground COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_playground.py")
    set_tests_properties(FusionPlayground PROPERTIES LABELS fast)
    add_test(NAME FusionCooperativeHosts COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/test_hosts.py" "$<TARGET_FILE_DIR:_fusion_gpu>")
    set_tests_properties(FusionCooperativeHosts PROPERTIES LABELS gpu TIMEOUT 180
        RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}")

    add_test(NAME FusionV2Archive COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_study.py")
    set_tests_properties(FusionV2Archive PROPERTIES LABELS fast)
    add_test(NAME FusionV2Compiler COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_compiler.py"
        "$<TARGET_FILE_DIR:_fusion_gpu>")
    set_tests_properties(FusionV2Compiler PROPERTIES LABELS gpu TIMEOUT 120
        RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}")
endif()
