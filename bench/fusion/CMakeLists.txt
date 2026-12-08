# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
find_package(CUDAToolkit REQUIRED)
find_package(cufftdx REQUIRED CONFIG PATHS "${mathdx_DIR}/../cufftdx")
find_package(Python3 3.14 COMPONENTS Interpreter Development.Module REQUIRED)
pybind11_add_module(_fusion_gpu MODULE gpu.cc spatial_contrast_reference.cu pctclip_sort.cu abs_max.cu min_max_mean.cu min_schedules.cu)
target_link_libraries(_fusion_gpu PRIVATE holonp holotask CUDA::cuda_driver)
target_include_directories(_fusion_gpu PRIVATE ${PROJECT_SOURCE_DIR}/src/holotask/src/syncs)
target_compile_definitions(_fusion_gpu PRIVATE FUSION_CUFFTDX_VERSION="${cufftdx_VERSION}")
if(ENABLE_TESTING)
    add_test(NAME FusionCorpus COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_corpus.py")
    set_tests_properties(FusionCorpus PROPERTIES LABELS fast)
    add_test(NAME FusionCooperativeHosts COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/test_hosts.py" "$<TARGET_FILE_DIR:_fusion_gpu>")
    set_tests_properties(FusionCooperativeHosts PROPERTIES LABELS gpu TIMEOUT 180
        RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}")
endif()
