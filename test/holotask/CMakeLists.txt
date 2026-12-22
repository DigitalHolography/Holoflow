# Copyright 2025 Digital Holography Foundation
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

set(TARGET holotask_test)

set(SOURCES
    angular_spectrum_test.cu
    conversion_test.cu
    ffmpeg_sink_test.cc
    flatfield_test.cu
    filter2d_test.cu
    fresnel_diffraction_test.cu
    headless_nodes_test.cu
    holofile_sink_test.cc
    production_pipeline_test.cu
    npyfile_sink_test.cc
    resize_test.cc
    normalize_test.cu
    ordinary_prequeue_test.cc
    pca_test.cu
    pca_pipeline_test.cu
    pct_clip_test.cu
    registration_test.cu
    shack_hartmann_test.cu
    sliding_average_test.cu
    prequeue_test.cu
    spatial_contrast_test.cu
    local_pca_test.cu
    section_cuda_graph_reference_test.cu
    zernike_defocus_z_prop_test.cc
    spectral_cuts_test.cu
    volume_slice_test.cu
    zernike_phase_test.cu
    ../holonp/support/tensor_test_buffer.cc
    ../holonp/support/sync_task_runner.cc
)

add_executable(${TARGET} ${SOURCES})

if(EGrabber_FOUND)
    target_sources(${TARGET} PRIVATE camera_buffer_queue_test.cc)
    set_source_files_properties(camera_buffer_queue_test.cc PROPERTIES
        COMPILE_DEFINITIONS HOLOCAM_HAS_EGRABBER
        INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/src/holocam/src"
    )
endif()

target_include_directories(${TARGET}
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../holonp/support
)

target_link_libraries(${TARGET}
    PRIVATE
    holotask
    holonp
    GTest::gtest_main
)

if(TARGET holoflow_ffmpeg)
    target_link_libraries(${TARGET} PRIVATE holoflow_ffmpeg)
endif()

if(TARGET holoflow_ffmpeg)
    get_target_property(FFMPEG_RUNTIME_DLLS holoflow_ffmpeg HOLOFLOW_FFMPEG_RUNTIME_DLLS)
    foreach(FFMPEG_RUNTIME_DLL IN LISTS FFMPEG_RUNTIME_DLLS)
        add_custom_command(TARGET ${TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${FFMPEG_RUNTIME_DLL}"
                "$<TARGET_FILE_DIR:${TARGET}>"
            COMMENT "Copying FFmpeg runtime ${FFMPEG_RUNTIME_DLL}"
        )
    endforeach()
endif()

target_compile_definitions(${TARGET} PRIVATE
    HOLOFLOW_REFERENCE_SPEC="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/section_cuda_graph_reference.json"
)

holoflow_discover_tests(${TARGET}
    LABELS gpu
    TIMEOUT 120
    BATCH_TIMEOUT 300
    RESOURCE_LOCK holoflow_gpu
    FILTER "-*Performance*"
)

# Refresh performance discovery when batching changes the registration order.
holoflow_discover_tests(${TARGET}
    LABELS performance
    TIMEOUT 180
    RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}"
    FILTER "*Performance*"
    PREFIX "performance::"
    DISCOVERY_MODE PRE_TEST
)
