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

set(TARGET holovibes_test)

set(SOURCES
    graph_builder_failure_test.cc
    graph_builder_timing_test.cc
    oct_geometry_test.cc
    oct_pipeline_test.cc
    oct_session_test.cc
    logger_test.cc
    ../../src/holovibes/src/logger.cc
    signal_history_test.cc
    signal_history_dispatcher_test.cc
    settings_test.cc
    update_checker_test.cc
    ../../src/holovibes/src/pipeline/validation.cc
    ../../src/holovibes/src/pipeline/settings.cc
    ../../src/holovibes/src/pipeline/graph_builder_tracer.cc
    ../../src/holovibes/src/pipeline/graph_builder.cc
    ../../src/holovibes/src/pipeline/graph_builder_tasks.cc
    ../../src/holovibes/src/pipeline/oct_contrast.cc
    ../../src/holovibes/src/pipeline/oct_geometry.cc
    ../../src/holovibes/src/pipeline/oct_pipeline.cc
    ../../src/holovibes/src/pipeline/oct_session.cc
    ../../src/holovibes/src/tasks/sinks/oct_volume.cc
    ../../src/holovibes/src/settings_loader.cc
    ../../src/holovibes/src/ui/update_checker.cc
    ../../src/holovibes/src/ui/widgets/signal_history.cc
    ../../src/holovibes/src/ui/widgets/signal_history_dispatcher.cc
)

add_executable(${TARGET} ${SOURCES})

target_include_directories(${TARGET}
    PRIVATE
    ${CMAKE_SOURCE_DIR}/src/holovibes/src
)

target_link_libraries(${TARGET}
    PRIVATE
    project_options
    curaii
    holofile
    holoflow
    holotask
    holonp
    nlohmann_json::nlohmann_json
    GTest::gtest_main
    Qt6::Core
    Qt6::Network
)

if(TARGET holoflow_ffmpeg)
    target_link_libraries(${TARGET} PRIVATE holoflow_ffmpeg)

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

holoflow_discover_tests(${TARGET}
    LABELS fast
    TIMEOUT 10
)

