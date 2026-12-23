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
    recording_name_test.cc
    average_image_test.cc
    graph_builder_failure_test.cc
    graph_builder_timing_test.cc
    cut_geometry_test.cc
    logger_test.cc
    ../../src/holovibes/src/logger.cc
    signal_history_test.cc
    signal_history_dispatcher_test.cc
    settings_test.cc
    settings_file_service_test.cc
    source_info_reader_test.cc
    theme_test.cc
    update_checker_test.cc
    ../../src/holovibes/src/pipeline/validation.cc
    ../../src/holovibes/src/pipeline/manager.cc
    ../../src/holovibes/src/tasks/sinks/display_tensor.cc
    ../../src/holovibes/src/tasks/sinks/display_signal_history.cc
    ../../src/holovibes/src/tasks/sinks/display_zernike_coefficients.cc
    ../../src/holovibes/src/ui/widgets/tensor_display_widget.cc
    ../../src/holovibes/src/ui/widgets/slice_navigation_overlay.cc
    ../../src/holovibes/src/ui/widgets/zernike_history_widget.cc
    ../../src/holovibes/src/tasks/sinks/average_image.cc
    ../../src/holovibes/src/pipeline/settings.cc
    ../../src/holovibes/src/pipeline/graph_builder_tracer.cc
    ../../src/holovibes/src/pipeline/graph_builder.cc
    ../../src/holovibes/src/pipeline/graph_builder_tasks.cc
    ../../src/holovibes/src/pipeline/cut_geometry.cc
    ../../src/holovibes/src/settings_loader.cc
    ../../src/holovibes/src/ui/graph_visualizer_widget.cc
    ../../src/holovibes/src/ui/pipeline_queue_estimator.cc
    ../../src/holovibes/src/ui/settings_browser_widget.cc
    ../../src/holovibes/src/ui/recording_name.cc
    ../../src/holovibes/src/ui/widgets/export_widget.cc
    ../../src/holovibes/src/ui/widgets/auto_focus_widget.cc
    ../../src/holovibes/src/ui/widgets/image_rendering_widget.cc
    ../../src/holovibes/src/ui/widgets/view_widget.cc
    ../../src/holovibes/src/ui/settings_file_service.cc
    ../../src/holovibes/src/ui/settings_file_ui_state.cc
    ../../src/holovibes/src/ui/source_info_reader.cc
    ../../src/holovibes/src/ui/theme.cc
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
    holofile
    holonp
    numpy
    nlohmann_json::nlohmann_json
    GTest::gtest_main
    holoflow_event
    Qt6::Core
    Qt6::Widgets
    Qt6::Gui
    Qt6::Network
    Qt6::OpenGL
    Qt6::OpenGLWidgets
    Qt6::SvgWidgets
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

string(JOIN ":" live_focus_tests
    "ManagerFocusTest.*"
    "GraphBuilderTest.LiveFocusReachesPreviewAcrossCaoAndBothFlatfields"
    "GraphBuilderTest.LiveFresnelOnOddRectanglesMatchesDoublePrecision"
)
holoflow_discover_tests(${TARGET}
    LABELS fast
    TIMEOUT 15
    FILTER "-${live_focus_tests}"
)
holoflow_discover_tests(${TARGET}
    LABELS gpu
    RESOURCE_LOCK holoflow_gpu
    TIMEOUT 60
    FILTER "${live_focus_tests}"
)

