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
    application_mode_test.cc
    advanced_settings_dialog_test.cc
    clinical_export_widget_test.cc
    lscsi_rendering_visibility_test.cc
    mode_policy_test.cc
    mode_profile_reset_test.cc
    recording_name_test.cc
    graph_builder_failure_test.cc
    graph_builder_timing_test.cc
    logger_test.cc
    ../../src/holovibes/src/logger.cc
    signal_history_test.cc
    signal_history_dispatcher_test.cc
    settings_test.cc
    settings_file_service_test.cc
    source_info_reader_test.cc
    startup_preferences_test.cc
    theme_test.cc
    update_checker_test.cc
    ../../src/holovibes/src/pipeline/validation.cc
    ../../src/holovibes/src/pipeline/settings.cc
    ../../src/holovibes/src/pipeline/batch_planner.cc
    ../../src/holovibes/src/pipeline/graph_builder_tracer.cc
    ../../src/holovibes/src/pipeline/graph_builder.cc
    ../../src/holovibes/src/pipeline/graph_builder_tasks.cc
    ../../src/holovibes/src/settings_loader.cc
    ../../src/holovibes/src/ui/application_mode.cc
    ../../src/holovibes/src/ui/mode_policy.cc
    ../../src/holovibes/src/ui/mode_profile_defaults.cc
    ../../src/holovibes/src/ui/advanced_settings_dialog.cc
    ../../src/holovibes/src/ui/settings_browser_widget.cc
    ../../src/holovibes/src/ui/recording_name.cc
    ../../src/holovibes/src/ui/widgets/export_widget.cc
    ../../src/holovibes/src/ui/widgets/auto_focus_widget.cc
    ../../src/holovibes/src/ui/widgets/image_rendering_widget.cc
    ../../src/holovibes/src/ui/settings_file_service.cc
    ../../src/holovibes/src/ui/settings_file_ui_state.cc
    ../../src/holovibes/src/ui/source_info_reader.cc
    ../../src/holovibes/src/ui/startup_preferences.cc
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
    holoflow
    holotask
    holofile
    holonp
    nlohmann_json::nlohmann_json
    GTest::gtest_main
    Qt6::Core
    Qt6::Widgets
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

