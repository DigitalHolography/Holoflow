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

include_guard(GLOBAL)
include(GoogleTest)

function(holoflow_discover_tests TARGET)
    cmake_parse_arguments(
        PARSE_ARGV 1 TEST
        ""
        "TIMEOUT;RESOURCE_LOCK;FILTER;PREFIX;BATCH_TIMEOUT;DISCOVERY_MODE"
        "LABELS"
    )

    if(TEST_BATCH_TIMEOUT AND HOLOFLOW_BATCH_GPU_TESTS)
        set(batch_name "${TEST_PREFIX}${TARGET}")
        string(MAKE_C_IDENTIFIER "${batch_name}" batch_file)
        set(batch_arguments "--gtest_output=xml:${CMAKE_CURRENT_BINARY_DIR}/${batch_file}-$<CONFIG>.gtest.xml")
        if(TEST_FILTER)
            list(APPEND batch_arguments "--gtest_filter=${TEST_FILTER}")
        endif()
        add_test(NAME "${batch_name}" COMMAND ${TARGET} ${batch_arguments}
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        )
        set_tests_properties("${batch_name}" PROPERTIES
            TIMEOUT "${TEST_BATCH_TIMEOUT}"
            LABELS "${TEST_LABELS}"
        )
        if(TEST_RESOURCE_LOCK)
            set_property(TEST "${batch_name}" PROPERTY RESOURCE_LOCK "${TEST_RESOURCE_LOCK}")
        endif()
        return()
    endif()

    if(NOT TEST_TIMEOUT)
        set(TEST_TIMEOUT 60)
    endif()

    set(DISCOVERY_ARGUMENTS
        DISCOVERY_TIMEOUT 30
    )

    if(TEST_DISCOVERY_MODE)
        list(APPEND DISCOVERY_ARGUMENTS DISCOVERY_MODE "${TEST_DISCOVERY_MODE}")
    endif()

    if(TEST_FILTER)
        list(APPEND DISCOVERY_ARGUMENTS TEST_FILTER "${TEST_FILTER}")
    endif()

    if(TEST_PREFIX)
        list(APPEND DISCOVERY_ARGUMENTS TEST_PREFIX "${TEST_PREFIX}")
    endif()

    if(TEST_RESOURCE_LOCK MATCHES ";")
        # Older GoogleTest modules split list-valued properties during discovery.
        string(MAKE_C_IDENTIFIER "${TARGET}_${TEST_PREFIX}" test_group)
        set(test_list "${test_group}_TESTS")
        gtest_discover_tests(${TARGET}
            ${DISCOVERY_ARGUMENTS}
            TEST_LIST "${test_list}"
            PROPERTIES TIMEOUT "${TEST_TIMEOUT}" LABELS "${TEST_LABELS}"
        )
        set(lock_script "${CMAKE_CURRENT_BINARY_DIR}/${test_group}_locks.cmake")
        file(CONFIGURE OUTPUT "${lock_script}" CONTENT [=[
if(@test_list@)
    set_tests_properties(${@test_list@} PROPERTIES RESOURCE_LOCK "@TEST_RESOURCE_LOCK@")
endif()
]=] @ONLY)
        set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${lock_script}")
    elseif(TEST_RESOURCE_LOCK)
        gtest_discover_tests(${TARGET}
            ${DISCOVERY_ARGUMENTS}
            PROPERTIES
                TIMEOUT "${TEST_TIMEOUT}"
                LABELS "${TEST_LABELS}"
                RESOURCE_LOCK "${TEST_RESOURCE_LOCK}"
        )
    else()
        gtest_discover_tests(${TARGET}
            ${DISCOVERY_ARGUMENTS}
            PROPERTIES
                TIMEOUT "${TEST_TIMEOUT}"
                LABELS "${TEST_LABELS}"
        )
    endif()
endfunction()
