# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
if(ENABLE_TESTING)
    find_package(Python3 3.14 COMPONENTS Interpreter REQUIRED)
    add_test(NAME FusionV2Archive COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_study.py")
    set_tests_properties(FusionV2Archive PROPERTIES LABELS fast)
    add_test(NAME FusionV2Compiler COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_compiler.py"
        "$<TARGET_FILE_DIR:_fusion_gpu>")
    set_tests_properties(FusionV2Compiler PROPERTIES LABELS gpu TIMEOUT 120
        RESOURCE_LOCK "${HOLOFLOW_GPU_RESOURCE_LOCKS}")
endif()
