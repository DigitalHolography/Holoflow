# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

file(GLOB_RECURSE _staged_files LIST_DIRECTORIES FALSE "${CPACK_TEMPORARY_INSTALL_DIRECTORY}/*")
foreach(_file IN LISTS _staged_files)
    string(LENGTH "${_file}" _length)
    if(_length GREATER 259)
        # CPack can continue after a pre-build script error. Abort NSIS before any File command.
        string(APPEND CPACK_NSIS_COMPRESSOR "\n  !error \"NSIS staged path exceeds 259 characters.\"")
        message(FATAL_ERROR
            "NSIS staged path has ${_length} characters (maximum 259):\n"
            "  ${_file}\n"
            "Set CPACK_HOLOFLOW_STAGING_ROOT to a shorter absolute directory.")
    endif()
endforeach()
