# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

if(NOT CPACK_GENERATOR STREQUAL "NSIS")
    return()
endif()

if(NOT DEFINED CPACK_HOLOFLOW_PACKAGE_MODE)
    set(CPACK_HOLOFLOW_PACKAGE_MODE check)
endif()

if(CPACK_HOLOFLOW_PACKAGE_MODE STREQUAL "check")
    # CPack inserts this value directly after SetCompressor in the NSIS script.
    set(CPACK_NSIS_COMPRESSOR "zlib\n  SetCompress off")
elseif(CPACK_HOLOFLOW_PACKAGE_MODE STREQUAL "release")
    set(CPACK_NSIS_COMPRESSOR zlib)
else()
    message(FATAL_ERROR "CPACK_HOLOFLOW_PACKAGE_MODE must be 'check' or 'release'.")
endif()

if(NOT DEFINED CPACK_HOLOFLOW_STAGING_ROOT)
    set(CPACK_HOLOFLOW_STAGING_ROOT "$ENV{USERPROFILE}")
endif()
if(NOT IS_ABSOLUTE "${CPACK_HOLOFLOW_STAGING_ROOT}")
    message(FATAL_ERROR "Set CPACK_HOLOFLOW_STAGING_ROOT to a short absolute path.")
endif()
string(REPLACE "\\" "/" CPACK_HOLOFLOW_STAGING_ROOT "${CPACK_HOLOFLOW_STAGING_ROOT}")

# Reuse one short packaging directory per build and serialize its users.
string(SHA256 _build_hash "${CPACK_INSTALL_CMAKE_PROJECTS}")
string(SUBSTRING "${_build_hash}" 0 8 _build_key)
set(_work_directory "${CPACK_HOLOFLOW_STAGING_ROOT}/hfpk-${_build_key}")
file(MAKE_DIRECTORY "${CPACK_HOLOFLOW_STAGING_ROOT}")
file(LOCK "${_work_directory}.lock" GUARD PROCESS TIMEOUT 0 RESULT_VARIABLE _locked)
if(NOT _locked STREQUAL "0")
    message(FATAL_ERROR "Could not lock NSIS work directory '${_work_directory}': ${_locked}")
endif()

set(CPACK_HOLOFLOW_PACKAGE_OUTPUT "${CPACK_PACKAGE_DIRECTORY}")
# Separate staging directories can still publish to the same installer path.
file(MAKE_DIRECTORY "${CPACK_HOLOFLOW_PACKAGE_OUTPUT}")
set(_output_lock "${CPACK_HOLOFLOW_PACKAGE_OUTPUT}/${CPACK_PACKAGE_FILE_NAME}.lock")
file(LOCK "${_output_lock}" GUARD PROCESS TIMEOUT 0 RESULT_VARIABLE _locked)
if(NOT _locked STREQUAL "0")
    message(FATAL_ERROR "Could not lock installer output '${_output_lock}': ${_locked}")
endif()

set(CPACK_PACKAGE_DIRECTORY "${_work_directory}")
list(APPEND CPACK_PRE_BUILD_SCRIPTS "${CMAKE_CURRENT_LIST_DIR}/CheckNSISPaths.cmake")
list(APPEND CPACK_POST_BUILD_SCRIPTS "${CMAKE_CURRENT_LIST_DIR}/CopyNSISPackage.cmake")
message(STATUS "Holoflow installer mode: ${CPACK_HOLOFLOW_PACKAGE_MODE} (work directory: ${_work_directory})")
