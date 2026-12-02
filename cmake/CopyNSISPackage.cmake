# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0

file(MAKE_DIRECTORY "${CPACK_HOLOFLOW_PACKAGE_OUTPUT}")
foreach(_package IN LISTS CPACK_PACKAGE_FILES)
    get_filename_component(_name "${_package}" NAME)
    set(_destination "${CPACK_HOLOFLOW_PACKAGE_OUTPUT}/${_name}")
    file(COPY_FILE "${_package}" "${_destination}.tmp")
    file(RENAME "${_destination}.tmp" "${_destination}")
    message(STATUS "Holoflow installer: ${_destination}")
endforeach()
