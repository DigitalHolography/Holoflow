# Copyright 2026 Digital Holography Foundation
# SPDX-License-Identifier: Apache-2.0
add_library(scipy STATIC filters.cu)
target_include_directories(scipy PUBLIC include PRIVATE ../numpy ../numpy/include)
target_link_libraries(scipy PUBLIC holoflow PRIVATE curaii)
