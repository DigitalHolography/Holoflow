# Copyright 2025 Digital Holography Foundation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

add_library(holoflow_logging STATIC logging/native_logging.cc)
target_include_directories(holoflow_logging PUBLIC logging)
target_link_libraries(holoflow_logging PUBLIC project_options spdlog::spdlog)

add_subdirectory(holovibes)
add_subdirectory(holoflow)
add_subdirectory(holocam)
add_subdirectory(holotask)
add_subdirectory(holonp)
add_subdirectory(numpy)
add_subdirectory(scipy)
add_subdirectory(holoflow_event)
add_subdirectory(curaii)
add_subdirectory(holofile)

foreach(target holoflow holotask holoflow_event curaii holofile)
    target_link_libraries(${target} PRIVATE holoflow_logging)
endforeach()

if(ENABLE_PYTHON)
    add_subdirectory(python)
    target_link_libraries(holoflow_python PRIVATE holoflow_logging)
endif()
