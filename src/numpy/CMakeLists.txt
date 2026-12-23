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

add_library(numpy STATIC nodes.cc arrays.cu elementwise.cu reduction.cu fft.cu linalg.cu
    algebra.cc planner.cc optimizer.cc map.cc u8_product.cu spectral.cu hermitian.cc hermitian_fft.cu)
target_include_directories(numpy PUBLIC include)
target_link_libraries(numpy PUBLIC holoflow PRIVATE curaii cuda)

# Only instantiate one tuned cuFFTDx schedule. Other GPUs retain the separate
# operations. Keep its architecture and cuFFTDx headers local to this object.
add_library(numpy_project_fft OBJECT project_fft.cu)
target_link_libraries(numpy_project_fft PRIVATE curaii)
set_target_properties(numpy_project_fft PROPERTIES POSITION_INDEPENDENT_CODE ON)
foreach(arch IN ITEMS 86 120)
    if("${CMAKE_CUDA_ARCHITECTURES}" MATCHES "(^|;)${arch}(-(real|virtual))?(;|$)")
        find_package(cufftdx REQUIRED CONFIG PATHS "${mathdx_DIR}/../cufftdx")
        target_link_libraries(numpy_project_fft PRIVATE cufftdx::cufftdx)
        target_compile_definitions(numpy_project_fft PRIVATE NUMPY_FFT_SM=${arch}0)
        set_target_properties(numpy_project_fft PROPERTIES CUDA_ARCHITECTURES "${arch}")
        break()
    endif()
endforeach()
target_sources(numpy PRIVATE $<TARGET_OBJECTS:numpy_project_fft>)
