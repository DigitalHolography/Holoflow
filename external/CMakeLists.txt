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

if(ENABLE_FETCHCONTENT)
    message(STATUS "Using FetchContent to acquire external dependencies...")

    set(
        FETCHCONTENT_BASE_DIR
        "${CMAKE_SOURCE_DIR}/.fc"
        CACHE PATH
        "Persistent storage for FetchContent"
    )
    set(
        HOLOFLOW_FETCHCONTENT_BINARY_BASE_DIR
        ""
        CACHE PATH
        "Separate directory for FetchContent build outputs"
    )
    set(fetchcontent_binary_base_dir "${FETCHCONTENT_BASE_DIR}")
    if(HOLOFLOW_FETCHCONTENT_BINARY_BASE_DIR)
        set(fetchcontent_binary_base_dir "${HOLOFLOW_FETCHCONTENT_BINARY_BASE_DIR}")
    endif()

    include(FetchContent)

    message(STATUS "FetchContent base directory: ${FETCHCONTENT_BASE_DIR}")
    file(MAKE_DIRECTORY "${FETCHCONTENT_BASE_DIR}")

    macro(declare_persistent_dependency NAME REPO TAG)
        FetchContent_Declare(
            ${NAME}
            GIT_REPOSITORY ${REPO}
            GIT_TAG        ${TAG}
            GIT_SHALLOW    ON
            SOURCE_DIR     "${FETCHCONTENT_BASE_DIR}/${NAME}-src"
            BINARY_DIR     "${fetchcontent_binary_base_dir}/${NAME}-build"
            SUBBUILD_DIR   "${FETCHCONTENT_BASE_DIR}/${NAME}-subbuild"
        )
    endmacro()

    macro(declare_persistent_archive NAME URL HASH)
        FetchContent_Declare(
            ${NAME}
            URL         ${URL}
            URL_HASH    ${HASH}
            SOURCE_DIR  "${FETCHCONTENT_BASE_DIR}/${NAME}-src"
            BINARY_DIR  "${fetchcontent_binary_base_dir}/${NAME}-build"
            SUBBUILD_DIR "${FETCHCONTENT_BASE_DIR}/${NAME}-subbuild"
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        )
    endmacro()

    if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(FFMPEG_VERSION "n8.1.3-9-g29e619e767")
        declare_persistent_archive(
            ffmpeg
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-30-13-08/ffmpeg-n8.1.3-9-g29e619e767-win64-lgpl-shared-8.1.zip"
            "SHA256=3e47bda1607740550141e37c0e49d1e5182b34699f15adfd137ee266d346811a"
        )
        FetchContent_MakeAvailable(ffmpeg)

        set(FFMPEG_ROOT "${ffmpeg_SOURCE_DIR}")
        foreach(FFMPEG_DIRECTORY IN ITEMS include lib bin)
            if(NOT IS_DIRECTORY "${FFMPEG_ROOT}/${FFMPEG_DIRECTORY}")
                message(FATAL_ERROR
                    "FFmpeg archive is missing its ${FFMPEG_DIRECTORY} directory: ${FFMPEG_ROOT}"
                )
            endif()
        endforeach()
        if(NOT EXISTS "${FFMPEG_ROOT}/LICENSE.txt")
            message(FATAL_ERROR "FFmpeg archive is missing LICENSE.txt: ${FFMPEG_ROOT}")
        endif()

        set(FFMPEG_INCLUDE_DIR "${FFMPEG_ROOT}/include")
        set(FFMPEG_LIBRARY_DIR "${FFMPEG_ROOT}/lib")
        set(FFMPEG_RUNTIME_DIR "${FFMPEG_ROOT}/bin")

        foreach(FFMPEG_COMPONENT IN ITEMS avcodec avformat avutil swscale)
            file(GLOB FFMPEG_COMPONENT_DLL
                "${FFMPEG_RUNTIME_DIR}/${FFMPEG_COMPONENT}-*.dll"
            )
            list(LENGTH FFMPEG_COMPONENT_DLL FFMPEG_COMPONENT_DLL_COUNT)
            if(NOT FFMPEG_COMPONENT_DLL_COUNT EQUAL 1)
                message(FATAL_ERROR
                    "Expected one FFmpeg ${FFMPEG_COMPONENT} DLL, "
                    "found ${FFMPEG_COMPONENT_DLL_COUNT}: ${FFMPEG_COMPONENT_DLL}"
                )
            endif()
            list(GET FFMPEG_COMPONENT_DLL 0 FFMPEG_COMPONENT_DLL_PATH)
            add_library(FFmpeg::${FFMPEG_COMPONENT} SHARED IMPORTED GLOBAL)
            set_target_properties(FFmpeg::${FFMPEG_COMPONENT} PROPERTIES
                IMPORTED_IMPLIB "${FFMPEG_LIBRARY_DIR}/${FFMPEG_COMPONENT}.lib"
                IMPORTED_LOCATION "${FFMPEG_COMPONENT_DLL_PATH}"
                INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
            )
        endforeach()

        add_library(holoflow_ffmpeg INTERFACE)
        target_link_libraries(holoflow_ffmpeg INTERFACE
            FFmpeg::avcodec
            FFmpeg::avformat
            FFmpeg::avutil
            FFmpeg::swscale
        )

        file(GLOB FFMPEG_RUNTIME_DLLS CONFIGURE_DEPENDS "${FFMPEG_RUNTIME_DIR}/*.dll")
        set_property(TARGET holoflow_ffmpeg PROPERTY
            HOLOFLOW_FFMPEG_RUNTIME_DLLS "${FFMPEG_RUNTIME_DLLS}"
        )
        install(FILES ${FFMPEG_RUNTIME_DLLS} DESTINATION bin COMPONENT dependencies)
        install(FILES "${FFMPEG_ROOT}/LICENSE.txt"
            DESTINATION share/licenses
            RENAME FFmpeg-LICENSE.txt
            COMPONENT dependencies
        )
    endif()

    declare_persistent_dependency(spdlog "https://github.com/gabime/spdlog.git" "v1.15.3")
    FetchContent_MakeAvailable(spdlog)

    if(ENABLE_TESTING)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        declare_persistent_dependency(googletest "https://github.com/google/googletest.git" "v1.17.0")
        FetchContent_MakeAvailable(googletest)
    endif()

    # Holoflow links Boost.Graph. Boost configures its transitive dependencies as needed.
    if(NOT DEFINED BOOST_INCLUDE_LIBRARIES)
        set(BOOST_INCLUDE_LIBRARIES graph)
    endif()
    declare_persistent_dependency(boost "https://github.com/boostorg/boost.git" "boost-1.89.0")
    FetchContent_MakeAvailable(boost)

    declare_persistent_dependency(nlohmann_json "https://github.com/nlohmann/json.git" "v3.12.0")
    FetchContent_MakeAvailable(nlohmann_json)

    if(ENABLE_BENCHMARKS)
        declare_persistent_dependency(benchmark "https://github.com/google/benchmark.git" "v1.9.4")
        FetchContent_MakeAvailable(benchmark)
    endif()

    set(BUILD_EXAMPLES OFF CACHE BOOL "Disable Qt ADS examples" FORCE)
    set(BUILD_STATIC OFF CACHE BOOL "Disable Qt ADS static library" FORCE)
    set(ADS_VERSION "5.0.0" CACHE STRING "Qt ADS version" FORCE)

    declare_persistent_dependency(qtads "https://github.com/githubuser0xFFFF/Qt-Advanced-Docking-System.git" "5.0.0")
    FetchContent_MakeAvailable(qtads)

    set(MATHDX_VERSION "26.06.1")
    set(MATHDX_CUDA_MAJOR "13")

    declare_persistent_archive(
        mathdx
        "https://developer.nvidia.com/downloads/compute/cuSOLVERDx/redist/cuSOLVERDx/cuda13/nvidia-mathdx-${MATHDX_VERSION}-cuda13.zip"
        "SHA256=c691252f1c7dc8bce2f96f4166604efe11eb11735998f492ffcf9bc2835e424f"
    )

    FetchContent_MakeAvailable(mathdx)

    set(MATHDX_ROOT
        "${mathdx_SOURCE_DIR}/nvidia/mathdx/26.06"
    )

    find_package(
        mathdx
        26.06
        REQUIRED
        COMPONENTS cusolverdx
        CONFIG
        PATHS "${MATHDX_ROOT}"
        NO_DEFAULT_PATH
    )

    if(NOT mathdx_FOUND)
        message(FATAL_ERROR "MathDx package was not found")
    endif()

    if(NOT cusolverdx_FOUND)
        message(FATAL_ERROR "cuSolverDx component was not found")
    endif()

    if(NOT EXISTS "${cusolverdx_FATBIN}")
        message(FATAL_ERROR
            "cuSolverDx fatbin does not exist: ${cusolverdx_FATBIN}"
        )
    endif()

    message(STATUS "MathDx version: ${mathdx_VERSION}")
    message(STATUS "cuSolverDx version: ${cusolverdx_VERSION}")
    message(STATUS "MathDx includes: ${mathdx_INCLUDE_DIRS}")
    message(STATUS "cuSolverDx includes: ${cusolverdx_INCLUDE_DIRS}")
    message(STATUS "cuSolverDx fatbin: ${cusolverdx_FATBIN}")

    file(TO_CMAKE_PATH "$ENV{CUDA_PATH}/include" HOLOFLOW_CUDA_INCLUDE_DIR)
    file(TO_CMAKE_PATH "$ENV{CUDA_PATH}/EULA.txt" HOLOFLOW_CUDA_LICENSE)
    file(TO_CMAKE_PATH "${cusolverdx_INCLUDE_DIR}" HOLOFLOW_CUSOLVERDX_INCLUDE_DIR)
    file(TO_CMAKE_PATH "${cusolverdx_cutlass_INCLUDE_DIR}" HOLOFLOW_CUSOLVERDX_CUTLASS_INCLUDE_DIR)
    file(TO_CMAKE_PATH "${cusolverdx_FATBIN}" HOLOFLOW_CUSOLVERDX_FATBIN)

    add_library(holoflow_cusolverdx_nvrtc INTERFACE)
    target_compile_definitions(holoflow_cusolverdx_nvrtc
        INTERFACE
        HOLOFLOW_CUDA_INCLUDE_DIR="${HOLOFLOW_CUDA_INCLUDE_DIR}"
        HOLOFLOW_CUSOLVERDX_INCLUDE_DIR="${HOLOFLOW_CUSOLVERDX_INCLUDE_DIR}"
        HOLOFLOW_CUSOLVERDX_CUTLASS_INCLUDE_DIR="${HOLOFLOW_CUSOLVERDX_CUTLASS_INCLUDE_DIR}"
        HOLOFLOW_CUSOLVERDX_FATBIN="${HOLOFLOW_CUSOLVERDX_FATBIN}"
        HOLOFLOW_NVRTC_ASSET_RELATIVE_DIR="../share/holovibes/nvrtc"
    )

    if(WIN32)
        install(
            DIRECTORY "${HOLOFLOW_CUDA_INCLUDE_DIR}/"
            DESTINATION share/holovibes/nvrtc/cuda/include
            COMPONENT dependencies
        )
        install(
            FILES
                "${MATHDX_ROOT}/include/cusolverdx.hpp"
                "${MATHDX_ROOT}/include/cusolverdx_io.hpp"
            DESTINATION share/holovibes/nvrtc/mathdx/include
            COMPONENT dependencies
        )
        install(
            DIRECTORY
                "${MATHDX_ROOT}/include/cusolverdx"
                "${MATHDX_ROOT}/include/commondx"
            DESTINATION share/holovibes/nvrtc/mathdx/include
            COMPONENT dependencies
        )
        install(
            DIRECTORY "${cusolverdx_cutlass_INCLUDE_DIR}/cute"
            DESTINATION share/holovibes/nvrtc/mathdx/cutlass/include
            COMPONENT dependencies
        )
        install(
            FILES
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/array_subbyte.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/array.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/bfloat16.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/complex.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/coord.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/cuda_host_adapter.hpp"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/cutlass.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/exmy_base.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/fast_math.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/float_subbyte.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/float8.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/floating_point_nvrtc.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/functional.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/half.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/integer_subbyte.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/numeric_size.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/numeric_types.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/real.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/tfloat32.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/trace.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/uint128.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/uint256.h"
            DESTINATION share/holovibes/nvrtc/mathdx/cutlass/include/cutlass
            COMPONENT dependencies
        )
        install(
            FILES
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/arch/config.h"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/arch/synclog.hpp"
            DESTINATION share/holovibes/nvrtc/mathdx/cutlass/include/cutlass/arch
            COMPONENT dependencies
        )
        install(
            FILES
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/detail/dependent_false.hpp"
                "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/detail/helper_macros.hpp"
            DESTINATION share/holovibes/nvrtc/mathdx/cutlass/include/cutlass/detail
            COMPONENT dependencies
        )
        install(
            FILES "${cusolverdx_cutlass_INCLUDE_DIR}/cutlass/platform/platform.h"
            DESTINATION share/holovibes/nvrtc/mathdx/cutlass/include/cutlass/platform
            COMPONENT dependencies
        )
        install(
            FILES "${cusolverdx_FATBIN}"
            DESTINATION share/holovibes/nvrtc/mathdx/lib
            COMPONENT dependencies
        )
        install(
            FILES "${HOLOFLOW_CUDA_LICENSE}"
            DESTINATION share/licenses
            RENAME NVIDIA-CUDA-EULA.txt
            COMPONENT dependencies
        )
        install(
            FILES "${MATHDX_ROOT}/LICENSE.txt"
            DESTINATION share/licenses
            RENAME NVIDIA-MathDx-LICENSE.txt
            COMPONENT dependencies
        )
    endif()

    message(STATUS "FetchContent dependencies acquired.")

else()
    find_package(spdlog REQUIRED)
    find_package(Boost REQUIRED COMPONENTS system filesystem thread)
    find_package(nlohmann_json REQUIRED)
    find_package(qtadvanceddockingsystem 5.0.0 EXACT REQUIRED)

    if(ENABLE_TESTING)
        find_package(GTest REQUIRED)
    endif()

    if(ENABLE_BENCHMARKS)
        find_package(benchmark REQUIRED)
    endif()
endif()

if (ENABLE_DOCS)
    find_package(Doxygen REQUIRED)
endif()

# The SDK amalgamation has no CMake project and does not require protobuf at runtime.
if(ENABLE_PERFETTO)
    if(ENABLE_FETCHCONTENT)
        declare_persistent_archive(
            perfetto
            "https://github.com/google/perfetto/releases/download/v58.2/perfetto-cpp-sdk-src.zip"
            "SHA256=e56126ff81f0f914d35fe03c72419d147acf2890f36fbda7d4558fd5b84c4b09"
        )
        FetchContent_MakeAvailable(perfetto)
        set(PERFETTO_SDK_DIR "${perfetto_SOURCE_DIR}")
    else()
        set(PERFETTO_SDK_DIR "" CACHE PATH "Directory containing Perfetto v58.2 perfetto.h/perfetto.cc")
        if(NOT EXISTS "${PERFETTO_SDK_DIR}/perfetto.h" OR
           NOT EXISTS "${PERFETTO_SDK_DIR}/perfetto.cc")
            message(FATAL_ERROR "ENABLE_PERFETTO requires PERFETTO_SDK_DIR or ENABLE_FETCHCONTENT")
        endif()
    endif()
    find_package(Threads REQUIRED)
    add_library(perfetto_sdk STATIC "${PERFETTO_SDK_DIR}/perfetto.cc")
    set_target_properties(perfetto_sdk PROPERTIES AUTOMOC OFF AUTOUIC OFF AUTORCC OFF)
    target_include_directories(perfetto_sdk SYSTEM PUBLIC "${PERFETTO_SDK_DIR}")
    target_compile_features(perfetto_sdk PUBLIC cxx_std_17)
    target_compile_definitions(perfetto_sdk PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
    target_compile_options(perfetto_sdk PRIVATE /bigobj /permissive- /Zc:preprocessor)
    target_link_libraries(perfetto_sdk PUBLIC Threads::Threads ws2_32)
    install(FILES "${PERFETTO_SDK_DIR}/perfetto.h"
        DESTINATION share/licenses RENAME Perfetto-SDK-source-and-license.txt COMPONENT dependencies)
endif()
