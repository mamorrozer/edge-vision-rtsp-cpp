cmake_minimum_required(VERSION 3.16)
project(edge_vision_rtsp_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(EDGE_VISION_WERROR "Treat compiler warnings as errors (recommended for CI)" ON)
option(EDGE_VISION_ENABLE_SANITIZERS "Enable ASan + UBSan" OFF)
option(EDGE_VISION_ENABLE_ONNXRUNTIME "Enable ONNX Runtime C++ backend" ON)
option(EDGE_VISION_ENABLE_FFMPEG "Enable FFmpeg libav RTSP pull/push" ON)
option(EDGE_VISION_BUILD_TESTS "Build CTest unit and integration tests" ON)

set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime root")
set(FFMPEG_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg" CACHE PATH "FFmpeg root")
set(STB_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb" CACHE PATH "stb header dir")

find_package(Threads REQUIRED)
include(CheckCXXSourceCompiles)

set(EDGE_VISION_ATOMIC_LIB "")
set(CMAKE_REQUIRED_FLAGS "-std=c++17")
check_cxx_source_compiles("
#include <atomic>
#include <cstdint>
int main() {
    std::atomic<uint64_t> a{0};
    return static_cast<int>(a.fetch_add(1));
}
" EDGE_VISION_HAS_NATIVE_64BIT_ATOMICS)
if(NOT EDGE_VISION_HAS_NATIVE_64BIT_ATOMICS)
    set(EDGE_VISION_ATOMIC_LIB atomic)
endif()

set(EDGE_VISION_CORE_SOURCES
    src/metrics.cpp
    src/inference_engine.cpp
    src/onnx_detector.cpp
    src/image_io.cpp
    src/overlay.cpp
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/rtsp_source.cpp")
    list(APPEND EDGE_VISION_CORE_SOURCES src/rtsp_source.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline.cpp")
    list(APPEND EDGE_VISION_CORE_SOURCES src/pipeline.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ffmpeg_rtsp_source.cpp")
    list(APPEND EDGE_VISION_CORE_SOURCES src/ffmpeg_rtsp_source.cpp)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ffmpeg_rtsp_sink.cpp")
    list(APPEND EDGE_VISION_CORE_SOURCES src/ffmpeg_rtsp_sink.cpp)
endif()

add_library(edge_vision_core STATIC ${EDGE_VISION_CORE_SOURCES})

target_include_directories(edge_vision_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_options(edge_vision_core
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        $<$<BOOL:${EDGE_VISION_WERROR}>:-Werror>
)

if(EDGE_VISION_ENABLE_SANITIZERS)
    target_compile_options(edge_vision_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(edge_vision_core PUBLIC -fsanitize=address,undefined)
endif()

target_link_libraries(edge_vision_core
    PUBLIC
        Threads::Threads
        ${EDGE_VISION_ATOMIC_LIB}
)

# stb headers
if(EXISTS "${STB_INCLUDE_DIR}/stb_image.h")
    target_include_directories(edge_vision_core PRIVATE "${STB_INCLUDE_DIR}")
    target_compile_definitions(edge_vision_core PUBLIC EDGE_VISION_HAVE_STB=1)
endif()

# ONNX Runtime discovery
set(EDGE_VISION_RPATH_DIRS "")
if(EDGE_VISION_ENABLE_ONNXRUNTIME)
    find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include" /usr/include /usr/local/include
        PATH_SUFFIXES onnxruntime onnxruntime/core/session
    )
    find_library(ORT_LIBRARY NAMES onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib" /usr/lib /usr/local/lib
    )
    if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
        message(STATUS "Found ONNX Runtime: include=${ORT_INCLUDE_DIR}, lib=${ORT_LIBRARY}")
        target_include_directories(edge_vision_core SYSTEM PRIVATE "${ORT_INCLUDE_DIR}")
        target_link_libraries(edge_vision_core PUBLIC "${ORT_LIBRARY}")
        target_compile_definitions(edge_vision_core PUBLIC EDGE_VISION_HAVE_ONNXRUNTIME=1)
        get_filename_component(ORT_LIB_DIR "${ORT_LIBRARY}" DIRECTORY)
        list(APPEND EDGE_VISION_RPATH_DIRS "${ORT_LIB_DIR}")
    else()
        message(WARNING "EDGE_VISION_ENABLE_ONNXRUNTIME=ON but ONNX Runtime not found; building without ORT.")
    endif()
endif()

# FFmpeg discovery (used in Milestone 3+)
if(EDGE_VISION_ENABLE_FFMPEG)
    find_path(FFMPEG_INCLUDE_DIR libavformat/avformat.h
        HINTS "${FFMPEG_ROOT}/include" /usr/include /usr/include/x86_64-linux-gnu /usr/local/include
    )
    find_library(AVFORMAT_LIB NAMES avformat HINTS "${FFMPEG_ROOT}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    find_library(AVCODEC_LIB NAMES avcodec HINTS "${FFMPEG_ROOT}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    find_library(AVUTIL_LIB NAMES avutil HINTS "${FFMPEG_ROOT}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)
    find_library(SWSCALE_LIB NAMES swscale HINTS "${FFMPEG_ROOT}/lib" /usr/lib /usr/lib/x86_64-linux-gnu)

    if(FFMPEG_INCLUDE_DIR AND AVFORMAT_LIB AND AVCODEC_LIB AND AVUTIL_LIB AND SWSCALE_LIB)
        message(STATUS "Found FFmpeg: include=${FFMPEG_INCLUDE_DIR}")
        target_include_directories(edge_vision_core SYSTEM PRIVATE "${FFMPEG_INCLUDE_DIR}")
        target_link_libraries(edge_vision_core PUBLIC
            "${AVFORMAT_LIB}" "${AVCODEC_LIB}" "${AVUTIL_LIB}" "${SWSCALE_LIB}"
        )
        target_compile_definitions(edge_vision_core PUBLIC EDGE_VISION_HAVE_FFMPEG=1)
        get_filename_component(FFMPEG_LIB_DIR "${AVFORMAT_LIB}" DIRECTORY)
        list(APPEND EDGE_VISION_RPATH_DIRS "${FFMPEG_LIB_DIR}")
    else()
        message(STATUS "FFmpeg dev libraries not found; building without FFmpeg RTSP.")
    endif()
endif()

list(REMOVE_DUPLICATES EDGE_VISION_RPATH_DIRS)
if(EDGE_VISION_RPATH_DIRS)
    target_link_options(edge_vision_core PUBLIC "-Wl,--disable-new-dtags")
endif()

add_executable(edge_vision_cli src/main.cpp)
target_link_libraries(edge_vision_cli PRIVATE edge_vision_core)
target_compile_options(edge_vision_cli PRIVATE -Wall -Wextra -Wpedantic -Wshadow $<$<BOOL:${EDGE_VISION_WERROR}>:-Werror>)
if(EDGE_VISION_RPATH_DIRS)
    set_target_properties(edge_vision_cli PROPERTIES
        BUILD_RPATH "${EDGE_VISION_RPATH_DIRS}"
        INSTALL_RPATH "$ORIGIN/../lib"
    )
endif()

if(EDGE_VISION_BUILD_TESTS)
    enable_testing()
    function(add_ev_test target_name source_file)
        add_executable(${target_name} ${source_file})
        target_link_libraries(${target_name} PRIVATE edge_vision_core)
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wshadow $<$<BOOL:${EDGE_VISION_WERROR}>:-Werror>)
        target_compile_definitions(${target_name} PRIVATE EDGE_VISION_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        if(EDGE_VISION_RPATH_DIRS)
            set_target_properties(${target_name} PROPERTIES BUILD_RPATH "${EDGE_VISION_RPATH_DIRS}")
        endif()
        add_test(NAME ${target_name} COMMAND ${target_name})
    endfunction()

    add_ev_test(test_ring_buffer tests/test_ring_buffer.cpp)
    add_ev_test(test_geometry_nms tests/test_geometry_nms.cpp)
    add_ev_test(test_overlay_and_metrics tests/test_overlay_and_metrics.cpp)
    add_ev_test(test_onnx_detector tests/test_onnx_detector.cpp)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pipeline_resilience.cpp" AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/pipeline.cpp")
        add_ev_test(test_pipeline_resilience tests/test_pipeline_resilience.cpp)
    endif()
endif()
