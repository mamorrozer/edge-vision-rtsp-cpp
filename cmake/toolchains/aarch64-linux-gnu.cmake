# CMake Toolchain for ARM64 (AArch64) Embedded Linux Targets
# Usage:
#   cmake -S . -B build-arm64 \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake \
#     -DEDGE_VISION_ARM_TARGET_CPU=cortex-a55 \
#     -DEDGE_VISION_SYSROOT=/path/to/sysroot

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

set(EDGE_VISION_ARM_TRIPLE "aarch64-linux-gnu" CACHE STRING "Cross-compiler triple")
set(EDGE_VISION_ARM_TARGET_CPU "" CACHE STRING "Optional -mcpu value (e.g., cortex-a55, cortex-a76). Mutually exclusive with -march.")
set(EDGE_VISION_SYSROOT "" CACHE PATH "Optional target sysroot directory")

set(CMAKE_C_COMPILER "${EDGE_VISION_ARM_TRIPLE}-gcc")
set(CMAKE_CXX_COMPILER "${EDGE_VISION_ARM_TRIPLE}-g++")

if(EDGE_VISION_SYSROOT)
    set(CMAKE_SYSROOT "${EDGE_VISION_SYSROOT}")
    set(CMAKE_FIND_ROOT_PATH "${EDGE_VISION_SYSROOT}")
endif()

# Enforce mutual exclusion between -mcpu and -march (R9 fix #5)
if(EDGE_VISION_ARM_TARGET_CPU)
    set(EDGE_VISION_ARCH_FLAGS "-mcpu=${EDGE_VISION_ARM_TARGET_CPU}")
else()
    set(EDGE_VISION_ARCH_FLAGS "-march=armv8-a")
endif()

set(CMAKE_CXX_FLAGS_INIT "${EDGE_VISION_ARCH_FLAGS} -O2 -pipe")
set(CMAKE_C_FLAGS_INIT "${EDGE_VISION_ARCH_FLAGS} -O2 -pipe")

# Vendor/cross toolchains should not fail on third-party header warnings (R9 fix #3)
set(EDGE_VISION_WERROR OFF CACHE BOOL "Disable -Werror by default in cross-compile builds" FORCE)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
