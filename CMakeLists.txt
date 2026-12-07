cmake_minimum_required(VERSION 3.21)
project(gfx906_kit VERSION 0.2.0 LANGUAGES CXX)

option(GFX906_KIT_BUILD_TESTS "Build standalone MI50 (gfx906) HIP verification tests" OFF)
option(GFX906_KIT_BUILD_BENCH "Build standalone MI50 (gfx906) HIP microbenchmarks" OFF)
option(GFX906_KIT_BUILD_TOOLS "Build standalone MI50 (gfx906) calibration tools (e.g. rocblas tuner)" OFF)
option(GFX906_KIT_NO_DPP "Disable DPP/ds_swizzle wave32 XOR optimization (A/B fallback)" OFF)

add_library(gfx906_kit INTERFACE)
add_library(gfx906::kit ALIAS gfx906_kit)

target_include_directories(gfx906_kit INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(gfx906_kit INTERFACE cxx_std_20)
if(GFX906_KIT_NO_DPP)
    target_compile_definitions(gfx906_kit INTERFACE GFX906_KIT_NO_DPP=1)
endif()

if(GFX906_KIT_BUILD_TESTS OR GFX906_KIT_BUILD_BENCH OR GFX906_KIT_BUILD_TOOLS)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "gfx906" CACHE STRING "Real gfx906 target architecture" FORCE)
    endif()
    enable_language(HIP)
    find_package(hip REQUIRED)
    find_package(rocblas CONFIG QUIET)
endif()

if(GFX906_KIT_BUILD_TESTS)
    enable_testing()
    foreach(t test_primitives test_gemm_epilogue test_gguf_dot)
        add_executable(gfx906_${t} tests/${t}.hip)
        set_source_files_properties(tests/${t}.hip PROPERTIES LANGUAGE HIP)
        target_link_libraries(gfx906_${t} PRIVATE gfx906::kit hip::device)
        target_compile_options(gfx906_${t} PRIVATE -Wall -Wextra)
        add_test(NAME gfx906_${t} COMMAND gfx906_${t})
    endforeach()

    # Build a second primitives test binary with GFX906_KIT_NO_DPP=1 to verify A/B parity of DPP vs shfl_xor.
    add_executable(gfx906_test_primitives_nodpp tests/test_primitives.hip)
    set_source_files_properties(tests/test_primitives.hip PROPERTIES LANGUAGE HIP)
    target_link_libraries(gfx906_test_primitives_nodpp PRIVATE gfx906::kit hip::device)
    target_compile_definitions(gfx906_test_primitives_nodpp PRIVATE GFX906_KIT_NO_DPP=1)
    target_compile_options(gfx906_test_primitives_nodpp PRIVATE -Wall -Wextra)
    add_test(NAME gfx906_test_primitives_nodpp COMMAND gfx906_test_primitives_nodpp)

    add_executable(gfx906_test_rocblas_table tests/test_rocblas_table.cpp)
    target_link_libraries(gfx906_test_rocblas_table PRIVATE gfx906::kit)
    target_compile_options(gfx906_test_rocblas_table PRIVATE -Wall -Wextra)
    if(TARGET roc::rocblas)
        target_compile_definitions(gfx906_test_rocblas_table PRIVATE GFX906_KIT_WITH_ROCBLAS=1)
        target_link_libraries(gfx906_test_rocblas_table PRIVATE hip::host roc::rocblas)
    endif()
    add_test(NAME gfx906_test_rocblas_table COMMAND gfx906_test_rocblas_table)
endif()

if(GFX906_KIT_BUILD_BENCH)
    add_executable(gfx906_bench_gguf_mmvq bench/bench_gguf_mmvq.hip)
    set_source_files_properties(bench/bench_gguf_mmvq.hip PROPERTIES LANGUAGE HIP)
    target_link_libraries(gfx906_bench_gguf_mmvq PRIVATE gfx906::kit hip::device)
    target_compile_options(gfx906_bench_gguf_mmvq PRIVATE -Wall -Wextra)
endif()

if(GFX906_KIT_BUILD_TOOLS AND TARGET roc::rocblas)
    add_executable(gfx906_rocblas_tuner tools/rocblas_f16c_tuner.cpp)
    target_link_libraries(gfx906_rocblas_tuner PRIVATE hip::host roc::rocblas)
    target_compile_options(gfx906_rocblas_tuner PRIVATE -Wall -Wextra)
endif()
