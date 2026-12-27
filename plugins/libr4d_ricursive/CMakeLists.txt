# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth
# libr4d_ricursive -- minimal RDNA4 (gfx12xx) kernel library for Ricursive models.
#
# Built in radiance-ktq, or standalone against an installed Radiance ABI 53 SDK:
#   cmake -S plugins/libr4d_ricursive -B build -DCMAKE_PREFIX_PATH=<radiance prefix>
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_ricursive LANGUAGES CXX)
  find_package(radiance 53 REQUIRED)
  rad_plugin_defaults()

  option(KTQ_BUILD_TESTS "Build host and device unit tests" ON)
  option(KTQ_BUILD_HIP "Build HIP device kernels when ROCm gfx12 is available" ON)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()

  if(KTQ_BUILD_HIP AND RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
    if(NOT R4D_GPU_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
      foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_arch MATCHES "^gfx12")
          list(APPEND R4D_GPU_TARGETS "${_arch}")
        endif()
      endforeach()
    endif()
    if(R4D_GPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(R4D_BUILD_HIP ON)
    else()
      message(STATUS
        "libr4d_ricursive: RDNA4 (gfx12xx) target not found in RAD_GPU_TARGETS or CMAKE_HIP_ARCHITECTURES; building host tests only")
    endif()
  endif()
else()
  set(R4D_BUILD_HIP ${KTQ_OOT_HIP})
  set(R4D_GPU_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
endif()

find_library(R4D_RICURSIVE_LIBM m)

if(KTQ_BUILD_TESTS)
  add_executable(libr4d_ricursive_host_test
    tests/libr4d_ricursive_host_test.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  target_compile_options(libr4d_ricursive_host_test PRIVATE -ffp-contract=off)
  target_include_directories(libr4d_ricursive_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
  if(TARGET ktq_test_headers)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE ktq_test_headers)
  else()
    target_include_directories(libr4d_ricursive_host_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE radiance::abi)
  endif()
  if(R4D_RICURSIVE_LIBM)
    target_link_libraries(libr4d_ricursive_host_test PRIVATE ${R4D_RICURSIVE_LIBM})
  endif()
  add_test(NAME libr4d_ricursive_host_test COMMAND libr4d_ricursive_host_test)
  set_tests_properties(libr4d_ricursive_host_test PROPERTIES LABELS "host;unit;fast")

  add_library(libr4d_ricursive_schema_probe MODULE
    tests/libr4d_ricursive_schema_probe.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  set_target_properties(libr4d_ricursive_schema_probe PROPERTIES PREFIX "")
  target_include_directories(libr4d_ricursive_schema_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
  target_link_libraries(libr4d_ricursive_schema_probe PRIVATE radiance::abi)
  if(R4D_RICURSIVE_LIBM)
    target_link_libraries(libr4d_ricursive_schema_probe PRIVATE ${R4D_RICURSIVE_LIBM})
  endif()
endif()

if(R4D_BUILD_HIP)
  set(R4D_UNITS
    r4d_attn_paged_gqa10
    r4d_dflash_conv_fused
    r4d_valres
    r4d_swiglu_clamped
  )
  set(R4D_SRC "")
  foreach(unit ${R4D_UNITS})
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
    if(NOT EXISTS "${src}")
      message(FATAL_ERROR "libr4d_ricursive unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    list(APPEND R4D_SRC "${src}")
  endforeach()

  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_dflash_conv_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_valres.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_swiglu_clamped.hip
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

  rad_add_plugin(libr4d_ricursive kernels
    SOURCES     r4d_rows.cpp r4d_shapes.cpp
    HIP_SOURCES ${R4D_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common
  )
  set_target_properties(libr4d_ricursive PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(libr4d_ricursive)
  endif()
  if(R4D_RICURSIVE_LIBM)
    target_link_libraries(libr4d_ricursive PRIVATE ${R4D_RICURSIVE_LIBM})
  endif()

  if(KTQ_BUILD_TESTS)
    add_executable(libr4d_ricursive_claim_test tests/libr4d_ricursive_claim_test.cpp)
    target_include_directories(libr4d_ricursive_claim_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_ricursive_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_ricursive_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_ricursive_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_ricursive_claim_test
      COMMAND libr4d_ricursive_claim_test $<TARGET_FILE:libr4d_ricursive>)
    set_tests_properties(libr4d_ricursive_claim_test PROPERTIES LABELS "host;unit;fast")

    add_executable(libr4d_ricursive_gpu_test tests/libr4d_ricursive_gpu_test.hip)
    set_source_files_properties(tests/libr4d_ricursive_gpu_test.hip PROPERTIES
      LANGUAGE HIP
      COMPILE_OPTIONS "-ffp-contract=off")
    target_include_directories(libr4d_ricursive_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_ricursive_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_ricursive_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_ricursive_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_ricursive_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_ricursive_gpu_test
      COMMAND libr4d_ricursive_gpu_test $<TARGET_FILE:libr4d_ricursive>)
    set_tests_properties(libr4d_ricursive_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
  endif()
endif()
