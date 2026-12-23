# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# libr4d_deepseek41 -- RDNA4 (gfx12xx) DeepSeek-V4.1 TP8 collectives and fused kernels (ABI 53).
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_deepseek41 LANGUAGES CXX)
  find_package(radiance 53 REQUIRED)
  rad_plugin_defaults()
  option(KTQ_BUILD_TESTS "Build host and device unit tests" ON)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()
  option(KTQ_BUILD_HIP "Build HIP device kernels when ROCm gfx12 is available" ON)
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
    endif()
  endif()
else()
  set(R4D_BUILD_HIP ${KTQ_OOT_HIP})
  set(R4D_GPU_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
endif()

find_library(R4D_DS41_LIBM m)

if(KTQ_BUILD_TESTS)
  add_library(libr4d_deepseek41_schema_probe MODULE
    tests/libr4d_deepseek41_schema_probe.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
    r4d_ds41_ggml_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_planes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_tables.cpp
  )
  set_target_properties(libr4d_deepseek41_schema_probe PROPERTIES PREFIX "")
  target_include_directories(libr4d_deepseek41_schema_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
    ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml)
  target_link_libraries(libr4d_deepseek41_schema_probe PRIVATE radiance::abi)
  if(R4D_DS41_LIBM)
    target_link_libraries(libr4d_deepseek41_schema_probe PRIVATE ${R4D_DS41_LIBM})
  endif()
endif()

if(R4D_BUILD_HIP)
  set(R4D_DS41_HOST_SRC
    r4d_rows.cpp
    r4d_shapes.cpp
    r4d_ds41_ggml_layout.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_planes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_tables.cpp
  )

  set(R4D_DS41_HIP_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ar8_mhc.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_router.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_ggml_pair.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_kv_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_sparse_fast.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_walk.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_mxfp4.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ds41_prefill.hip
  )

  rad_add_plugin(libr4d_deepseek41 kernels
    SOURCES     ${R4D_DS41_HOST_SRC}
    HIP_SOURCES ${R4D_DS41_HIP_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
                ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
                ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml
  )
  set_target_properties(libr4d_deepseek41 PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  # Match stock libr4d arithmetic semantics (-ffp-contract=off on every HIP unit so bf16/ar rounding matches libref).
  set_source_files_properties(
    ${R4D_DS41_HIP_SRC}
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
  )
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(libr4d_deepseek41)
  endif()
  if(R4D_DS41_LIBM)
    target_link_libraries(libr4d_deepseek41 PRIVATE ${R4D_DS41_LIBM})
  endif()

  if(KTQ_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_executable(libr4d_deepseek41_claim_test tests/libr4d_deepseek41_claim_test.cpp)
    target_include_directories(libr4d_deepseek41_claim_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_deepseek41_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_deepseek41_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_deepseek41_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_deepseek41_claim_test
      COMMAND libr4d_deepseek41_claim_test $<TARGET_FILE:libr4d_deepseek41>)
    set_tests_properties(libr4d_deepseek41_claim_test PROPERTIES LABELS "host;unit;fast")

    add_executable(libr4d_deepseek41_gpu_test
      tests/libr4d_deepseek41_gpu_test.hip
      ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_planes.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml/lq_ggml_tables.cpp
    )
    set_source_files_properties(tests/libr4d_deepseek41_gpu_test.hip PROPERTIES
      LANGUAGE HIP COMPILE_OPTIONS "-ffp-contract=off")
    target_include_directories(libr4d_deepseek41_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
      ${CMAKE_CURRENT_SOURCE_DIR}/../deepseek41_ktq/ggml)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_deepseek41_gpu_test PRIVATE ktq_test_headers Threads::Threads ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_deepseek41_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_deepseek41_gpu_test PRIVATE radiance::abi Threads::Threads ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_deepseek41_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_deepseek41_gpu_test
      COMMAND libr4d_deepseek41_gpu_test $<TARGET_FILE:libr4d_deepseek41>)
    set_tests_properties(libr4d_deepseek41_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 180
      ENVIRONMENT "GPU_MAX_HW_QUEUES=16")
  endif()
endif()
