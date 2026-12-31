# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Hero422
# ktqi_heph -- RDNA4 (gfx12xx) kernels for trellis-coded MXFP4 experts, common/heph (ABI 54).
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(ktqi_heph LANGUAGES C CXX)
  find_package(radiance 54 REQUIRED)
  rad_plugin_defaults()
  option(KTQ_BUILD_TESTS "Build host and device unit tests" ON)
  option(KTQ_BUILD_HIP "Build HIP device kernels when ROCm gfx12 is available" ON)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()
  if(KTQ_BUILD_HIP AND RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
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

set(HEPH_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/../../common)
set(HEPH_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${HEPH_COMMON}/heph ${HEPH_COMMON}/r4d ${HEPH_COMMON})

if(KTQ_BUILD_TESTS)
  add_executable(heph_record_test ${HEPH_COMMON}/heph/tests/heph_record_test.c)
  add_executable(heph_circuit_test tests/heph_circuit_test.cpp)
  add_executable(heph_args_test tests/heph_args_test.cpp heph_rows.cpp)
  foreach(_t heph_record_test heph_circuit_test heph_args_test)
    target_include_directories(${_t} PRIVATE ${HEPH_INCLUDES})
    target_link_libraries(${_t} PRIVATE radiance::abi)
    add_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES LABELS "host;unit;fast")
  endforeach()

  add_library(ktqi_heph_schema_probe MODULE tests/heph_schema_probe.cpp heph_rows.cpp)
  set_target_properties(ktqi_heph_schema_probe PROPERTIES PREFIX "")
  target_compile_definitions(ktqi_heph_schema_probe PRIVATE HEPH_PROBE)
  target_include_directories(ktqi_heph_schema_probe PRIVATE ${HEPH_INCLUDES})
  target_link_libraries(ktqi_heph_schema_probe PRIVATE radiance::abi)

  if(TARGET ktq_arch_common)
    add_executable(heph_moe_bank_test tests/heph_moe_bank_test.cpp)
    target_include_directories(heph_moe_bank_test PRIVATE ${HEPH_INCLUDES} ${HEPH_COMMON}/ktq_arch ${HEPH_COMMON}/tests)
    target_link_libraries(heph_moe_bank_test PRIVATE ktq_arch_common radiance::abi)
    add_test(NAME heph_moe_bank_test COMMAND heph_moe_bank_test)
    set_tests_properties(heph_moe_bank_test PROPERTIES LABELS "host;unit;fast")
  endif()
endif()

if(R4D_BUILD_HIP)
  rad_add_plugin(ktqi_heph kernels
    SOURCES     heph_rows.cpp
    HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_decode.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_decode_down.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_decode_flash_up.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_decode_flash_flex.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_decode_flash_7168.hip
                ${CMAKE_CURRENT_SOURCE_DIR}/r4d_heph_prefill.hip
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${HEPH_INCLUDES}
  )
  set_target_properties(ktqi_heph PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(ktqi_heph)
  endif()

  if(KTQ_BUILD_TESTS)
    add_executable(ktqi_heph_gpu_test tests/heph_gpu_test.cpp)
    set_source_files_properties(tests/heph_gpu_test.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(ktqi_heph_gpu_test PRIVATE ${HEPH_INCLUDES})
    target_link_libraries(ktqi_heph_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    set_target_properties(ktqi_heph_gpu_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME ktqi_heph_gpu_test COMMAND ktqi_heph_gpu_test $<TARGET_FILE:ktqi_heph>)
    set_tests_properties(ktqi_heph_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 1200 SKIP_RETURN_CODE 77)
  endif()
endif()
