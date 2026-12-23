# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 C_Tamas
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# Build RDNA 4 (gfx12xx) NemoChonk prefill and fused decode kernels (ABI 53).
set(R4D_BUILD_HIP OFF)
set(R4D_GPU_TARGETS "")

if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_nemochonk LANGUAGES CXX)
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

find_library(R4D_NEMO_LIBM m)

if(KTQ_BUILD_TESTS)
  add_library(libr4d_nemochonk_schema_probe MODULE
    tests/libr4d_nemochonk_schema_probe.cpp
    r4d_rows.cpp
    r4d_shapes.cpp
  )
  set_target_properties(libr4d_nemochonk_schema_probe PROPERTIES PREFIX "")
  target_include_directories(libr4d_nemochonk_schema_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d)
  target_link_libraries(libr4d_nemochonk_schema_probe PRIVATE radiance::abi)
  if(R4D_NEMO_LIBM)
    target_link_libraries(libr4d_nemochonk_schema_probe PRIVATE ${R4D_NEMO_LIBM})
  endif()
endif()

if(R4D_BUILD_HIP)
  set(R4D_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_gemm_f32_wmma.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_mqa_sparse_pair_h256.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_gdp_post_i8g.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_relu2_quant.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_wres_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ar_wres_write.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ar_wres_wht6.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ar_wres_nrank.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ar_wres_wht6_nrank.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_dsa_score_prefill.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_router_sigmoid_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_gdp_update_rsplit.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_gdp_chunk_nemo.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_layernorm_bf16.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_draft_ids_remap.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_sdsa_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_moe_mxfp4_decode.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_ple_conv_w4_bf16.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_mtp_fused.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_upstream_tamas.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_gemm_i8a8_nemo.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/r4d_nemo_engram.hip
  )
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/r4d_nemo_engram.hip
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

  rad_add_plugin(libr4d_nemochonk kernels
    SOURCES     r4d_rows.cpp r4d_shapes.cpp
    HIP_SOURCES ${R4D_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d
  )
  set_target_properties(libr4d_nemochonk PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  if(NOT COMMAND ktq_add_binary_ident AND EXISTS "${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/KtqOotHelpers.cmake")
  endif()
  if(COMMAND ktq_add_binary_ident)
    ktq_add_binary_ident(libr4d_nemochonk)
  endif()
  if(R4D_NEMO_LIBM)
    target_link_libraries(libr4d_nemochonk PRIVATE ${R4D_NEMO_LIBM})
  endif()

  if(KTQ_BUILD_TESTS)
    add_executable(libr4d_nemochonk_claim_test tests/libr4d_nemochonk_claim_test.cpp)
    target_include_directories(libr4d_nemochonk_claim_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_nemochonk_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_nemochonk_claim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_nemochonk_claim_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    add_test(NAME libr4d_nemochonk_claim_test
      COMMAND libr4d_nemochonk_claim_test $<TARGET_FILE:libr4d_nemochonk>)
    set_tests_properties(libr4d_nemochonk_claim_test PROPERTIES LABELS "host;unit;fast")

    add_executable(libr4d_nemochonk_gpu_test tests/libr4d_nemochonk_gpu_test.hip)
    set_source_files_properties(tests/libr4d_nemochonk_gpu_test.hip PROPERTIES LANGUAGE HIP)
    target_include_directories(libr4d_nemochonk_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_nemochonk_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_nemochonk_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_nemochonk_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_nemochonk_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_nemochonk_gpu_test
      COMMAND libr4d_nemochonk_gpu_test $<TARGET_FILE:libr4d_nemochonk>)
    set_tests_properties(libr4d_nemochonk_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 180
      ENVIRONMENT "GPU_MAX_HW_QUEUES=16")

    add_executable(libr4d_nemochonk_engram_gpu_test tests/libr4d_nemochonk_engram_gpu_test.hip)
    set_source_files_properties(tests/libr4d_nemochonk_engram_gpu_test.hip PROPERTIES
      LANGUAGE HIP
      COMPILE_OPTIONS "-ffp-contract=off")
    target_include_directories(libr4d_nemochonk_engram_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/r4d)
    if(TARGET ktq_test_headers)
      target_link_libraries(libr4d_nemochonk_engram_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
    else()
      target_include_directories(libr4d_nemochonk_engram_gpu_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
      target_link_libraries(libr4d_nemochonk_engram_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(libr4d_nemochonk_engram_gpu_test PROPERTIES
      HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
      HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
    add_test(NAME libr4d_nemochonk_engram_gpu_test
      COMMAND libr4d_nemochonk_engram_gpu_test $<TARGET_FILE:libr4d_nemochonk>)
    set_tests_properties(libr4d_nemochonk_engram_gpu_test PROPERTIES
      LABELS "gpu" RESOURCE_LOCK card TIMEOUT 180)
  endif()
endif()
