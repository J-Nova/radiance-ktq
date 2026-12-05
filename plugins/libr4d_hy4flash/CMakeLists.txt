# libr4d_hy4flash -- minimal RDNA4 (gfx12xx) kernel library for Hy4-flash (with Vision,
# Control Vectors, and Calibration/Quantisation support).
#
# Built in radiance's tree, or standalone against an installed radiance:
#   cmake -S libr4d_hy4flash -B build -DCMAKE_PREFIX_PATH=<radiance prefix>
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.24)
  project(libr4d_hy4flash LANGUAGES CXX HIP)
  find_package(radiance 47 REQUIRED)
  rad_plugin_defaults()
  option(KTQ_BUILD_TESTS "Build host and device unit tests" ON)
  if(KTQ_BUILD_TESTS)
    enable_testing()
  endif()
endif()

if(DEFINED KTQ_OOT_GFX12_TARGETS AND KTQ_OOT_GFX12_TARGETS)
  set(R4D_GPU_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
else()
  rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
  if(NOT R4D_GPU_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
    foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
      if(_arch MATCHES "^gfx12")
        list(APPEND R4D_GPU_TARGETS "${_arch}")
      endif()
    endforeach()
  endif()
endif()
if(NOT R4D_GPU_TARGETS)
  message(STATUS
    "libr4d_hy4flash: RDNA4 (gfx12xx) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

set(R4D_UNITS
  # Hy4-flash MLA + Sinks + KV streaming
  "r4d_mla_sink|"
  "r4d_mla_kv_bf16|"
  "r4d_attn_kv_sink_h256|"
  # Hy4-flash Sparse Indexer / QSA / DSA
  "r4d_idx_pool_gated_f32|"
  "r4d_idx_score_bf16|"
  "r4d_qsa_work_pool_tail_bf16|"
  "r4d_qsa_select_bf16|"
  "r4d_dsa|"
  # Hy4-flash Engram, iHC, DFly2, index utilities
  "r4d_engram_bf16|"
  "r4d_ihc_bf16|"
  "r4d_dfly|"
  "r4d_rowtopk_bf16|"
  # Hy4-flash MoE fused gather+i8g & Keyed Buffers
  "r4d_moe_gather_i8g|"
  "r4d_keyed|"
  # Quantisation & calibration
  "r4d_quant_act_fp8|"
  # TP2/TP4 iHC Junction Collectives
  "r4d_ar_entry|"
  "r4d_ar_ihc_junction|"
  # Model primitives, prefetch, sampler
  "r4d_model_bf16|"
  # Vision tower
  "r4d_vit_bf16|"
)

set(R4D_SRC "")
foreach(u ${R4D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr4d_hy4flash unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R4D_SRC "${src}")
endforeach()

find_package(Threads REQUIRED)

set(R4D_DECLARATION r4d_rows.cpp r4d_fp8_layout.cpp r4d_iqr_layout.cpp r4d_shapes.cpp
                    r4d_fuse.cpp r4d_hsimd.cpp r4d_host_ngram.cpp)
set_source_files_properties(r4d_host_ngram.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

rad_add_plugin(libr4d_hy4flash kernels
  SOURCES     ${R4D_DECLARATION}
  HIP_SOURCES ${R4D_SRC}
  GPU_TARGETS ${R4D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS        Threads::Threads)


set_target_properties(libr4d_hy4flash PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)

if(KTQ_BUILD_TESTS)
  add_executable(libr4d_hy4flash_gpu_test tests/libr4d_hy4flash_gpu_test.hip)
  set_source_files_properties(tests/libr4d_hy4flash_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(libr4d_hy4flash_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(TARGET ktq_test_headers)
    target_link_libraries(libr4d_hy4flash_gpu_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
  else()
    target_include_directories(libr4d_hy4flash_gpu_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../common/tests)
    target_link_libraries(libr4d_hy4flash_gpu_test PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  endif()
  set_target_properties(libr4d_hy4flash_gpu_test PROPERTIES
    HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
    HIP_ARCHITECTURES "${R4D_GPU_TARGETS}")
  add_test(NAME libr4d_hy4flash_gpu_test
    COMMAND libr4d_hy4flash_gpu_test $<TARGET_FILE:libr4d_hy4flash>)
  set_tests_properties(libr4d_hy4flash_gpu_test PROPERTIES
    LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
endif()

set(R4D_OVERRIDE_UNITS "" CACHE STRING
    "units of libr4d_hy4flash (as in R4D_UNITS, ';'-separated) to build as an override")
set(R4D_OVERRIDE_BASE "" CACHE FILEPATH
    "the libr4d_hy4flash.so the override is built over; empty for this tree's")
if(R4D_OVERRIDE_UNITS)
  set(R4D_UNIT_NAMES "")
  foreach(u ${R4D_UNITS})
    string(REGEX REPLACE "\\|.*$" "" unit "${u}")
    list(APPEND R4D_UNIT_NAMES ${unit})
  endforeach()
  set(R4D_OVERRIDE_SRC "")
  foreach(unit ${R4D_OVERRIDE_UNITS})
    string(REGEX REPLACE "\\.hip$" "" unit "${unit}")
    if(NOT unit IN_LIST R4D_UNIT_NAMES)
      message(FATAL_ERROR "R4D_OVERRIDE_UNITS names '${unit}', which is not a unit of libr4d_hy4flash")
    endif()
    list(APPEND R4D_OVERRIDE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  endforeach()
  set(R4D_OVERRIDE_OVER libr4d_hy4flash)
  if(R4D_OVERRIDE_BASE)
    set(R4D_OVERRIDE_OVER "${R4D_OVERRIDE_BASE}")
  endif()
  rad_add_kernel_override(libr4d_hy4flash_override BASE ${R4D_OVERRIDE_OVER}
    HIP_SOURCES ${R4D_OVERRIDE_SRC}
    GPU_TARGETS ${R4D_GPU_TARGETS}
    INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR}
    CUID_NAME   libr4d_hy4flash)
  set_target_properties(libr4d_hy4flash_override PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
endif()
