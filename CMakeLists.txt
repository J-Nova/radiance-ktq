# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 Nunze
# radiance-ktq -- standalone out-of-tree KTQ plugins for Radiance v2.13.0 (plugin ABI 53).
#
# Builds against an installed Radiance v2.13.0 SDK prefix without access to the engine source tree:
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/radiance-install
#   cmake --build build -j
#   ctest --test-dir build -L host --output-on-failure
#
# Individual plugins can be toggled with -DKTQ_BUILD_<NAME>=ON|OFF.

cmake_minimum_required(VERSION 3.24)
project(radiance_ktq_oot LANGUAGES C CXX)

set(KTQ_OOT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND CMAKE_MODULE_PATH "${KTQ_OOT_ROOT}/cmake")

find_package(radiance 53 REQUIRED)
include(KtqOotHelpers)
ktq_require_abi(53)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
rad_plugin_defaults()

option(KTQ_BUILD_TESTS     "Build host and device unit tests" ON)
option(KTQ_BUILD_HIP       "Build HIP device kernels when ROCm gfx12 is available" ON)
option(KTQ_BUILD_KERNELS   "Build ktqi gfx12 kernel plugin" ON)
option(KTQ_BUILD_QUANT     "Build ktqquant quantizer importer plugin" ON)
option(KTQ_BUILD_QWEN35    "Build qwen35_ktq multi-claim plugin (qwen35 + qwen35moe)" ON)
option(KTQ_BUILD_GEMMA4    "Build gemma4_ktq architecture plugin and libr4d_gemma4 gfx12 kernel plugin" ON)
option(KTQ_BUILD_BAILING         "Build bailing_ktq plugin" ON)
option(KTQ_BUILD_BAILING_KERNELS "Build libr4d_bailing gfx12 kernel plugin" ${KTQ_BUILD_HIP})
option(KTQ_BUILD_NEMOTRONH "Build nemotronh_ktq plugin" ON)
option(KTQ_BUILD_NEMOTRON35_EMBED "Build nemotron35_embed_ktq plugin (Nemotron-3.5-Embed/Rerank)" ON)
option(KTQ_BUILD_NEMOTRON35_DECISION "Build nemotron35_decision_ktq plugin (Nemotron-3.5-Decision-8B)" ON)
option(KTQ_BUILD_HY4       "Build hyv4flash_ktq architecture plugin and libr4d_hy4flash gfx12 kernel plugin" ON)
option(KTQ_BUILD_RICURSIVE "Build ricursive_ktq architecture plugin and libr4d_ricursive gfx12 kernel plugin" ON)
option(KTQ_BUILD_QWEN4     "Build qwen4_ktq multi-claim plugin (qwen4exp + qwen4moe + qwen4) and libr4d_qwen4moe gfx12 kernel plugin" ON)
option(KTQ_BUILD_QWEN4_PREFILL_KERNELS "Build libr4d_qwen4_prefill gfx12 prefill kernel plugin" ${KTQ_BUILD_HIP})
option(KTQ_BUILD_DEEPSEEK41 "Build deepseek41_ktq architecture plugin and libr4d_deepseek41 gfx12 kernel plugin (DeepSeek-V4.1-Flash)" ON)
option(KTQ_BUILD_MUSEGLIMMER "Build museglimmer_ktq architecture plugin and libr4d_museglimmer gfx12 kernel plugin" ON)
option(KTQ_BUILD_NEMOCHONK "Build nemochonk_ktq architecture plugin and libr4d_nemochonk gfx12 kernel plugin (NemoChonk / Mistral Large 5)" ON)
option(KTQ_BUILD_HEPH "Build ktqi_heph gfx12 kernel plugin (trellis-coded MXFP4 experts)" ${KTQ_BUILD_HIP})
option(KTQ_SKIP_EBLOCK_OP "Omit ktqi's embed_lookup_eblock rows (RadianceTP4-Lab SDKs ship their own 5-param embed_lookup_eblock in libavx/libref and ktq_eblock in libquant; ktqi's is 7-param)" OFF)
option(KTQ_BUILD_QUANTIZER "Build ktqquant.so quantizer/importer plugin (OFF skips plugins/ktquant cleanly for SDKs shipping their own)" ON)

if(KTQ_BUILD_TESTS)
  enable_testing()
endif()

# Enable HIP at root scope when the installed Radiance SDK has HIP and gfx12 targets.
set(KTQ_OOT_HIP OFF)
if((KTQ_BUILD_KERNELS OR KTQ_BUILD_GEMMA4 OR KTQ_BUILD_HY4 OR KTQ_BUILD_RICURSIVE OR KTQ_BUILD_QWEN4 OR KTQ_BUILD_BAILING_KERNELS OR KTQ_BUILD_QWEN4_PREFILL_KERNELS OR KTQ_BUILD_DEEPSEEK41 OR KTQ_BUILD_MUSEGLIMMER OR KTQ_BUILD_NEMOCHONK OR KTQ_BUILD_HEPH) AND KTQ_BUILD_HIP)
  if(RAD_HIP_FOUND AND NOT (DEFINED RAD_WITH_HIP AND RAD_WITH_HIP STREQUAL "OFF"))
    if(NOT DEFINED KTQ_OOT_GFX12_TARGETS OR NOT KTQ_OOT_GFX12_TARGETS)
      rad_plugin_gpu_targets(KTQ_OOT_GFX12_TARGETS "^gfx12")
    endif()
    if(NOT KTQ_OOT_GFX12_TARGETS AND DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_HIP_ARCHITECTURES)
      foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
        if(_arch MATCHES "^gfx12")
          list(APPEND KTQ_OOT_GFX12_TARGETS "${_arch}")
        endif()
      endforeach()
    endif()
    if(KTQ_OOT_GFX12_TARGETS)
      if(NOT DEFINED CMAKE_HIP_COMPILER AND EXISTS "/opt/rocm-repeatable/lib/llvm/bin/clang++")
        set(CMAKE_HIP_COMPILER "/opt/rocm-repeatable/lib/llvm/bin/clang++" CACHE FILEPATH "HIP compiler")
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "/opt/rocm" CACHE PATH "ROCm root for HIP compiler")
        string(APPEND CMAKE_HIP_FLAGS " --rocm-path=/opt/rocm")
      endif()
      if(NOT DEFINED RAD_HIP_VOPD_REPEATABLE AND CMAKE_HIP_COMPILER STREQUAL "/opt/rocm-repeatable/lib/llvm/bin/clang++")
        set(RAD_HIP_VOPD_REPEATABLE ON CACHE BOOL "HIP compiler has repeatable VOPD pairing")
      endif()
      set(CMAKE_HIP_ARCHITECTURES "${KTQ_OOT_GFX12_TARGETS}")
      enable_language(HIP)
      rad_hip_rule_fixes()
      set(KTQ_OOT_HIP ON)
    else()
      message(WARNING "KTQ_BUILD_HIP=ON, but no gfx12 GPU target was found in RAD_GPU_TARGETS or CMAKE_HIP_ARCHITECTURES; building host-only tests (GPU plugins skipped).")
    endif()
  else()
    message(WARNING "KTQ_BUILD_HIP=ON, but the installed Radiance SDK has HIP disabled; building host-only tests (GPU plugins skipped).")
  endif()
endif()

# ---------------------------------------------------------------- shared OOT layers (no .so)
# 1. Shared KTQ wire format, schemas, and C99 reference decoder.
add_library(ktq_import_headers INTERFACE)
target_include_directories(ktq_import_headers INTERFACE
  ${KTQ_OOT_ROOT}/common/ktqimport/include
  ${KTQ_OOT_ROOT}/common/ktqimport/common
  ${KTQ_OOT_ROOT}/common/heph
)
target_link_libraries(ktq_import_headers INTERFACE radiance::abi)

# Bit-exact C99 decoder objects: -ffp-contract=off prevents FMA contraction
# from shifting the Hadamard decode off the reference oracle.
add_library(ktq_import_c OBJECT
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktq_decode.c
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktqi_decode.c
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktq_hpack.c
)
set_target_properties(ktq_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
)
target_compile_options(ktq_import_c PRIVATE -ffp-contract=off -Wall -Wextra)
target_link_libraries(ktq_import_c PUBLIC ktq_import_headers)

# 2. Shared KTQ architecture helpers for all *_ktq architecture plugins.
find_package(Threads REQUIRED)
add_library(ktq_arch_common INTERFACE)
target_include_directories(ktq_arch_common INTERFACE
  ${KTQ_OOT_ROOT}/common/ktq_arch
)
target_link_libraries(ktq_arch_common INTERFACE ktq_import_headers Threads::Threads)

# 3. Standalone OOT host test headers (rad_test.h, arch_fakes.h).
add_library(ktq_test_headers INTERFACE)
target_include_directories(ktq_test_headers INTERFACE
  ${KTQ_OOT_ROOT}/common/tests
)
target_link_libraries(ktq_test_headers INTERFACE radiance::abi)

if(KTQ_BUILD_TESTS)
  add_executable(ktq_arch_m1_test
    common/tests/ktq_arch_m1_test.cpp
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_link_libraries(ktq_arch_m1_test PRIVATE ktq_arch_common ktq_test_headers)
  find_library(KTQ_TEST_LIBM m)
  if(KTQ_TEST_LIBM)
    target_link_libraries(ktq_arch_m1_test PRIVATE ${KTQ_TEST_LIBM})
  endif()
  add_test(NAME ktq_arch_m1_test COMMAND ktq_arch_m1_test)
  set_tests_properties(ktq_arch_m1_test PROPERTIES LABELS "host;unit;fast")

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME ktq_tools_unit_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${KTQ_OOT_ROOT}/tools/tests -p "test_*.py" -v
  )
  set_tests_properties(ktq_tools_unit_test PROPERTIES LABELS "host;unit;fast")
endif()

# ---------------------------------------------------------------- plugins
if(KTQ_BUILD_KERNELS)
  add_subdirectory(plugins/ktqi)
endif()
if(KTQ_BUILD_QUANT AND KTQ_BUILD_QUANTIZER)
  add_subdirectory(plugins/ktquant)
endif()
if(KTQ_BUILD_QWEN35)
  add_subdirectory(plugins/qwen35_ktq)
endif()
if(KTQ_BUILD_GEMMA4)
  add_subdirectory(plugins/gemma4_ktq)
  add_subdirectory(plugins/libr4d_gemma4)
endif()
if(KTQ_BUILD_BAILING)
  add_subdirectory(plugins/bailing_ktq)
endif()
if(KTQ_BUILD_BAILING_KERNELS)
  add_subdirectory(plugins/libr4d_bailing)
endif()
if(KTQ_BUILD_NEMOTRONH)
  add_subdirectory(plugins/nemotronh_ktq)
endif()
if(KTQ_BUILD_NEMOTRON35_EMBED)
  add_subdirectory(plugins/nemotron35_embed_ktq)
endif()
if(KTQ_BUILD_NEMOTRON35_DECISION)
  add_subdirectory(plugins/nemotron35_decision_ktq)
endif()
if(KTQ_BUILD_HY4)
  add_subdirectory(plugins/hyv4flash_ktq)
  add_subdirectory(plugins/libr4d_hy4flash)
endif()
if(KTQ_BUILD_RICURSIVE)
  add_subdirectory(plugins/ricursive_ktq)
  add_subdirectory(plugins/libr4d_ricursive)
endif()
if(KTQ_BUILD_QWEN4)
  add_subdirectory(plugins/qwen4_ktq)
  add_subdirectory(plugins/libr4d_qwen4moe)
endif()
if(KTQ_BUILD_QWEN4_PREFILL_KERNELS)
  add_subdirectory(plugins/libr4d_qwen4_prefill)
endif()
if(KTQ_BUILD_DEEPSEEK41)
  add_subdirectory(plugins/deepseek41_ktq)
  add_subdirectory(plugins/libr4d_deepseek41)
endif()
if(KTQ_BUILD_MUSEGLIMMER)
  add_subdirectory(plugins/museglimmer_ktq)
  add_subdirectory(plugins/libr4d_museglimmer)
endif()
if(KTQ_BUILD_NEMOCHONK)
  add_subdirectory(plugins/nemochonk_ktq)
  add_subdirectory(plugins/libr4d_nemochonk)
endif()
if(KTQ_BUILD_HEPH)
  add_subdirectory(plugins/ktqi_heph)
endif()

# Embed ELF .comment attribution into every built OOT plugin binary.
foreach(_ktq_plugin IN ITEMS
  ktqi
  ktqquant
  qwen35_ktq
  qwen4_ktq
  gemma4_ktq
  bailing_ktq
  nemotronh_ktq
  nemotron35_embed_ktq
  nemotron35_decision_ktq
  hyv4flash
  ricursive_ktq
  deepseek41_ktq
  museglimmer_ktq
  nemochonk_ktq
  libr4d_hy4flash
  libr4d_ricursive
  libr4d_qwen4moe
  libr4d_qwen4_prefill
  libr4d_bailing
  libr4d_deepseek41
  libr4d_museglimmer
  libr4d_nemochonk
  ktqi_heph
  libr4d_gemma4)
  if(TARGET ${_ktq_plugin})
    ktq_add_binary_ident(${_ktq_plugin})
  endif()
endforeach()
