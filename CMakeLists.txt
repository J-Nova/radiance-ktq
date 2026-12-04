# radiance-ktq-oot -- standalone out-of-tree KTQ plugins for Radiance (plugin ABI 47).
#
# Builds against an installed Radiance v2.5.x SDK prefix without access to the engine source tree:
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/radiance-install
#   cmake --build build -j
#   ctest --test-dir build -L host --output-on-failure
#
# Individual plugins can be toggled with -DKTQ_BUILD_<NAME>=ON|OFF.

cmake_minimum_required(VERSION 3.24)
project(radiance_ktq_oot LANGUAGES C CXX)

set(KTQ_OOT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
# TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5 (#76).
set(EXL3_OOT_ROOT ${KTQ_OOT_ROOT})
list(APPEND CMAKE_MODULE_PATH "${KTQ_OOT_ROOT}/cmake")

find_package(radiance 47 REQUIRED)
include(KtqOotHelpers)
# TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5 (#76).
include(Exl3OotHelpers)
ktq_require_abi47()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
rad_plugin_defaults()

# Helper to define canonical KTQ_BUILD_* options with transitional EXL3_BUILD_* aliases
# (TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5, issue #76).
macro(_ktq_option_with_legacy ktq_var exl3_var help_text default_val)
  if(DEFINED ${exl3_var} AND NOT DEFINED ${ktq_var})
    option(${ktq_var} "${help_text}" "${${exl3_var}}")
  else()
    option(${ktq_var} "${help_text}" "${default_val}")
  endif()
  set(${exl3_var} "${${ktq_var}}")
endmacro()

_ktq_option_with_legacy(KTQ_BUILD_TESTS     EXL3_BUILD_TESTS     "Build host and device unit tests" ON)
_ktq_option_with_legacy(KTQ_BUILD_HIP       EXL3_BUILD_HIP       "Build HIP device kernels when ROCm gfx12 is available" ON)
_ktq_option_with_legacy(KTQ_BUILD_KERNELS   EXL3_BUILD_KERNELS   "Build ktqi gfx12 kernel plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_QUANT     EXL3_BUILD_QUANT     "Build ktqquant quantiser importer plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_QWEN35    EXL3_BUILD_QWEN35    "Build qwen35_ktq multi-claim plugin (qwen35 + qwen35moe)" ON)
_ktq_option_with_legacy(KTQ_BUILD_GEMMA4    EXL3_BUILD_GEMMA4    "Build gemma4_ktq plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_BAILING   EXL3_BUILD_BAILING   "Build bailing_ktq plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_NEMOTRONH EXL3_BUILD_NEMOTRONH "Build nemotronh_ktq plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_HY4       EXL3_BUILD_HY4       "Build hyv4flash_ktq architecture plugin and libr4d_hy4flash gfx12 kernel plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_RICURSIVE EXL3_BUILD_RICURSIVE "Build ricursive_ktq architecture plugin and libr4d_ricursive gfx12 kernel plugin" ON)
_ktq_option_with_legacy(KTQ_BUILD_QWEN4     EXL3_BUILD_QWEN4     "Build qwen4_ktq multi-claim plugin (qwen4exp + qwen4moe + qwen4) and libr4d_qwen4moe gfx12 kernel plugin" ON)

if(KTQ_BUILD_TESTS)
  enable_testing()
endif()

# Enable HIP at root scope when the installed Radiance SDK has HIP and gfx12 targets.
set(KTQ_OOT_HIP OFF)
if(NOT DEFINED KTQ_OOT_GFX12_TARGETS AND DEFINED EXL3_OOT_GFX12_TARGETS)
  set(KTQ_OOT_GFX12_TARGETS "${EXL3_OOT_GFX12_TARGETS}")
endif()
if((KTQ_BUILD_KERNELS OR KTQ_BUILD_HY4 OR KTQ_BUILD_RICURSIVE OR KTQ_BUILD_QWEN4) AND KTQ_BUILD_HIP)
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
# TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5 (#76).
set(EXL3_OOT_HIP ${KTQ_OOT_HIP})
set(EXL3_OOT_GFX12_TARGETS "${KTQ_OOT_GFX12_TARGETS}")

# ---------------------------------------------------------------- shared OOT layers (no .so)
# 1. Shared KTQ wire format, schemas and C99 reference decoder.
add_library(ktq_import_headers INTERFACE)
target_include_directories(ktq_import_headers INTERFACE
  ${KTQ_OOT_ROOT}/common/ktqimport/include
  ${KTQ_OOT_ROOT}/common/ktqimport/common
)
target_link_libraries(ktq_import_headers INTERFACE radiance::abi)

# Bit-exact C99 decoder objects: -ffp-contract=off is required everywhere (plugins and tests)
# so FMA contraction never shifts the Hadamard decode off the reference oracle.
add_library(ktq_import_c OBJECT
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktq_decode.c
  ${KTQ_OOT_ROOT}/common/ktqimport/common/ktqi_decode.c
)
set_target_properties(ktq_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
)
target_compile_options(ktq_import_c PRIVATE -ffp-contract=off -Wall -Wextra)
target_link_libraries(ktq_import_c PUBLIC ktq_import_headers)

# 2. Shared KTQ architecture helpers (single source for *_ktq architecture plugins).
add_library(ktq_arch_common INTERFACE)
target_include_directories(ktq_arch_common INTERFACE
  ${KTQ_OOT_ROOT}/common/ktq_arch
)
target_link_libraries(ktq_arch_common INTERFACE ktq_import_headers)

# 3. Standalone OOT host test headers (rad_test.h, arch_fakes.h).
add_library(ktq_test_headers INTERFACE)
target_include_directories(ktq_test_headers INTERFACE
  ${KTQ_OOT_ROOT}/common/tests
)
target_link_libraries(ktq_test_headers INTERFACE radiance::abi)

# ---- TRANSITIONAL WP-1..WP-4 COMPAT TARGETS; REMOVED IN WP-5 (#76) ----
if(EXISTS "${KTQ_OOT_ROOT}/common/exl3import/include/exl3i_encoding.h")
  add_library(exl3_import_headers INTERFACE)
  target_include_directories(exl3_import_headers INTERFACE
    ${KTQ_OOT_ROOT}/common/exl3import/include
    ${KTQ_OOT_ROOT}/common/exl3import/common
  )
  target_link_libraries(exl3_import_headers INTERFACE radiance::abi)

  add_library(exl3_import_c OBJECT
    ${KTQ_OOT_ROOT}/common/exl3import/common/exl3_decode.c
    ${KTQ_OOT_ROOT}/common/exl3import/common/exl3i_decode.c
  )
  set_target_properties(exl3_import_c PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
  )
  target_compile_options(exl3_import_c PRIVATE -ffp-contract=off -Wall -Wextra)
  target_link_libraries(exl3_import_c PUBLIC exl3_import_headers)
endif()

if(EXISTS "${KTQ_OOT_ROOT}/common/exl3_arch/exl3_dense_op.h")
  add_library(exl3_arch_common INTERFACE)
  target_include_directories(exl3_arch_common INTERFACE
    ${KTQ_OOT_ROOT}/common/exl3_arch
  )
  target_link_libraries(exl3_arch_common INTERFACE exl3_import_headers)
endif()

add_library(exl3_test_headers ALIAS ktq_test_headers)
# ---- END TRANSITIONAL COMPAT TARGETS ----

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

  # TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5 (#76).
  if(TARGET exl3_arch_common AND EXISTS "${KTQ_OOT_ROOT}/common/tests/exl3_arch_m1_test.cpp"
     AND EXISTS "${KTQ_OOT_ROOT}/plugins/hyv4flash_exl3/hyv4flash_moe.h")
    add_executable(exl3_arch_m1_test common/tests/exl3_arch_m1_test.cpp)
    target_link_libraries(exl3_arch_m1_test PRIVATE exl3_arch_common exl3_test_headers)
    add_test(NAME exl3_arch_m1_test COMMAND exl3_arch_m1_test)
    set_tests_properties(exl3_arch_m1_test PROPERTIES LABELS "host;unit;fast")
  endif()

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(
    NAME ktq_tools_unit_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover -s ${KTQ_OOT_ROOT}/tools/tests -p "test_*.py" -v
  )
  set_tests_properties(ktq_tools_unit_test PROPERTIES LABELS "host;unit;fast")
endif()

# ---------------------------------------------------------------- plugins
# Conditional ktq / legacy exl3 directory guards keep every intermediate WP-1..WP-4 PR green
# (legacy fallback branches removed in WP-5, issue #76).
macro(_ktq_add_plugin_subdir opt_var ktq_dir legacy_dir)
  if(${opt_var})
    if(EXISTS "${KTQ_OOT_ROOT}/${ktq_dir}/CMakeLists.txt")
      add_subdirectory(${ktq_dir})
    elseif(EXISTS "${KTQ_OOT_ROOT}/${legacy_dir}/CMakeLists.txt")
      add_subdirectory(${legacy_dir})
    endif()
  endif()
endmacro()

_ktq_add_plugin_subdir(KTQ_BUILD_KERNELS   plugins/ktqi          plugins/exl3i)
_ktq_add_plugin_subdir(KTQ_BUILD_QUANT     plugins/ktqquant      plugins/exl3quant)
_ktq_add_plugin_subdir(KTQ_BUILD_QWEN35    plugins/qwen35_ktq    plugins/qwen35_exl3)
_ktq_add_plugin_subdir(KTQ_BUILD_GEMMA4    plugins/gemma4_ktq    plugins/gemma4_exl3)
_ktq_add_plugin_subdir(KTQ_BUILD_BAILING   plugins/bailing_ktq   plugins/bailing_exl3)
_ktq_add_plugin_subdir(KTQ_BUILD_NEMOTRONH plugins/nemotronh_ktq plugins/nemotronh_exl3)

if(KTQ_BUILD_HY4)
  _ktq_add_plugin_subdir(KTQ_BUILD_HY4 plugins/hyv4flash_ktq plugins/hyv4flash_exl3)
  if(KTQ_OOT_HIP)
    add_subdirectory(plugins/libr4d_hy4flash)
  endif()
endif()
if(KTQ_BUILD_RICURSIVE)
  _ktq_add_plugin_subdir(KTQ_BUILD_RICURSIVE plugins/ricursive_ktq plugins/ricursive_exl3)
  add_subdirectory(plugins/libr4d_ricursive)
endif()
if(KTQ_BUILD_QWEN4)
  _ktq_add_plugin_subdir(KTQ_BUILD_QWEN4 plugins/qwen4_ktq plugins/qwen4exp_exl3)
  add_subdirectory(plugins/libr4d_qwen4moe)
endif()
