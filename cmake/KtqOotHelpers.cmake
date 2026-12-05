# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42
# KtqOotHelpers.cmake -- shared ABI 47 guard, C99 decoder contract and OOT test helpers.

include_guard(GLOBAL)

function(ktq_require_abi47)
  if(NOT DEFINED RADIANCE_ABI_VERSION)
    message(FATAL_ERROR "RADIANCE_ABI_VERSION is not defined; call find_package(radiance 47 REQUIRED) first")
  endif()
  if(NOT RADIANCE_ABI_VERSION EQUAL 47)
    message(FATAL_ERROR
      "radiance-ktq-oot requires Radiance plugin ABI 47; found ABI ${RADIANCE_ABI_VERSION}. "
      "Point CMAKE_PREFIX_PATH at a Radiance v2.5.x install prefix.")
  endif()
endfunction()

# Add an architecture claim test that dlopens the built plugin .so with RTLD_NOW against
# the standalone OOT host stubs (no rad_core dependency).
function(ktq_add_claim_test target source)
  cmake_parse_arguments(C "" "" "PLUGIN_TARGETS" ${ARGN})
  add_executable(${target}
    ${source}
    ${KTQ_OOT_ROOT}/common/tests/oot_claim_stubs.cpp
  )
  set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
  target_include_directories(${target} PRIVATE
    ${KTQ_OOT_ROOT}/common/tests
    ${RADIANCE_INCLUDE_DIR}
  )
  target_link_libraries(${target} PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set(_files "")
  foreach(_pt IN LISTS C_PLUGIN_TARGETS)
    list(APPEND _files $<TARGET_FILE:${_pt}>)
  endforeach()
  add_test(NAME ${target} COMMAND ${target} ${_files})
  set_tests_properties(${target} PROPERTIES LABELS "host;unit;fast")
endfunction()
