# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# KtqOotHelpers.cmake -- shared ABI guard, C99 decoder contract and OOT test helpers.

include_guard(GLOBAL)

set(KTQ_RADIANCE_VERSION "2.10.1")
set(KTQ_RADIANCE_ABI 51)

function(ktq_require_abi)
  if(ARGC GREATER 0)
    set(_expected "${ARGV0}")
  else()
    set(_expected "${KTQ_RADIANCE_ABI}")
  endif()
  if(NOT DEFINED RADIANCE_ABI_VERSION)
    message(FATAL_ERROR "RADIANCE_ABI_VERSION is not defined; call find_package(radiance ${_expected} REQUIRED) first")
  endif()
  if(NOT RADIANCE_ABI_VERSION EQUAL ${_expected})
    message(FATAL_ERROR
      "radiance-ktq requires Radiance plugin ABI ${_expected}; found ABI ${RADIANCE_ABI_VERSION}. "
      "Point CMAKE_PREFIX_PATH at a Radiance v${KTQ_RADIANCE_VERSION} install prefix.")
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
