# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# KtqOotHelpers.cmake -- shared ABI guard, C99 decoder contract and OOT test helpers.

include_guard(GLOBAL)

set(KTQ_RADIANCE_VERSION "2.10.1")
set(KTQ_RADIANCE_ABI 51)
set(_KTQ_HELPERS_DIR "${CMAKE_CURRENT_LIST_DIR}")

if(NOT DEFINED KTQ_GIT_REV OR "${KTQ_GIT_REV}" STREQUAL "")
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${_KTQ_HELPERS_DIR}/.." rev-parse --short=10 HEAD
      OUTPUT_VARIABLE _ktq_git_rev
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
      RESULT_VARIABLE _ktq_git_rc
    )
    if(_ktq_git_rc EQUAL 0 AND NOT "${_ktq_git_rev}" STREQUAL "")
      set(KTQ_GIT_REV "${_ktq_git_rev}" CACHE STRING "Short git revision embedded in plugin .comment section")
    endif()
  endif()
  if(NOT DEFINED KTQ_GIT_REV OR "${KTQ_GIT_REV}" STREQUAL "")
    set(KTQ_GIT_REV "unknown" CACHE STRING "Short git revision embedded in plugin .comment section")
  endif()
endif()

# Embed a zero-runtime-overhead ELF .comment attribution record into an OOT plugin binary.
# Visible via `readelf -p .comment <plugin>.so` and `strings <plugin>.so`, with no SHF_ALLOC
# runtime footprint and no change to GPU device code objects.
function(ktq_add_binary_ident target)
  if(NOT TARGET "${target}")
    return()
  endif()
  get_target_property(_has_ident "${target}" _KTQ_HAS_BINARY_IDENT)
  if(_has_ident)
    return()
  endif()
  set(_KTQ_IDENT_TARGET "${target}")
  set(_KTQ_IDENT_REV "${KTQ_GIT_REV}")
  set(_ident_cpp "${CMAKE_CURRENT_BINARY_DIR}/ktq_ident_${target}.cpp")
  configure_file(
    "${_KTQ_HELPERS_DIR}/ktq_binary_ident.cpp.in"
    "${_ident_cpp}"
    @ONLY
  )
  target_sources("${target}" PRIVATE "${_ident_cpp}")
  set_target_properties("${target}" PROPERTIES _KTQ_HAS_BINARY_IDENT TRUE)
endfunction()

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
