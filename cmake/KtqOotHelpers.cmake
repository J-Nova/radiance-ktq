# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# KtqOotHelpers.cmake -- shared ABI guard, binary ident, and OOT test helpers.

include_guard(GLOBAL)

set(KTQ_RADIANCE_VERSION "2.14.0")
set(KTQ_RADIANCE_ABI 54)
set(KTQ_GIT_REV "" CACHE STRING "Optional override for short git revision embedded in plugin .comment section")

# Resolve the short git revision once per CMake configure pass and register
# HEAD / branch ref files as configure dependencies.
function(_ktq_resolve_git_rev out_var helpers_dir)
  get_property(_cached GLOBAL PROPERTY _KTQ_RESOLVED_GIT_REV)
  if(DEFINED _cached AND NOT "${_cached}" STREQUAL "")
    set(${out_var} "${_cached}" PARENT_SCOPE)
    return()
  endif()
  set(_raw_rev "${KTQ_GIT_REV}")
  if("${_raw_rev}" STREQUAL "" AND EXISTS "${helpers_dir}/../.git")
    find_package(Git QUIET)
    if(GIT_FOUND)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${helpers_dir}/.." rev-parse --short=10 HEAD
        OUTPUT_VARIABLE _ktq_git_rev
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _ktq_git_rc
      )
      if(_ktq_git_rc EQUAL 0 AND NOT "${_ktq_git_rev}" STREQUAL "")
        set(_raw_rev "${_ktq_git_rev}")
      endif()
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${helpers_dir}/.." rev-parse --git-path HEAD
        OUTPUT_VARIABLE _ktq_git_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _ktq_head_rc
      )
      if(_ktq_head_rc EQUAL 0 AND NOT "${_ktq_git_head}" STREQUAL "")
        if(NOT IS_ABSOLUTE "${_ktq_git_head}")
          get_filename_component(_ktq_git_head "${helpers_dir}/../${_ktq_git_head}" ABSOLUTE)
        endif()
        if(EXISTS "${_ktq_git_head}")
          set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ktq_git_head}")
        endif()
      endif()
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${helpers_dir}/.." symbolic-ref -q HEAD
        OUTPUT_VARIABLE _ktq_git_symref
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE _ktq_symref_rc
      )
      if(_ktq_symref_rc EQUAL 0 AND NOT "${_ktq_git_symref}" STREQUAL "")
        execute_process(
          COMMAND "${GIT_EXECUTABLE}" -C "${helpers_dir}/.." rev-parse --git-path "${_ktq_git_symref}"
          OUTPUT_VARIABLE _ktq_git_ref_path
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET
          RESULT_VARIABLE _ktq_ref_rc
        )
        if(_ktq_ref_rc EQUAL 0 AND NOT "${_ktq_git_ref_path}" STREQUAL "")
          if(NOT IS_ABSOLUTE "${_ktq_git_ref_path}")
            get_filename_component(_ktq_git_ref_path "${helpers_dir}/../${_ktq_git_ref_path}" ABSOLUTE)
          endif()
          if(EXISTS "${_ktq_git_ref_path}")
            set_property(DIRECTORY "${CMAKE_SOURCE_DIR}" APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ktq_git_ref_path}")
          endif()
        endif()
      endif()
    endif()
  endif()
  if("${_raw_rev}" STREQUAL "")
    set(_raw_rev "unknown")
  endif()
  set_property(GLOBAL PROPERTY _KTQ_RESOLVED_GIT_REV "${_raw_rev}")
  set(${out_var} "${_raw_rev}" PARENT_SCOPE)
endfunction()

# Embed a zero-runtime-overhead ELF .comment attribution record into an OOT plugin binary.
# Users can inspect it with `readelf -p .comment <plugin>.so` or `strings <plugin>.so`.
# The section has no SHF_ALLOC runtime footprint and does not alter GPU device code objects.
function(ktq_add_binary_ident target)
  if(NOT TARGET "${target}")
    return()
  endif()
  get_target_property(_has_ident "${target}" _KTQ_HAS_BINARY_IDENT)
  if(_has_ident)
    return()
  endif()
  set(_helpers_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  _ktq_resolve_git_rev(_raw_rev "${_helpers_dir}")
  string(REGEX REPLACE "[^A-Za-z0-9._+-]" "_" _KTQ_IDENT_TARGET "${target}")
  string(REGEX REPLACE "[^A-Za-z0-9._+-]" "_" _KTQ_IDENT_REV "${_raw_rev}")
  string(REGEX REPLACE "[^A-Za-z0-9._+-]" "_" _KTQ_IDENT_RAD_VER "${KTQ_RADIANCE_VERSION}")
  string(REGEX REPLACE "[^A-Za-z0-9._+-]" "_" _KTQ_IDENT_RAD_ABI "${KTQ_RADIANCE_ABI}")
  get_target_property(_tgt_bin_dir "${target}" BINARY_DIR)
  if(NOT _tgt_bin_dir)
    set(_tgt_bin_dir "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  set(_ident_cpp "${_tgt_bin_dir}/ktq_ident_${target}.cpp")
  configure_file(
    "${_helpers_dir}/ktq_binary_ident.cpp.in"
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
