# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Nunze
# plugins/deepseek41_ktq/CMakeLists.txt -- DeepSeek-V4.1-Flash KTQ architecture plugin (ABI 50).

rad_add_plugin(deepseek41_ktq architectures
  SOURCES
    deepseek41_ktq.cpp
    ggml/lq_ggml_planes.cpp
    ggml/lq_ggml_tables.cpp
  INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml
  LIBS ktq_arch_common
)
target_compile_definitions(deepseek41_ktq PRIVATE RAD_ARCH_HAVE_GGML=1)

if(KTQ_BUILD_TESTS)
  add_executable(deepseek41_ktq_test
    tests/deepseek41_ktq_test.cpp
    ggml/lq_ggml_planes.cpp
    ggml/lq_ggml_tables.cpp
  )
  target_compile_definitions(deepseek41_ktq_test PRIVATE RAD_ARCH_HAVE_GGML=1)
  target_include_directories(deepseek41_ktq_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml
  )
  target_link_libraries(deepseek41_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME deepseek41_ktq_test COMMAND deepseek41_ktq_test)
  set_tests_properties(deepseek41_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(deepseek41_ktq_claim_test tests/deepseek41_ktq_claim_test.cpp
    PLUGIN_TARGETS deepseek41_ktq)
endif()
