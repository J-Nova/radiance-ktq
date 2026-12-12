# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Deadcode, Hero422, keptn42, and the radiance contributors
# plugins/qwen35_ktq/CMakeLists.txt -- Qwen3.5 dense and MoE KTQ multi-claim plugin (ABI 50).

rad_add_plugin(qwen35_ktq architectures
  SOURCES qwen35_ktq_plugin.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(qwen35_ktq_test tests/qwen35_ktq_test.cpp)
  target_include_directories(qwen35_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(qwen35_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME qwen35_ktq_test COMMAND qwen35_ktq_test)
  set_tests_properties(qwen35_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(qwen35_ktq_claim_test tests/qwen35_ktq_claim_test.cpp
    PLUGIN_TARGETS qwen35_ktq)
endif()
