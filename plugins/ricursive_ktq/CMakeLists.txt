# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Deadcode, keptn42, and the radiance contributors
# plugins/ricursive_ktq/CMakeLists.txt -- Ricursive (Ripple-65B-Preview) KTQ architecture plugin (ABI 49).

rad_add_plugin(ricursive_ktq architectures
  SOURCES ricursive_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(ricursive_ktq_test tests/ricursive_ktq_test.cpp)
  target_include_directories(ricursive_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ricursive_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME ricursive_ktq_test COMMAND ricursive_ktq_test)
  set_tests_properties(ricursive_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(ricursive_ktq_claim_test tests/ricursive_ktq_claim_test.cpp
    PLUGIN_TARGETS ricursive_ktq)
endif()
