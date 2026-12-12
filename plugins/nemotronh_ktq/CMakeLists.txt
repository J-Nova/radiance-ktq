# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Deadcode, keptn42, and the radiance contributors
# plugins/nemotronh_ktq/CMakeLists.txt -- Nemotron-H (nemotron_h_omni/puzzle) KTQ architecture plugin (ABI 50).

rad_add_plugin(nemotronh_ktq architectures
  SOURCES nemotronh_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(nemotronh_ktq_test tests/nemotronh_ktq_test.cpp)
  target_include_directories(nemotronh_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(nemotronh_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME nemotronh_ktq_test COMMAND nemotronh_ktq_test)
  set_tests_properties(nemotronh_ktq_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(nemotronh_ktq_claim_test tests/nemotronh_ktq_claim_test.cpp
    PLUGIN_TARGETS nemotronh_ktq)
endif()
