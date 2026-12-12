# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Code000, Deadcode, keptn42, and the radiance contributors
# plugins/hyv4flash_ktq/CMakeLists.txt -- Tencent Hy4-flash KTQ architecture plugin (ABI 49).

rad_add_plugin(hyv4flash architectures
  SOURCES hyv4flash.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(hyv4flash_test tests/hyv4flash_test.cpp)
  target_compile_definitions(hyv4flash_test PRIVATE KTQ_TEST_HOOKS=1)
  target_include_directories(hyv4flash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(hyv4flash_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME hyv4flash_test COMMAND hyv4flash_test)
  set_tests_properties(hyv4flash_test PROPERTIES LABELS "host;unit;fast")

  ktq_add_claim_test(hyv4flash_claim_test tests/hyv4flash_claim_test.cpp
    PLUGIN_TARGETS hyv4flash)

  find_package(Threads REQUIRED)
  add_executable(hy4_ngram_host_test
    tests/hy4_ngram_host_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d_hy4flash/r4d_host_ngram.cpp
  )
  target_include_directories(hy4_ngram_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../libr4d_hy4flash
  )
  target_compile_options(hy4_ngram_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(hy4_ngram_host_test PRIVATE
    radiance::abi
    ktq_test_headers
    Threads::Threads
  )
  add_test(NAME hy4_ngram_host_test COMMAND hy4_ngram_host_test)
  set_tests_properties(hy4_ngram_host_test PROPERTIES LABELS "host;unit;fast")
endif()
