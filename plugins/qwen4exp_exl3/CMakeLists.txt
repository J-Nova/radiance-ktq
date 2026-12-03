# plugins/qwen4exp_exl3/CMakeLists.txt -- Qwen4-Exp, Qwen4-MoE, and Qwen4 dense EXL3-V3 architecture plugins (ABI 46).

rad_add_plugin(qwen4exp_exl3 architectures
  SOURCES qwen4exp_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

rad_add_plugin(qwen4moe_exl3 architectures
  SOURCES qwen4moe_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

rad_add_plugin(qwen4_exl3 architectures
  SOURCES qwen4_exl3.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  add_executable(qwen4exp_exl3_test tests/qwen4exp_exl3_test.cpp)
  target_include_directories(qwen4exp_exl3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(qwen4exp_exl3_test PRIVATE exl3_arch_common exl3_test_headers)
  add_test(NAME qwen4exp_exl3_test COMMAND qwen4exp_exl3_test)
  set_tests_properties(qwen4exp_exl3_test PROPERTIES LABELS "host;unit;fast")

  exl3_add_claim_test(qwen4exp_exl3_claim_test tests/qwen4exp_exl3_claim_test.cpp
    PLUGIN_TARGETS qwen4exp_exl3 qwen4moe_exl3 qwen4_exl3)
endif()
