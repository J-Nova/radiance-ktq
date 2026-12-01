# plugins/hyv4flash_exl3/CMakeLists.txt -- Tencent Hy4-flash EXL3-V3 architecture plugin (ABI 46).

rad_add_plugin(hyv4flash architectures
  SOURCES hyv4flash.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS exl3_arch_common
)

if(EXL3_BUILD_TESTS)
  exl3_add_claim_test(hyv4flash_claim_test tests/hyv4flash_claim_test.cpp
    PLUGIN_TARGETS hyv4flash)
endif()
