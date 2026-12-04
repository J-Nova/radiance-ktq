# Exl3OotHelpers.cmake -- TRANSITIONAL WP-1..WP-4 COMPAT; REMOVED IN WP-5 (#76).
# Forwards legacy helper names to KtqOotHelpers.cmake while unmigrated plugins transition.

include_guard(GLOBAL)
include(KtqOotHelpers)

function(exl3_require_abi47)
  ktq_require_abi47()
endfunction()

function(exl3_add_claim_test target source)
  ktq_add_claim_test(${target} ${source} ${ARGN})
endfunction()
