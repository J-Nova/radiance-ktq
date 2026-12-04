/* qwen4moe_exl3.cpp -- Qwen4-MoE (`model_type: qwen4_moe`) EXL3-V3 translation unit.
 *
 * One source builds two architecture plugins (same pattern as plugins/qwen35_exl3/qwen35moe_exl3.cpp):
 * Radiance strips underscores from HuggingFace's `model_type` to form `arch_id`, so:
 *   - `model_type: "qwen4_exp"` -> `("qwen4exp", "exl3")` (qwen4exp_exl3.so)
 *   - `model_type: "qwen4_moe"` -> `("qwen4moe", "exl3")` (qwen4moe_exl3.so)
 *
 * In huggingface/transformers#51678, `Qwen4Moe*` subclasses `Qwen4Exp*` directly with QSA
 * enabled by default (`indexer_head_dim=256`, `indexer_n_heads=4`, `indexer_kv_heads=1`,
 * `indexer_budget=2048`, `indexer_compress_ratio=4`), `layer_types` using `indexed_attention`,
 * and default geometry `hidden_size=2048`, `num_hidden_layers=40`, `16Q/2KV` (`gqa=8`),
 * `512` experts of `512` at top-10, `hc_count=4`, `hc_lowrank=320`.
 */
#define QWEN4_EXL3_NS qwen4moe_exl3
#define QWEN4_EXL3_PLUGIN_NAME "qwen4moe_exl3"
#define QWEN4_EXL3_ARCH_ID "qwen4moe"
#define QWEN4_EXL3_META_PREFIX "qwen4moe"
#define QWEN4_EXL3_DESC \
    "Qwen4-MoE (qwen4moe) EXL3-V3 architecture plugin: hybrid Gated DeltaNet / QSA, HyperConn, PLE, and EXL3-V3 MoE"
#include "qwen4exp_exl3.cpp"
