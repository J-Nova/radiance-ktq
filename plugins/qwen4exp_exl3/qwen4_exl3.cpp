/* qwen4_exl3.cpp -- Qwen4 dense (`model_type: qwen4`) EXL3-V3 translation unit.
 *
 * Builds `qwen4_exl3.so` claiming `("qwen4", "exl3")` from the shared Qwen4 trunk
 * (`qwen4exp_exl3.cpp`) with `QWEN4_EXL3_DENSE=1`:
 * - Hybrid Gated DeltaNet (`linear_attention`) + QSA sparse attention (`indexed_attention`)
 * - Wide GatedResidual (HyperConn, `hc_count=4`, `hc_lowrank=320`)
 * - Dense SwiGLU MLP (`MlpHcEXL3`, stacked EXL3-V3 or BF16 `gate_proj | up_proj` + `down_proj`)
 * - No PLE / n-gram table
 * - BF16 vision/video tower (`VisionTower`) and optional dense 1-layer QSA MTP head (`MtpHcDenseEXL3`)
 *
 * Matches `Qwen4TextConfig` / `Qwen4ForConditionalGeneration` in huggingface/transformers#51678
 * (reference checkpoint: `Qwen/Qwen4-27B`).
 */
#define QWEN4_EXL3_DENSE 1
#define QWEN4_EXL3_NS qwen4_exl3
#define QWEN4_EXL3_PLUGIN_NAME "qwen4_exl3"
#define QWEN4_EXL3_ARCH_ID "qwen4"
#define QWEN4_EXL3_META_PREFIX "qwen4"
#define QWEN4_EXL3_DESC \
    "Qwen4 dense (qwen4) EXL3-V3 architecture plugin: hybrid Gated DeltaNet / QSA, HyperConn, and dense EXL3-V3 SwiGLU MLP"
#include "qwen4exp_exl3.cpp"
