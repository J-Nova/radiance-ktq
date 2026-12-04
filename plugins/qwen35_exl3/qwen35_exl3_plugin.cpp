/* qwen35_exl3_plugin.cpp -- multi-claim ABI 47 architecture plugin for Qwen3.5 / 3.6 / 3.8
 * dense (`qwen35`) and routed MoE (`qwen35moe`, e.g. Ornith-1.5-35B-A3B) EXL3-V3 containers.
 *
 * One .so exports both `(arch_id, "exl3")` claims via RAD_ARCH_PLUGIN_CLAIMS_NAMED with
 * RAD_ARCH_CLAIM_NO_IMPORTS and dispatches per instance slot to the dense or routed
 * implementation compiled from qwen35_exl3.cpp.
 */
#define RAD_ARCH_NO_EXPORTS 1
#include "qwen35_exl3.cpp"

#undef QWEN35_EXL3_MOE
#undef QWEN35_EXL3_NS
#undef QWEN35_EXL3_PLUGIN_NAME
#undef QWEN35_EXL3_ARCH_ID
#undef QWEN35_EXL3_DESC
#define QWEN35_EXL3_MOE 1
#define QWEN35_EXL3_NS qwen35moe_exl3
#define QWEN35_EXL3_PLUGIN_NAME "qwen35_exl3"
#define QWEN35_EXL3_ARCH_ID "qwen35moe"
#define QWEN35_EXL3_DESC "Qwen3.5 / 3.6 / 3.8 dense and routed MoE architecture plugin with EXL3-V3 block code"
#include "qwen35_exl3.cpp"

namespace qwen35_dispatch {

enum Variant : int {
    kDense = 0,
    kMoe   = 1,
};

static int g_variant[rad::arch::MAX_SLOTS] = {};

static int pick(const RadModelMeta* meta) {
    if (!meta) return -1;
    if (meta->arch_id && meta->arch_id[0]) {
        if (std::strcmp(meta->arch_id, "qwen35") == 0)    return kDense;
        if (std::strcmp(meta->arch_id, "qwen35moe") == 0) return kMoe;
        return -1;
    }
    return meta->n_expert > 0 ? kMoe : kDense;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    const int v = pick(meta);
    if (v == kDense) return qwen35_exl3::probe(meta, out);
    if (v == kMoe)   return qwen35moe_exl3::probe(meta, out);
    return RAD_E_UNSUPPORTED;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int v = pick(meta);
    if (v < 0) return RAD_E_UNSUPPORTED;
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= rad::arch::MAX_SLOTS))
        return RAD_E_INVAL;
    const int rc = (v == kMoe)
        ? qwen35moe_exl3::declare(b, meta, ctx)
        : qwen35_exl3::declare(b, meta, ctx);
    if (rc == RAD_OK && !ctx->shape_probe)
        g_variant[slot] = v;
    return rc;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) {
        rad_step_fail(c, "qwen35_exl3: invalid instance slot");
        return;
    }
    if (g_variant[slot] == kMoe) qwen35moe_exl3::step(c, batch);
    else                         qwen35_exl3::step(c, batch);
}

}  /* namespace qwen35_dispatch */

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    qwen35_dispatch,
    "qwen35_exl3",
    QWEN35_EXL3_VERSION,
    "Qwen3.5 / 3.6 / 3.8 dense and routed MoE (Ornith) architecture plugin with EXL3-V3 block code",
    {"qwen35",    "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen35moe", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(qwen35_dispatch)
RAD_ARCH_MULTI_INSTANCE()
