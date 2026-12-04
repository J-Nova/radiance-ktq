/* qwen4_exl3_plugin.cpp -- multi-claim ABI 47 architecture plugin for Qwen4-Exp (`qwen4exp`),
 * Qwen4-MoE (`qwen4moe`), and Qwen4 dense (`qwen4`) EXL3-V3 containers.
 *
 * One .so exports all three `(arch_id, "exl3")` claims via RAD_ARCH_PLUGIN_CLAIMS_NAMED with
 * RAD_ARCH_CLAIM_NO_IMPORTS and dispatches per instance slot to the matching variant compiled
 * from qwen4exp_exl3.cpp.
 */
#define RAD_ARCH_NO_EXPORTS 1
#include "qwen4exp_exl3.cpp"

#undef QWEN4_EXL3_NS
#undef QWEN4_EXL3_PLUGIN_NAME
#undef QWEN4_EXL3_ARCH_ID
#undef QWEN4_EXL3_META_PREFIX
#undef QWEN4_EXL3_DESC
#define QWEN4_EXL3_NS qwen4moe_exl3
#define QWEN4_EXL3_PLUGIN_NAME "qwen4_exl3"
#define QWEN4_EXL3_ARCH_ID "qwen4moe"
#define QWEN4_EXL3_META_PREFIX "qwen4moe"
#define QWEN4_EXL3_DESC "Qwen4-MoE (qwen4moe) EXL3-V3 architecture variant"
#include "qwen4exp_exl3.cpp"

#undef QWEN4_EXL3_DENSE
#undef QWEN4_EXL3_NS
#undef QWEN4_EXL3_PLUGIN_NAME
#undef QWEN4_EXL3_ARCH_ID
#undef QWEN4_EXL3_META_PREFIX
#undef QWEN4_EXL3_DESC
#define QWEN4_EXL3_DENSE 1
#define QWEN4_EXL3_NS qwen4_exl3
#define QWEN4_EXL3_PLUGIN_NAME "qwen4_exl3"
#define QWEN4_EXL3_ARCH_ID "qwen4"
#define QWEN4_EXL3_META_PREFIX "qwen4"
#define QWEN4_EXL3_DESC "Qwen4 dense (qwen4) EXL3-V3 architecture variant"
#include "qwen4exp_exl3.cpp"

namespace qwen4_dispatch {

enum Variant : int {
    kExp   = 0,
    kMoe   = 1,
    kDense = 2,
};

static int g_variant[rad::arch::MAX_SLOTS] = {};

static int pick(const RadModelMeta* meta) {
    if (!meta || !meta->arch_id || !meta->arch_id[0]) return -1;
    if (std::strcmp(meta->arch_id, "qwen4exp") == 0) return kExp;
    if (std::strcmp(meta->arch_id, "qwen4moe") == 0) return kMoe;
    if (std::strcmp(meta->arch_id, "qwen4") == 0)    return kDense;
    return -1;
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    switch (pick(meta)) {
        case kExp:   return qwen4exp_exl3::probe(meta, out);
        case kMoe:   return qwen4moe_exl3::probe(meta, out);
        case kDense: return qwen4_exl3::probe(meta, out);
        default:     return RAD_E_UNSUPPORTED;
    }
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int v = pick(meta);
    if (v < 0) return RAD_E_UNSUPPORTED;
    const int slot = rad_build_slot(ctx);
    if (!ctx->shape_probe && (slot < 0 || slot >= rad::arch::MAX_SLOTS))
        return RAD_E_INVAL;
    int rc = RAD_E_UNSUPPORTED;
    switch (v) {
        case kExp:   rc = qwen4exp_exl3::declare(b, meta, ctx); break;
        case kMoe:   rc = qwen4moe_exl3::declare(b, meta, ctx); break;
        case kDense: rc = qwen4_exl3::declare(b, meta, ctx);    break;
    }
    if (rc == RAD_OK && !ctx->shape_probe)
        g_variant[slot] = v;
    return rc;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) {
        rad_step_fail(c, "qwen4_exl3: invalid instance slot");
        return;
    }
    switch (g_variant[slot]) {
        case kExp:   qwen4exp_exl3::step(c, batch); break;
        case kMoe:   qwen4moe_exl3::step(c, batch); break;
        case kDense: qwen4_exl3::step(c, batch);    break;
    }
}

static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t* used_max_h) {
    if (!c || !batch) return 0;
    const int slot = rad_slot(c);
    if (slot < 0 || slot >= rad::arch::MAX_SLOTS) return 0;
    switch (g_variant[slot]) {
        case kExp:   return qwen4exp_exl3::pass_key(c, batch, used_max_h);
        case kMoe:   return qwen4moe_exl3::pass_key(c, batch, used_max_h);
        case kDense: return qwen4_exl3::pass_key(c, batch, used_max_h);
        default:     return 0;
    }
}

}  /* namespace qwen4_dispatch */

RAD_ARCH_PLUGIN_CLAIMS_NAMED(
    qwen4_dispatch,
    "qwen4_exl3",
    "0.2.0",
    "Qwen4 (qwen4exp, qwen4moe, qwen4) EXL3-V3 architecture plugin: hybrid Gated DeltaNet / QSA, HyperConn, PLE, and EXL3-V3 MoE/MLP",
    {"qwen4exp", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4moe", "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0},
    {"qwen4",    "exl3", RAD_ARCH_CLAIM_NO_IMPORTS, 0})
RAD_ARCH_PROBE(qwen4_dispatch)
RAD_ARCH_MULTI_INSTANCE()

extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return qwen4_dispatch::pass_key(c, batch, used_max_h);
}
