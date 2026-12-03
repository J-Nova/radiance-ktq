/* rad_block_mlp_hc_exl3.h -- dense SwiGLU feed-forward block under HyperConn (GatedResidual)
 * for Qwen4 dense (`model_type: qwen4`).
 *
 * Reads pre-normed BF16 block input from HyperConn (`w.h`), runs stacked EXL3-V3 or BF16
 * `gate_proj | up_proj`, `silu_mul` (with optional fused EXL3 activation quantization), and
 * `down_proj` back into `w.h`. Skips the standalone `all_reduce` on steps where
 * `HyperConn::write` fuses the TP reduction (`do_ar == false`).
 */
#ifndef RAD_BLOCK_MLP_HC_EXL3_H
#define RAD_BLOCK_MLP_HC_EXL3_H

#include <arch/rad_arch.h>
#include "exl3_dense_op.h"

namespace qwen4exp_exl3 {

using namespace rad::arch;
using namespace rad::exl3;

struct MlpHcEXL3 {
    struct Wire {
        rad_buf    h       = 0;   /* [max_tok, n_embd]  HyperConn normed in, down_proj out */
        rad_buf    gate_up = 0;   /* [max_tok, 2*n_ff]  stacked gate | up */
        rad_buf    ffn     = 0;   /* [max_tok, n_ff]    silu_mul output */
        Exl3AqBuf* aq      = nullptr;
    };

    struct Src {
        const char* gate = nullptr;   /* mlp.gate_proj.weight */
        const char* up   = nullptr;   /* mlp.up_proj.weight */
        const char* down = nullptr;   /* mlp.down_proj.weight */
    };

    Geom g{};
    Wire w{};
    int  layer = 0;

    Exl3DenseWeight wt_gate_up{}, wt_down{};
    Exl3Aq          aq_down{};

    rad_op op_gate_up = 0, op_act = 0, op_down = 0, op_ar = 0;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                 const Src& src);
    void step(RadCtx* c, const RadBatch* batch, bool do_ar = true) const;
    void step_rows(RadCtx* c, int64_t rows, bool do_ar = true) const;
};

inline int MlpHcEXL3::declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                              const Src& src) {
    g = geom;
    w = wire;
    layer = l;

    if (!w.h || !w.gate_up || !w.ffn || !src.gate || !src.up || !src.down) return RAD_E_INVAL;

    RAD_ARCH_TRY(map_concat(b, nm.f("blk.%d.ffn_gate_up.weight", l), { src.gate, src.up }, 0));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_down.weight", l), src.down));

    const int64_t gu_parts[2] = { g.n_ff, g.n_ff };
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_gate_up.weight", l), 2 * g.n_ff, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), 2, gu_parts, &wt_gate_up, g.world));
    RAD_ARCH_TRY(decl_exl3_weight(b, nm.f("blk.%d.ffn_down.weight", l), g.n_embd, g.n_ff,
                                  RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_down, g.world));

    op_gate_up = decl_exl3_proj(b, g.max_tok, 2 * g.n_ff, g.n_embd, g.dtype, wt_gate_up,
                                w.h, w.gate_up);
    op_act = rw(b, RAD_OP(b, "silu_mul",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                               RAD_STR("dtype", g.dtype)),
                    RAD_NOWEIGHTS),
                {w.gate_up}, {w.ffn});

    if (w.aq) {
        RAD_ARCH_TRY(aq_down.declare(b, g.max_tok, g.n_ff, "silu_mul", 0.0, 0.0, g.act_dtype,
                                     {&wt_down}, w.aq, w.gate_up, 0, 0, 0));
    }
    op_down = decl_exl3_proj(b, g.max_tok, g.n_embd, g.n_ff, g.dtype, wt_down,
                             w.ffn, w.h, w.aq ? &aq_down : nullptr, 0);

    if (g.world > 1) {
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});
    }

    return (op_gate_up && op_act && op_down) ? RAD_OK : RAD_E_INVAL;
}

inline void MlpHcEXL3::step(RadCtx* c, const RadBatch* batch, bool do_ar) const {
    step_rows(c, batch->n_tok, do_ar);
}

inline void MlpHcEXL3::step_rows(RadCtx* c, int64_t T, bool do_ar) const {
    issue_exl3_proj(c, op_gate_up, T, wt_gate_up, w.h, w.gate_up);
    const Exl3Aq* aqd = aq_down.issue(c, T);
    if (!aqd) RAD_ISSUE(c, op_act, brows(w.gate_up, T), brows(w.ffn, T));
    issue_exl3_proj(c, op_down, T, wt_down, w.ffn, w.h, aqd);
    if (do_ar && op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
}

}  /* namespace qwen4exp_exl3 */

#endif /* RAD_BLOCK_MLP_HC_EXL3_H */
