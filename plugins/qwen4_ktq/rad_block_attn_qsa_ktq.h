/* rad_block_attn_qsa_ktq.h -- gated GQA with KTQ dense projections, HyperConn external
 * input, and optional QSA sparse block selection for Qwen4-Exp / Qwen4-MoE.
 *
 * Derived from Radiance's arch/common/rad_block_attn_gated_q.h and plugins/qwen35_ktq's
 * rad_block_attn_gated_ktq.h:
 * - Reads pre-normed BF16 block input from HyperConn (`w.h`), writes block output to `w.h`,
 *   and skips the standalone all_reduce on steps where `HyperConn::write` fuses it.
 * - Uses `KtqDenseWeight` (`ktqi_dense` or BF16 fallback) for q_proj (q|gate), k_proj, v_proj,
 *   and o_proj, with KV head span replication when `world > n_head_kv_all`.
 * - Supports QSA sparse selection (`qsa_sel`, `qsa_sequ`, `kv_block = 4`) above `qsa_exact_to`
 *   and bit-identical dense attention at or below `qsa_exact_to`.
 */
#ifndef RAD_BLOCK_ATTN_QSA_KTQ_H
#define RAD_BLOCK_ATTN_QSA_KTQ_H

#include <arch/rad_arch.h>
#include "ktq_dense_op.h"
#include "ktq_fuse.h"

#include <cstring>

namespace qwen4exp_ktq {

using namespace rad::arch;
using namespace rad::ktq;

struct AttnQsaKTQ {
    struct Wire {
        rad_buf h       = 0;   /* [max_tok, n_embd]              HyperConn normed in, o_proj out */
        rad_buf qg      = 0;   /* [max_tok, n_head, 2*head_dim]  query and gate, interleaved */
        rad_buf k       = 0;   /* [max_tok, kv_dim] */
        rad_buf v       = 0;   /* [max_tok, kv_dim] */
        rad_buf q       = 0;   /* [max_tok, q_dim]               normed, rotated */
        rad_buf gate    = 0;   /* [max_tok, q_dim]               sigmoid gate fallback buffer */
        rad_buf attn    = 0;   /* [max_tok, q_dim]               attention output, gated in place */
        rad_buf cos_sin = 0;   /* [qk_rows, rot] f32             optional precomputed rotary table */
    };

    struct Src {
        const char* qg     = nullptr;   /* self_attn.q_proj.weight -- query AND gate */
        const char* k      = nullptr;
        const char* v      = nullptr;
        const char* q_norm = nullptr;
        const char* k_norm = nullptr;
        const char* o      = nullptr;
    };

    Geom        g{};
    Wire        w{};
    int         layer    = 0;
    rad_kvgroup kv       = 0;
    int64_t     n_rot    = 0;
    int64_t     kv_block = RAD_KV_BLOCK;   /* 4 for QSA, 16 for dense */
    const char* mode     = "mrope";

    /* Optional QSA selection operands (zero when QSA is disabled). */
    rad_buf qsa_sel        = 0;   /* [max_tok, qsa_topk + 1] i32 */
    rad_buf qsa_nsel       = 0;   /* [max_tok] i32 */
    rad_buf qsa_sequ       = 0;   /* [max_tok] i32 */
    int64_t qsa_topk       = 0;
    int64_t qsa_exact_to   = 0;   /* budget + ratio - 1; 0 means always sparse */
    bool    qsa_table_rows = false;
    bool    qsa_exact_host = false;

    static constexpr int64_t kQsaRows = 256;
    int64_t qsa_rows() const { return g.max_seqs > kQsaRows ? g.max_seqs : kQsaRows; }

    rad_weight      w_q_norm = 0, w_k_norm = 0;
    KtqDenseWeight wt_qg{}, wt_k{}, wt_v{}, wt_o{};

    rad_op  op_qg = 0, op_kp = 0, op_vp = 0;
    rad_op  op_q_norm = 0, op_k_norm = 0, op_rope_q = 0, op_rope_k = 0;
    rad_op  op_attn = 0, op_kv_store = 0;
    rad_op  op_qk_kv = 0;
    int64_t qk_rows  = 0;
    rad_op  op_sigmoid = 0, op_gate = 0, op_gate_act = 0;
    rad_op  op_o = 0, op_ar = 0;
    rad_op  op_pf_o = 0, op_pf_o_v = 0;
    int64_t pf_o_v_rows = 0;
    int64_t kv_first_rows = 0;

    int64_t qsa_reach(const RadBatch* batch) const {
        return (int64_t)batch->max_ctx_len + batch->max_q_len;
    }

    bool qsa_within(const RadBatch* batch, const RadKVGroupBatch* kvb) const {
        if (qsa_exact_to <= 0) return false;
        int64_t reach = qsa_reach(batch);
        if (qsa_exact_host && kvb && batch->kv && batch->kv_used_max_h) {
            const int64_t tight = batch->kv_used_max_h[kvb - batch->kv];
            if (tight > 0 && tight < reach) reach = tight;
        }
        return reach <= qsa_exact_to;
    }

    int qsa_use(const RadBatch* batch) const {
        if (!qsa_sel || !qsa_sequ || qsa_eager()) return kQsaSelect;
        const RadKVGroupBatch* kvb = kv_batch(batch, kv);
        if (!kvb || kvb->stream || !kvb->block_table || !kvb->seqused) return kQsaSelect;
        if (!qsa_within(batch, kvb)) return kQsaSelect;
        if (batch->n_tok == batch->n_seq)
            return (qsa_table_rows && batch->max_q_len == 1) ? kQsaUnread : kQsaOnce;
        return qsa_reach(batch) <= qsa_exact_to ? kQsaUnread : kQsaOnce;
    }

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 int64_t rotary_dim, const Wire& wire, const Src& src);
    void store_kv(RadCtx* c, const RadBatch* batch) const;
    void step(RadCtx* c, const RadBatch* batch, bool own_ar = true,
              const SideOps* side = nullptr) const;
};

inline int AttnQsaKTQ::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                rad_kvgroup group, int64_t rotary_dim, const Wire& wire,
                                const Src& src) {
    g = geom;
    w = wire;
    layer = l;
    kv = group;
    n_rot = rotary_dim;

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();
    const int64_t qg_dim = 2 * q_dim;

    if (!w.h || !w.qg || !w.k || !w.v || !w.q || !w.attn) return RAD_E_INVAL;
    if (n_rot <= 0 || n_rot > g.head_dim || (n_rot & 1)) {
        std::fprintf(stderr, "radiance: rotary_dim %lld is not an even width inside head_dim %lld\n",
                     (long long)n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_qg.weight", l),     src.qg));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k.weight", l),      src.k));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_v.weight", l),      src.v));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_output.weight", l), src.o));

    const bool kv_spanned = g.world > g.n_head_kv_all;
    const int64_t kv_lo   = kv_spanned ? g.kv_off : 0;
    const int64_t kv_hi   = kv_spanned ? g.kv_off + kv_dim : 0;
    const int64_t kv_tot  = kv_spanned ? g.n_head_kv_all * g.head_dim : 0;

    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_qg.weight", l), qg_dim, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_qg, g.world));
    RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_k.weight", l), kv_dim, g.n_embd,
                                       RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_k, g.world,
                                       kv_lo, kv_hi, kv_tot));
    RAD_ARCH_TRY(decl_ktq_weight_span(b, nm.f("blk.%d.attn_v.weight", l), kv_dim, g.n_embd,
                                       RAD_SHARD_ROW, grp_layer(l), 0, nullptr, &wt_v, g.world,
                                       kv_lo, kv_hi, kv_tot));
    RAD_ARCH_TRY(ktq_act_same("attn qg / k / v", l, {&wt_qg, &wt_k, &wt_v}));

    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

    RAD_ARCH_TRY(decl_ktq_weight(b, nm.f("blk.%d.attn_output.weight", l), g.n_embd, q_dim,
                                  RAD_SHARD_COL, grp_layer(l), 0, nullptr, &wt_o, g.world));

    /* HyperConn produces BF16 directly in w.h: skip KtqAq so decode uses direct nt_pass DOT. */
    op_qg = decl_ktq_proj(b, g.max_tok, qg_dim, g.n_embd, g.dtype, wt_qg, w.h, w.qg);
    op_kp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_k,  w.h, w.k);
    op_vp = decl_ktq_proj(b, g.max_tok, kv_dim, g.n_embd, g.dtype, wt_v,  w.h, w.v);

    op_q_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_q_norm)),
                   {w.qg}, {w.q});
    op_k_norm = rw(b, RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                  RAD_INT("n", g.head_dim),
                                  RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w_k_norm)),
                   {w.k}, {w.k});

    op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, n_rot, mode),
                   {w.q}, {w.q});
    op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, mode),
                   {w.k}, {w.k});

    const int64_t attn_seqs = qsa_sel ? qsa_rows() : g.max_seqs;
    op_attn = RAD_OP(b, "attn_paged",
                     RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                                RAD_INT("block_size", kv_block), RAD_INT("max_seqs", attn_seqs),
                                RAD_INT("max_ctx", g.max_ctx),
                                RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                     RAD_NOWEIGHTS);
    if (qsa_sel && qsa_sequ)
        op_attn = rw(b, op_attn, {w.q, qsa_sel, qsa_sequ}, {w.attn});
    else
        op_attn = rw(b, op_attn, {w.q}, {w.attn});

    const int64_t bound_bs = rad_kv_block_size(b, kv);
    const int64_t store_bs = bound_bs > 0 ? bound_bs : kv_block;
    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", store_bs),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    const bool rope_neox = !std::strcmp(mode, "neox") || !std::strcmp(mode, "mrope") || g.rope_mc;
    if (w.cos_sin && rope_neox && ktq_fuse_on(KTQ_FUSE_QK) &&
        rad_op_declared(b, "qk_norm_rope_gate_kv_store")) {
        const int64_t rows = ktq_qk_rows(g);
        const rad_op o = RAD_OP(b, "qk_norm_rope_gate_kv_store",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head", g.n_head),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_INT("rot", n_rot), RAD_STR("q_dtype", g.dtype),
                                           RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                           RAD_INT("cs_f32", 1), RAD_INT("block_size", store_bs),
                                           RAD_STR("kv_dtype", g.kv_dtype)),
                                RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (o && rad_op_resolved(b, o)) {
            op_qk_kv = rw(b, o, {w.qg, w.k, w.cos_sin, w.v}, {w.q, w.k});
            qk_rows = rows;
        }
    }

    op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                   RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.qg}, {w.gate});
    op_gate = rw(b, RAD_OP(b, "mul",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                 {w.attn, w.gate}, {w.attn});
    if (ktq_fuse_on(KTQ_FUSE_GATE) && rad_op_declared(b, "act_mul")) {
        const rad_op o = RAD_OP(b, "act_mul",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim),
                                           RAD_STR("act", "sigmoid"), RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS);
        if (o && rad_op_resolved(b, o)) op_gate_act = rw(b, o, {w.qg, w.attn}, {w.attn});
    }

    op_o = decl_ktq_proj(b, g.max_tok, g.n_embd, q_dim, g.dtype, wt_o, w.attn, w.h);

    if (g.world > 1)
        op_ar = rw(b, RAD_OP(b, "all_reduce",
                       RAD_PARAMS(RAD_INT("world_size", g.world),
                                  RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                  RAD_STR("dtype", g.dtype), RAD_INT("exact", g.wire_exact),
                                  RAD_INT("min_bytes", g.wire_min_bytes)),
                       RAD_NOWEIGHTS),
                   {w.h}, {w.h});

    return (op_qg && op_kp && op_vp && op_q_norm && op_k_norm && op_rope_q && op_rope_k &&
            op_attn && op_kv_store && op_sigmoid && op_gate && op_o)
               ? RAD_OK
               : RAD_E_INVAL;
}

inline void AttnQsaKTQ::store_kv(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int64_t  T    = batch->n_tok;

    issue_ktq_proj(c, op_kp, T, wt_k, w.h, w.k);
    issue_ktq_proj(c, op_vp, T, wt_v, w.h, w.v);
    RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
    RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
    RAD_ISSUE(c, op_kv_store,
              brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
}

inline void AttnQsaKTQ::step(RadCtx* c, const RadBatch* batch, bool own_ar,
                              const SideOps* side) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t  pitch = kvb ? kvb->block_table_pitch : 0;
    const int64_t  T     = batch->n_tok;

    if (T <= kv_first_rows && batch->phase == RAD_PHASE_DECODE) {
        issue_ktq_proj(c, op_kp, T, wt_k,  w.h, w.k);
        issue_ktq_proj(c, op_vp, T, wt_v,  w.h, w.v);
        issue_ktq_proj(c, op_qg, T, wt_qg, w.h, w.qg);
    } else {
        issue_ktq_proj(c, op_qg, T, wt_qg, w.h, w.qg);
        issue_ktq_proj(c, op_kp, T, wt_k,  w.h, w.k);
        issue_ktq_proj(c, op_vp, T, wt_v,  w.h, w.v);
    }
    prefetch_beside(c, op_pf_o_v && T >= pf_o_v_rows ? op_pf_o_v : op_pf_o,
                    wt_o.pf_weight(), T);

    if (op_qk_kv && T <= qk_rows && !rope_mixed(batch)) {
        RAD_ISSUE_N(c, op_qk_kv, T,
                    brows(w.qg, T), brows(w.k, T), RAD_B(w.cos_sin), rope_pos1(batch, T),
                    RAD_W(w_q_norm), RAD_W(w_k_norm),
                    brows(w.q, T), brows(w.k, T), RAD_NONE,
                    brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head,
                    bcol(w.qg, 0, g.head_dim, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv,
                    brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
        RAD_ISSUE(c, op_kv_store,
                  brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T), kv_cache(kv, layer));
    }
    if (side) side->at(0);

    const int64_t reach  = qsa_reach(batch);
    const bool    sparse = qsa_sel && qsa_sequ &&
                           (T == batch->n_seq || qsa_exact_to <= 0 || reach > qsa_exact_to);
    const bool    by_table = sparse && T == batch->n_seq && qsa_use(batch) == kQsaUnread;

    if (sparse) {
        const int64_t chunk = qsa_rows();
        const int64_t qw    = g.q_dim();
        for (int64_t off = 0; off < T; off += chunk) {
            const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
            const RadOperand sel = by_table
                ? praw2(table + off * pitch, RAD_I32, rows, pitch)
                : brow_slice(qsa_sel, off, rows, qsa_topk + 1);
            const RadOperand sequ = by_table
                ? praw(used + off, RAD_I32, rows)
                : brow_slice(qsa_sequ, off, rows, 1);
            RAD_ISSUE_N(c, op_attn, 1,
                        brow_slice(w.q, off, rows, qw), kv_cache(kv, layer),
                        sel, sequ, RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(w.attn, off, rows, qw));
        }
    } else {
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        const int32_t qp = batch->max_q_len_prefill > 0
                               ? batch->max_q_len_prefill : batch->max_q_len;
        if (batch->phase == RAD_PHASE_MIXED && D > 0 && D < batch->n_seq &&
            batch->max_q_len_decode > 0 && qp > batch->max_q_len_decode) {
            const int64_t P = batch->n_seq - D;
            RAD_ISSUE_N(c, op_attn, batch->max_q_len_decode,
                        brows(w.q, DT), kv_cache(kv, layer),
                        praw2(table, RAD_I32, D, pitch), praw(used, RAD_I32, D),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens, RAD_I32, D + 1),
                        brows(w.attn, DT));
            RAD_ISSUE_N(c, op_attn, g.max_tok,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table ? table + D * pitch : nullptr, RAD_I32, P, pitch),
                        praw(used ? used + D : nullptr, RAD_I32, P),
                        RAD_NONE, RAD_NONE, praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                        brows(w.attn, T));
        } else {
            RAD_ISSUE_N(c, op_attn, batch->max_q_len,
                        brows(w.q, T), kv_cache(kv, layer),
                        praw2(table, RAD_I32, batch->n_seq, pitch),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(w.attn, T));
        }
    }

    if (side) side->at(1);
    if (op_gate_act) {
        RAD_ISSUE_N(c, op_gate_act, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.attn, T), brows(w.attn, T));
    } else {
        RAD_ISSUE_N(c, op_sigmoid, T * g.n_head,
                    bcol(w.qg, g.head_dim, g.head_dim, T), brows(w.gate, T));
        RAD_ISSUE(c, op_gate, brows(w.attn, T), brows(w.gate, T), brows(w.attn, T));
    }
    if (side) side->at(2);

    issue_ktq_proj(c, op_o, T, wt_o, w.attn, w.h);
    if (own_ar && op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h, T), RAD_NONE);
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_ATTN_QSA_KTQ_H */
