/* r4d_shapes.cpp -- operand shape and content descriptions for libr4d_qwen4moe.
 *
 * Pure host C++ (no r4d.h, no <hip/hip_runtime.h>), matching stock libr4d's attn_paged shapes.
 */

#include <cstdlib>
#include <cstring>
#include "r4d_plugin.h"

namespace {

RadOpdDesc opd(uint32_t dt, int64_t d0, int64_t d1 = 0, int64_t d2 = 0, int64_t d3 = 0) {
    RadOpdDesc d{};
    d.dtype     = dt;
    d.fill      = RAD_FILL_NORMAL;
    d.idx_const = -1;
    const int64_t e[4] = { d0, d1, d2, d3 };
    for (int i = 0; i < 4 && e[i] != 0; ++i) d.shape[d.rank++] = e[i];
    return d;
}

RadOpdDesc opd_idx(int64_t d0, int64_t d1, int64_t idx_max, int64_t konst = -1,
                   uint32_t flags = 0) {
    RadOpdDesc d = opd((uint32_t)RAD_I32, d0, d1);
    d.fill      = RAD_FILL_INDEX;
    d.idx_max   = idx_max;
    d.idx_const = konst;
    d.flags     = flags;
    return d;
}

RadOpdDesc opd_none() {
    RadOpdDesc d{};
    d.idx_const = -1;
    d.flags     = RAD_OPD_F_ABSENT;
    return d;
}

int pick(RadOpdDesc* out, int operand, const RadOpdDesc* list, int n) {
    if (!out || !list || n <= 0) return RAD_E_INVAL;
    for (int i = 0; i < n; ++i) {
        if (list[i].flags & RAD_OPD_F_ABSENT) continue;
        if (list[i].rank == 0 || list[i].rank > RAD_MAX_RANK) return RAD_E_UNSUPPORTED;
        for (uint32_t d = 0; d < list[i].rank; ++d)
            if (list[i].shape[d] <= 0) return RAD_E_UNSUPPORTED;
    }
    if (operand < 0 || operand >= n) return RAD_E_SHAPE;
    *out = list[operand];
    return RAD_OK;
}

#define R4D_PICK(list) return pick(out, operand, (list), (int)(sizeof(list) / sizeof((list)[0])))

int64_t pi(const RadParam* p, int n_p, const char* k, int64_t dflt = 0) {
    return (int64_t)rad_param_getdim(p, n_p, k, (long long)dflt);
}

uint32_t dt_act(const RadParam* p, int n_p, const char* key) {
    const uint32_t dt = rad_dtype_parse(r4d_pgets(p, n_p, key));
    return dt == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_BF16 : dt;
}

}  /* namespace */

/* attn_paged: [q_len, n_head, head_dim], KV cache [nblk, kvh, bs, kvrow],
 * block_table, seqused, absent descales/cu_seqlens, out. */
extern "C" int r4d_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t q_len = pi(p, n_p, "q_len");
    const int64_t hd    = pi(p, n_p, "head_dim");
    const int64_t gqa   = pi(p, n_p, "gqa");
    const int64_t bs    = pi(p, n_p, "block_size");
    const int64_t nh    = pi(p, n_p, "n_head");
    if (q_len <= 0 || hd <= 0 || gqa <= 0 || bs <= 0 || nh <= 0 || nh % gqa)
        return RAD_E_UNSUPPORTED;
    const int64_t kvh = nh / gqa;
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < q_len) ctx = q_len;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const uint32_t Q  = dt_act(p, n_p, "q_dtype");
    const uint32_t KV = dt_act(p, n_p, "kv_dtype");
    const char* kvs   = r4d_pgets(p, n_p, "kv_dtype");
    int64_t kvrow = 2 * hd;
    uint32_t kvdt = KV;
    if (kvs && !std::strcmp(kvs, "i8")) {
        kvrow = 2 * hd + 4;
        kvdt  = (uint32_t)RAD_I8;
    } else if (kvs && !std::strcmp(kvs, "i4r")) {
        kvrow = hd + 4;
        kvdt  = (uint32_t)RAD_U8;
    } else if (kvs && !std::strcmp(kvs, "i6r")) {
        kvrow = (hd * 3) / 2 + 4;
        kvdt  = (uint32_t)RAD_U8;
    }
    const RadOpdDesc l[] = {
        opd(Q, q_len, nh, hd),
        opd(kvdt, nblk, kvh, bs, kvrow),
        opd_idx(1, nblk, nblk),
        opd_idx(1, 0, 0, ctx),
        opd_none(),
        opd_none(),
        opd_none(),
        opd(Q, q_len, nh, hd),
    };
    R4D_PICK(l);
}

/* qsa_score: [M, heads*n], [blocks, n], [seqs, blocks], [seqs+1, 1], [seqs, 1], [M, blocks]. */
extern "C" int r4d_shape_qsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = pi(p, n_p, "M");
    const int64_t n  = pi(p, n_p, "n");
    const int64_t h  = pi(p, n_p, "heads");
    const int64_t nb = pi(p, n_p, "blocks");
    const int64_t s  = pi(p, n_p, "seqs", 1);
    if (n <= 0 || h <= 0 || nb <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = {
        opd(D, M, h * n),
        opd(D, nb, n),
        opd_idx(s, nb, 0),
        opd_idx(s + 1, 1, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd_idx(s, 1, nb + 1),
        opd((uint32_t)RAD_F32, M, nb),
    };
    R4D_PICK(l);
}
