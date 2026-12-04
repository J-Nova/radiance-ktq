/* r4d_attn_paged_h128_gqa8_bs16_win.hip -- RDNA4 sliding-window paged attention at
 * head_dim 128, gqa 8, block_size 16 (bf16 and int8 KV caches).
 *
 * Serves windowed head_dim 128 drafters with 8 query heads per KV head (for example
 * RadixArk/Qwen4-35B-A3B-Dflash2: 16Q / 2KV at TP1 and 8Q / 1KV at TP2, sliding_window 2048).
 * Decode verify width: 64 / 8 = 8 (supports DFlash2 block_size = 8, causal and non-causal).
 * Prefill block width: (24 * 16) / 8 = 48.
 */
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

using std::max;

#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

namespace {

constexpr int kWinPNWarps = 24;
constexpr int kWinPTile   = 48;
constexpr int kWinPBQ     = (kWinPNWarps * 16) / 8;  /* 48 query positions per workgroup */
constexpr int kWinPOpt128 = 3430923;                 /* without O_KWIDE, K prefetch 4 */
constexpr int kWinDTile   = 16;
constexpr int kWinDOpt    = 3429947;

template <int OPT, int KVP>
int h128_g8_win_prefill_launch(const R4DArgs* a, RadStream s) {
    if (a->head_dim != 128 || a->block_size != 16) return -1;
    if (a->q_heads / a->kv_heads != 8) return -2;
    const dim3 grid((a->q_len + kWinPBQ - 1) / kWinPBQ, a->kv_heads, a->num_seqs);
    const int rc = R4D_EMIT(s,
                            (r4d_attn_prefill_kernel<kWinPNWarps, kWinPTile, 128, 8, 16, KVP, OPT, 1>),
                            grid, dim3(kWinPNWarps * 32), 0, *a);
    if (rc != RAD_OK) return rc;
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : -100 - (int)e;
}

int64_t h128_g8_win_decode_scratch(const RadArgs* a, long long row) {
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);

    R4DArgs r;
    const long long n_head   = r4d_geti_or(a, "n_head", 0);
    const long long max_seqs = r4d_geti_or(a, "max_seqs", 0);
    if (n_head > 0 && max_seqs > 0) {
        std::memset(&r, 0, sizeof(r));
        r.head_dim   = 128;
        r.q_heads    = (int)n_head;
        const long long gqa = r4d_geti_or(a, "gqa", 8);
        r.kv_heads   = (int)(gqa > 0 ? n_head / gqa : n_head);
        r.max_ctx    = (int)r4d_geti_or(a, "max_ctx", 0);
        r.block_size = (int)r4d_geti_or(a, "block_size", 16);
        r.window     = (int)r4d_geti_or(a, "window", 0);
        r.splits     = sp;
        if (r.max_ctx <= 0) return R4D_NO(RAD_E_INVAL);
        const long long q_hi = std::max(1LL, r4d_geti_or(a, "q_len", 1));
        int64_t worst = 0;
        for (long long q = 1; q <= q_hi; ++q) {
            for (long long n = 1; n <= max_seqs; ++n) {
                r.q_len    = (int)q;
                r.num_seqs = (int)n;
                const int64_t need = r4d_decode_scratch(
                    &r, r4d_decode_splits_win(&r, kWinDTile), kWinDOpt);
                if (need > worst) worst = need;
            }
        }
        return worst;
    }
    const int rc = fill_paged_row(a, &r, 128, row);
    if (rc != RAD_OK) return rc;
    r.splits = sp;
    return r4d_decode_scratch(&r, r4d_decode_splits_win(&r, kWinDTile), kWinDOpt);
}

int h128_g8_win_decode_common(const RadArgs* a, R4DArgs* r, long long row) {
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);
    const int rc = fill_paged_row(a, r, 128, row);
    if (rc != RAD_OK) return rc;
    r->splits = sp;
    const int64_t need = r4d_decode_scratch(r, r4d_decode_splits_win(r, kWinDTile), kWinDOpt);
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_attn_prefill_h128_gqa8_bs16_win_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = fill_paged(a, &r, 128);
    if (rc != RAD_OK) return rc;
    return h128_g8_win_prefill_launch<kWinPOpt128, 1>(&r, s);
}

extern "C" int r4d_rad_attn_prefill_h128_gqa8_bs16_win_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = fill_paged_row(a, &r, 128, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return h128_g8_win_prefill_launch<kWinPOpt128 | O_KVI8, 0>(&r, s);
}

extern "C" int64_t r4d_rad_attn_decode_h128_gqa8_bs16_win_scratch(const RadArgs* a) {
    return h128_g8_win_decode_scratch(a, 2 * 128);
}

extern "C" int r4d_rad_attn_decode_h128_gqa8_bs16_win_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = h128_g8_win_decode_common(a, &r, 2 * 128);
    if (rc != RAD_OK) return rc;
    return r4d_decode_launch_win<128, 8, kWinDOpt, 1>(&r, (hipStream_t)s);
}

extern "C" int64_t r4d_rad_attn_decode_h128_gqa8_bs16_win_i8_scratch(const RadArgs* a) {
    return h128_g8_win_decode_scratch(a, 2 * 128 + 4);
}

extern "C" int r4d_rad_attn_decode_h128_gqa8_bs16_win_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = h128_g8_win_decode_common(a, &r, 2 * 128 + 4);
    if (rc != RAD_OK) return rc;
    return r4d_decode_launch_win<128, 8, kWinDOpt | O_KVI8, 0>(&r, (hipStream_t)s);
}
