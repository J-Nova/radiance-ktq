/* libr4d_hy4flash_gpu_test.hip -- RDNA 4 device tests for libr4d_hy4flash.so.
 *
 * Usage: libr4d_hy4flash_gpu_test /path/to/libr4d_hy4flash.so
 *
 * Covers Hy4-flash unique device kernels, chained (chain=1) vs unchained (chain=0)
 * bit-exact parity, edge heights M = 1..128, and launch-shim refusals:
 *   1. engram_ids_i32 / engram_ids_multi_i32 (1D + strided 2D sidx_pitch, ahead_ids,
 *      advance=0/1, num_accepted, i32 & i64 outputs, state update).
 *   2. moe_gather_inv_i8g (decode 16-slot & prefill wide paths, bf16 & f32 weights,
 *      group=128 & 256, form=2 vs form=3 parity, CPU FWHT+i8g reference).
 *   3. mla_row_norm_rope_store_bf16 (bf16 + i8 KV, gptj + imrope_gptj, f32 + bf16 gain)
 *      feeding mla_attn_paged_sink_bf16 & mla_attn_sel_sink_bf16 (bf16 + i8/wht128 KV,
 *      sliding window + full, non-zero sinks, stable=0/1).
 *   4. qsa_work_pool_tail_bf16 (narrow GPW=1 & wide GPW=4, gptj + imrope_gptj, f32/bf16 gain,
 *      strided 2D sidx, ring tail read + write, page/bpos/nc/cache reference).
 *   5. ihc_pre_bf16, ihc_post_bf16, rmsnorm_ihc_junction_bf16, engram_gate_bf16,
 *      and engram_gate_ihc_attn_bf16 (mask=0/1, f32 & bf16 weights, with/without post,
 *      rotated i8g codes xq/xs, fused vs unfused & CPU reference).
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

#include "r4d_row_i8_geom.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <tuple>
#include <vector>

#define HIPCHECK(x) do { \
    hipError_t e_ = (x); \
    if (e_ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

uint64_t g_rng = 0xD1B54A32D192ED03ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

float rndf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rnd() & 0xffffu) / 65535.0f);
}

float bf2f(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

void host_fwht_128(float* v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

int64_t floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

int host_imrope_comp(int pair_idx, int sh, int sw) {
    if (pair_idx % 3 == 1 && pair_idx < 3 * sh) return 1;
    if (pair_idx % 3 == 2 && pair_idx < 3 * sw) return 2;
    return 0;
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        if (n) HIPCHECK(hipMemset(ptr, 0, n * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int i = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) {
        t.stride[k] = acc;
        acc *= t.shape[k];
    }
    return t;
}

RadTensor mk_t_pitch2(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t s0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = s0;
    t.stride[1] = 1;
    return t;
}

struct Hy4Kernels {
    void* handle = nullptr;
    const RadKernelInfo* engram_ids = nullptr;
    const RadKernelInfo* engram_ids_multi = nullptr;
    const RadKernelInfo* engram_norm = nullptr;
    const RadKernelInfo* engram_gate = nullptr;
    const RadKernelInfo* engram_gate_ihc_attn = nullptr;
    const RadKernelInfo* ihc_pre = nullptr;
    const RadKernelInfo* ihc_post = nullptr;
    const RadKernelInfo* rmsnorm_ihc_junction = nullptr;
    const RadKernelInfo* moe_gather_inv_i8g = nullptr;
    const RadKernelInfo* mla_row_norm_rope_store = nullptr;
    const RadKernelInfo* mla_attn_paged_sink = nullptr;
    const RadKernelInfo* mla_attn_sel_sink = nullptr;
    const RadKernelInfo* qsa_work_pool_tail = nullptr;
    const RadKernelInfo* dsa_query_i8 = nullptr;
};

Hy4Kernels load_plugin(const char* path) {
    Hy4Kernels k{};
    k.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!k.handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        std::exit(2);
    }
    auto kc = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_kernel_count"));
    auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(k.handle, "rad_kernel_at"));
    auto ch = reinterpret_cast<int (*)(int)>(dlsym(k.handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(k.handle, "rad_plugin_open"));
    auto freed_fn = reinterpret_cast<void (*)(const void*, int64_t)>(dlsym(k.handle, "rad_plugin_freed"));
    check(kc && ka && ch && open_fn && freed_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");
    if (freed_fn) {
        freed_fn(nullptr, 0);
        freed_fn(nullptr, 1024);
        freed_fn(reinterpret_cast<const void*>(0x1000), 0);
        freed_fn(reinterpret_cast<const void*>(0x1000), -64);
        freed_fn(reinterpret_cast<const void*>(0x1000), 64);
    }

    auto check_bind = [&](const RadKernelInfo* row, int idx, const char* name,
                          const RadKernelInfo*& dst) {
        if (std::strcmp(row->name, name) == 0) {
            dst = row;
            check(ch(idx) == 2, "rad_kernel_chain == 2 for Hy4 kernel");
        }
    };

    const char* const ar_chained_names[] = {
        "ar_rmsnorm_ihc_junction",
        "ar_rmsnorm_ihc_junction_4rank",
        "ar_rmsnorm_ihc_junction_4rank_lane",
        "ar_rmsnorm_ihc_junction_host",
        "ar_rmsnorm_ihc_junction_4rank_host",
        "ar_rmsnorm_ihc_junction_4rank_lane_host",
    };
    int ar_chained_found = 0;

    const int n = kc ? kc() : 0;
    int shadow_dsa_query = 0;
    int shadow_dsa_pool = 0;
    int shadow_dsa_score32 = 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* row = ka(i);
        if (!row || !row->name) continue;
        if (row->op && std::strcmp(row->op, "dsa_query") == 0) ++shadow_dsa_query;
        if (row->op && std::strcmp(row->op, "dsa_pool") == 0) ++shadow_dsa_pool;
        if (std::strcmp(row->name, "dsa_score_fp8") == 0) ++shadow_dsa_score32;
        if (std::strcmp(row->name, "dsa_query_i8") == 0) k.dsa_query_i8 = row;
        check_bind(row, i, "engram_ids_i32", k.engram_ids);
        check_bind(row, i, "engram_ids_multi_i32", k.engram_ids_multi);
        check_bind(row, i, "engram_norm_bf16", k.engram_norm);
        check_bind(row, i, "engram_gate_bf16", k.engram_gate);
        check_bind(row, i, "engram_gate_ihc_attn_bf16", k.engram_gate_ihc_attn);
        check_bind(row, i, "ihc_pre_bf16", k.ihc_pre);
        check_bind(row, i, "ihc_post_bf16", k.ihc_post);
        check_bind(row, i, "rmsnorm_ihc_junction_bf16", k.rmsnorm_ihc_junction);
        check_bind(row, i, "moe_gather_inv_i8g", k.moe_gather_inv_i8g);
        check_bind(row, i, "mla_row_norm_rope_store_bf16", k.mla_row_norm_rope_store);
        check_bind(row, i, "mla_attn_paged_sink_bf16", k.mla_attn_paged_sink);
        check_bind(row, i, "mla_attn_sel_sink_bf16", k.mla_attn_sel_sink);
        check_bind(row, i, "qsa_work_pool_tail_bf16", k.qsa_work_pool_tail);
        for (const char* ar_name : ar_chained_names) {
            if (std::strcmp(row->name, ar_name) == 0) {
                ++ar_chained_found;
                check(ch(i) == 2, "rad_kernel_chain == 2 for ar_rmsnorm_ihc_junction row");
            }
        }
    }

    check(ar_chained_found == 6, "all 6 ar_rmsnorm_ihc_junction rows (P2P + host twins) report chain == 2");
    check(shadow_dsa_query == 0, "libr4d_hy4flash does not shadow stock libgeneric dsa_query");
    check(shadow_dsa_pool == 0, "libr4d_hy4flash does not shadow stock libgeneric dsa_pool");
    check(shadow_dsa_score32 == 0, "libr4d_hy4flash does not shadow stock libr4d 32-head dsa_score_fp8");
    check(k.dsa_query_i8 != nullptr, "libr4d_hy4flash exports Hy4-unique dsa_query_i8");

    check(k.engram_ids && k.engram_ids_multi && k.engram_norm && k.engram_gate &&
              k.engram_gate_ihc_attn && k.ihc_pre && k.ihc_post && k.rmsnorm_ihc_junction &&
              k.moe_gather_inv_i8g && k.mla_row_norm_rope_store && k.mla_attn_paged_sink &&
              k.mla_attn_sel_sink && k.qsa_work_pool_tail,
          "all 13 Hy4 target kernel rows resolved");
    return k;
}

/* ================================================================ 1. engram_ids & multi */

void ref_engram_ids_one(
    const int32_t* tok, std::vector<int32_t>& state, const int32_t* cu, const int32_t* pos,
    const int32_t* map, const int64_t* mult, const int64_t* vsz, const int64_t* off,
    const int32_t* nacc, const int32_t* sidx, int sidx_pitch,
    int M, int A, int heads, int ngram, int pad, int msize, int image, int video,
    int n_seq, int W, int advance,
    std::vector<int64_t>& ids_out, std::vector<int32_t>& mask_out, std::vector<int32_t>& ahead_out)
{
    const int ctx = ngram - 1;
    const int per = heads / ctx;
    ids_out.assign((size_t)M * heads, 0);
    mask_out.assign((size_t)M, 0);
    ahead_out.assign((size_t)A * heads, 0);

    for (int m = 0; m < M + A; ++m) {
        const bool ah = m >= M;
        int s = -1;
        if (ah) {
            s = n_seq - 1;
        } else {
            for (int i = 0; i < n_seq; ++i)
                if (m >= cu[i] && m < cu[i + 1]) { s = i; break; }
        }
        if (s < 0) continue;
        const int slot = sidx ? sidx[(size_t)s * sidx_pitch] : s;
        if (slot < 0) continue;
        const int o = nacc ? nacc[s] - 1 : 0;
        const int bos = cu[s];
        const int t = m - bos;
        const int32_t* st = state.data() + (size_t)slot * W + o;
        const int pm = ah ? pos[M - 1] + 1 + (m - M) : pos[m];
        const int64_t map_pad = map[pad];
        for (int head = 0; head < heads; ++head) {
            const int order = head / per + 1;
            int64_t mix = 0;
            for (int k = 0; k <= order; ++k) {
                int64_t c = map_pad;
                if (pm >= k) {
                    const int q = ctx + t - k;
                    const int tk = q < ctx ? st[q] : tok[bos + q - ctx];
                    if (tk >= 0 && tk < msize) c = map[tk];
                }
                const int64_t x = (int64_t)((uint64_t)c * (uint64_t)mult[k]);
                mix = (k == 0) ? x : (mix ^ x);
            }
            const int64_t vs = vsz[head];
            const int64_t id = (vs > 0 ? floor_mod(mix, vs) : 0) + off[head];
            if (ah) ahead_out[(size_t)(m - M) * heads + head] = (int32_t)id;
            else ids_out[(size_t)m * heads + head] = id;
        }
        if (!ah) {
            const int t0 = tok[m];
            mask_out[m] = (t0 != pad && t0 != image && t0 != video) ? 1 : 0;
        }
    }

    if (!advance) return;
    for (int s = 0; s < n_seq; ++s) {
        const int bos = cu[s], T = cu[s + 1] - bos;
        if (T <= 0) continue;
        const int slot = sidx ? sidx[(size_t)s * sidx_pitch] : s;
        if (slot < 0) continue;
        const int o = nacc ? nacc[s] - 1 : 0;
        int32_t* sb = state.data() + (size_t)slot * W;
        std::vector<int32_t> nv(ctx, 0);
        for (int i = 0; i < ctx; ++i) {
            if (nacc) nv[i] = (i + 1 < ctx) ? sb[o + i + 1] : tok[bos];
            else {
                const int src = T - ctx + i;
                nv[i] = src >= 0 ? tok[bos + src] : sb[o + T + i];
            }
        }
        for (int i = 0; i < ctx; ++i) sb[i] = nv[i];
        if (nacc)
            for (int t = 1; t < T; ++t) sb[ctx - 1 + t] = tok[bos + t];
    }
}

void test_engram_ids_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] engram_ids & engram_ids_multi (incl. strided sidx_pitch, M=1..128)...\n");
    const int heads = 8, ngram = 3, pad = 0, msize = 128, image = 120, video = 121;
    const int slots = 6, W = 16;

    std::vector<int32_t> h_map(msize);
    for (int i = 0; i < msize; ++i) h_map[i] = (int32_t)((i * 73 + 17) % 1009);
    std::vector<int64_t> h_mult = {
        (int64_t)0x9E3779B185EBCA87ull,
        (int64_t)0xC2B2AE3D27D4EB4Full,
        (int64_t)0x165667B19E3779F9ull,
    };
    std::vector<int64_t> h_vsz(heads), h_off(heads);
    for (int h = 0; h < heads; ++h) {
        h_vsz[h] = 4093 + h * 17;
        h_off[h] = h * 5000;
    }

    for (auto [M, use_nacc, use_i64, sidx_pitch, advance, A] : {
             std::tuple<int,bool,bool,int,int,int>{1,   true,  false, 5, 1, 2},
             std::tuple<int,bool,bool,int,int,int>{7,   true,  true,  4, 1, 3},
             std::tuple<int,bool,bool,int,int,int>{16,  false, false, 1, 0, 0},
             std::tuple<int,bool,bool,int,int,int>{64,  false, false, 5, 1, 4},
             std::tuple<int,bool,bool,int,int,int>{65,  false, true,  3, 1, 0},
             std::tuple<int,bool,bool,int,int,int>{128, false, false, 5, 1, 2},
         }) {
        const int n_seq = (M == 1) ? 1 : (M == 7 ? 2 : 3);
        std::vector<int32_t> cu(n_seq + 1, 0);
        for (int s = 0; s < n_seq; ++s) {
            const int len = (s + 1 == n_seq) ? (M - cu[s]) : (M / n_seq);
            cu[s + 1] = cu[s] + len;
        }
        std::vector<int32_t> tok(M + A), pos(M);
        for (int m = 0; m < M + A; ++m) tok[m] = (int32_t)(rnd() % msize);
        tok[0] = pad;
        if (M > 2) tok[1] = image;
        if (M > 3) tok[2] = video;
        for (int s = 0; s < n_seq; ++s) {
            const int base_pos = (s == 0) ? 0 : (3 + s * 5);
            for (int m = cu[s]; m < cu[s + 1]; ++m) pos[m] = base_pos + (m - cu[s]);
        }
        std::vector<int32_t> st_init((size_t)slots * W);
        for (auto& v : st_init) v = (int32_t)(rnd() % msize);
        std::vector<int32_t> nacc(n_seq);
        for (int s = 0; s < n_seq; ++s) nacc[s] = 1 + (s % 3);

        /* Strided 2D sidx with pitch > 1 exercises sidx_pitch directly. */
        const int slot_order[3] = { 4, 1, 3 };
        std::vector<int32_t> sidx((size_t)n_seq * sidx_pitch, -99);
        for (int s = 0; s < n_seq; ++s) sidx[(size_t)s * sidx_pitch] = slot_order[s];

        std::vector<int32_t> ref_st = st_init;
        std::vector<int64_t> ref_ids;
        std::vector<int32_t> ref_mask, ref_ahead;
        ref_engram_ids_one(tok.data(), ref_st, cu.data(), pos.data(),
                           h_map.data(), h_mult.data(), h_vsz.data(), h_off.data(),
                           use_nacc ? nacc.data() : nullptr, sidx.data(), sidx_pitch,
                           M, A, heads, ngram, pad, msize, image, video, n_seq, W, advance,
                           ref_ids, ref_mask, ref_ahead);

        DevBuf<int32_t> d_tok(tok), d_cu(cu), d_pos(pos), d_map(h_map), d_nacc(nacc), d_sidx(sidx);
        DevBuf<int64_t> d_mult(h_mult), d_vsz(h_vsz), d_off(h_off);
        DevBuf<int32_t> d_st0(st_init), d_st1(st_init);
        DevBuf<int32_t> d_m0(M), d_m1(M), d_a0(std::max(A * heads, 1)), d_a1(std::max(A * heads, 1));
        DevBuf<int64_t> d_i64_0(M * heads), d_i64_1(M * heads);
        DevBuf<int32_t> d_i32_0(M * heads), d_i32_1(M * heads);

        for (int ch : { 0, 1 }) {
            RadTensor t_sidx = (sidx_pitch > 1)
                ? mk_t_pitch2(d_sidx.ptr, RAD_I32, n_seq, 1, sidx_pitch)
                : mk_t(d_sidx.ptr, RAD_I32, { n_seq });
            RadTensor t_ids = use_i64
                ? mk_t(ch ? d_i64_1.ptr : d_i64_0.ptr, RAD_I64, { M, heads })
                : mk_t(ch ? d_i32_1.ptr : d_i32_0.ptr, RAD_I32, { M, heads });
            RadTensor ts[13] = {
                mk_t(d_tok.ptr, RAD_I32, { M + A }),
                mk_t(ch ? d_st1.ptr : d_st0.ptr, RAD_I32, { slots, 1, W }),
                mk_t(d_cu.ptr, RAD_I32, { n_seq + 1 }),
                mk_t(d_pos.ptr, RAD_I32, { M }),
                mk_t(d_map.ptr, RAD_I32, { msize }),
                mk_t(d_mult.ptr, RAD_I64, { ngram }),
                mk_t(d_vsz.ptr, RAD_I64, { heads }),
                mk_t(d_off.ptr, RAD_I64, { heads }),
                use_nacc ? mk_t(d_nacc.ptr, RAD_I32, { n_seq }) : RadTensor{},
                t_sidx,
                t_ids,
                mk_t(ch ? d_m1.ptr : d_m0.ptr, RAD_I32, { M }),
                A > 0 ? mk_t(ch ? d_a1.ptr : d_a0.ptr, RAD_I32, { A, heads }) : RadTensor{},
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", heads), RAD_INT("ngram", ngram),
                RAD_INT("pad", pad), RAD_INT("map_size", msize),
                RAD_INT("image", image), RAD_INT("video", video),
                RAD_INT("advance", advance), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, A > 0 ? 13 : 12, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.engram_ids->launch(&a, nullptr) == RAD_OK, "engram_ids launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto st0 = d_st0.to_host(), st1 = d_st1.to_host();
        const auto m0 = d_m0.to_host(), m1 = d_m1.to_host();
        check(st0 == ref_st && st0 == st1, "engram_ids state exact + chain parity");
        check(m0 == ref_mask && m0 == m1, "engram_ids mask exact + chain parity");
        if (use_i64) {
            const auto i0 = d_i64_0.to_host(), i1 = d_i64_1.to_host();
            check(i0 == ref_ids && i0 == i1, "engram_ids i64 exact + chain parity");
        } else {
            const auto i0 = d_i32_0.to_host(), i1 = d_i32_1.to_host();
            std::vector<int32_t> ref32(ref_ids.size());
            for (size_t i = 0; i < ref_ids.size(); ++i) ref32[i] = (int32_t)ref_ids[i];
            check(i0 == ref32 && i0 == i1, "engram_ids i32 exact + chain parity");
        }
        if (A > 0) {
            const auto a0 = d_a0.to_host(), a1 = d_a1.to_host();
            check(a0 == ref_ahead && a0 == a1, "engram_ids ahead_ids exact + chain parity");
        }
        std::printf("  ok engram_ids M=%3d nacc=%d i64=%d sidx_pitch=%d adv=%d A=%d\n",
                    M, (int)use_nacc, (int)use_i64, sidx_pitch, advance, A);
    }

    /* engram_ids_multi: 3 layers, strided 2D sidx_pitch=4, ahead_ids, chain=0 vs chain=1 */
    {
        const int n_layers = 3, M = 48, A = 3, n_seq = 3, sidx_pitch = 4;
        const std::vector<int32_t> cu = { 0, 12, 29, 48 };
        std::vector<int32_t> tok(M + A), pos(M);
        for (int i = 0; i < M + A; ++i) tok[i] = (int32_t)(rnd() % msize);
        for (int s = 0; s < n_seq; ++s)
            for (int m = cu[s]; m < cu[s + 1]; ++m) pos[m] = s * 4 + (m - cu[s]);
        std::vector<int32_t> st_init((size_t)slots * W);
        for (auto& v : st_init) v = (int32_t)(rnd() % msize);
        std::vector<int32_t> sidx((size_t)n_seq * sidx_pitch, -1);
        sidx[0 * sidx_pitch] = 5;
        sidx[1 * sidx_pitch] = 2;
        sidx[2 * sidx_pitch] = 0;

        std::vector<int32_t> maps((size_t)n_layers * msize);
        std::vector<int64_t> mults((size_t)n_layers * ngram);
        std::vector<int64_t> vszs((size_t)n_layers * heads);
        std::vector<int64_t> offs((size_t)n_layers * heads);
        for (int l = 0; l < n_layers; ++l) {
            for (int i = 0; i < msize; ++i) maps[(size_t)l * msize + i] = (int32_t)((i * (37 + 12 * l) + 9 + l) % 1009);
            for (int k = 0; k < ngram; ++k) mults[(size_t)l * ngram + k] = h_mult[k] ^ ((int64_t)(l + 1) * 0x123456789ll);
            for (int h = 0; h < heads; ++h) {
                vszs[(size_t)l * heads + h] = 3001 + l * 101 + h * 13;
                offs[(size_t)l * heads + h] = l * 40000 + h * 4000;
            }
        }

        std::vector<int32_t> ref_ids((size_t)n_layers * M * heads, 0);
        std::vector<int32_t> ref_ahead((size_t)n_layers * A * heads, 0);
        std::vector<int32_t> ref_mask(M, 0);
        std::vector<int32_t> ref_st;
        for (int l = 0; l < n_layers; ++l) {
            std::vector<int32_t> st_copy = st_init;
            std::vector<int64_t> li;
            std::vector<int32_t> lm, la;
            ref_engram_ids_one(tok.data(), st_copy, cu.data(), pos.data(),
                               maps.data() + (size_t)l * msize,
                               mults.data() + (size_t)l * ngram,
                               vszs.data() + (size_t)l * heads,
                               offs.data() + (size_t)l * heads,
                               nullptr, sidx.data(), sidx_pitch,
                               M, A, heads, ngram, pad, msize, image, video, n_seq, W, 1,
                               li, lm, la);
            for (size_t i = 0; i < li.size(); ++i) ref_ids[(size_t)l * M * heads + i] = (int32_t)li[i];
            for (size_t i = 0; i < la.size(); ++i) ref_ahead[(size_t)l * A * heads + i] = la[i];
            if (l == 0) { ref_mask = lm; ref_st = st_copy; }
        }

        DevBuf<int32_t> d_tok(tok), d_cu(cu), d_pos(pos), d_maps(maps), d_sidx(sidx);
        DevBuf<int64_t> d_mults(mults), d_vszs(vszs), d_offs(offs);
        DevBuf<int32_t> d_st0(st_init), d_st1(st_init);
        DevBuf<int32_t> d_i0(n_layers * M * heads), d_i1(n_layers * M * heads);
        DevBuf<int32_t> d_m0(M), d_m1(M);
        DevBuf<int32_t> d_a0(n_layers * A * heads), d_a1(n_layers * A * heads);

        for (int ch : { 0, 1 }) {
            RadTensor ts[13] = {
                mk_t(d_tok.ptr, RAD_I32, { M + A }),
                mk_t(ch ? d_st1.ptr : d_st0.ptr, RAD_I32, { slots, 1, W }),
                mk_t(d_cu.ptr, RAD_I32, { n_seq + 1 }),
                mk_t(d_pos.ptr, RAD_I32, { M }),
                mk_t(d_maps.ptr, RAD_I32, { n_layers, msize }),
                mk_t(d_mults.ptr, RAD_I64, { n_layers, ngram }),
                mk_t(d_vszs.ptr, RAD_I64, { n_layers, heads }),
                mk_t(d_offs.ptr, RAD_I64, { n_layers, heads }),
                RadTensor{},
                mk_t_pitch2(d_sidx.ptr, RAD_I32, n_seq, 1, sidx_pitch),
                mk_t(ch ? d_i1.ptr : d_i0.ptr, RAD_I32, { n_layers * M, heads }),
                mk_t(ch ? d_m1.ptr : d_m0.ptr, RAD_I32, { M }),
                mk_t(ch ? d_a1.ptr : d_a0.ptr, RAD_I32, { n_layers * A, heads }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("heads", heads), RAD_INT("ngram", ngram),
                RAD_INT("pad", pad), RAD_INT("map_size", msize), RAD_INT("n_layers", n_layers),
                RAD_INT("image", image), RAD_INT("video", video),
                RAD_INT("advance", 1), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 13, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.engram_ids_multi->launch(&a, nullptr) == RAD_OK, "engram_ids_multi launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        check(d_i0.to_host() == ref_ids && d_i0.to_host() == d_i1.to_host(),
              "engram_ids_multi ids exact + chain parity");
        check(d_a0.to_host() == ref_ahead && d_a0.to_host() == d_a1.to_host(),
              "engram_ids_multi ahead_ids exact + chain parity");
        check(d_m0.to_host() == ref_mask && d_m0.to_host() == d_m1.to_host(),
              "engram_ids_multi mask exact + chain parity");
        check(d_st0.to_host() == ref_st && d_st0.to_host() == d_st1.to_host(),
              "engram_ids_multi state exact + chain parity");
        std::printf("  ok engram_ids_multi L=%d M=%d A=%d sidx_pitch=%d\n", n_layers, M, A, sidx_pitch);
    }
}

/* ================================================================ 2. moe_gather_inv_i8g */

void ref_moe_gather_inv_i8g(
    const uint16_t* ye, const float* ew_f, const int32_t* inv,
    int M, int n, int top_k, int g8,
    std::vector<uint16_t>& y_out, std::vector<int8_t>& q8_out, std::vector<float>& s8_out)
{
    y_out.assign((size_t)M * n, 0);
    q8_out.assign((size_t)M * n, 0);
    s8_out.assign((size_t)M * (n / g8), 0.0f);

    for (int t = 0; t < M; ++t) {
        std::vector<float> row_bf(n, 0.0f);
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < top_k; ++j) {
                const int idx = inv[(size_t)t * top_k + j];
                if (idx < 0) continue;
                acc += ew_f[(size_t)t * top_k + j] * bf2f(ye[(size_t)idx * n + c]);
            }
            const uint16_t b = f2bf(acc);
            y_out[(size_t)t * n + c] = b;
            row_bf[c] = bf2f(b);
        }
        /* Rotate each 128-wide block with unnormalized FWHT, then quantize per g8 group. */
        std::vector<float> rot = row_bf;
        for (int b = 0; b < n; b += 128) host_fwht_128(rot.data() + b);
        for (int g = 0; g < n / g8; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < g8; ++i) amax = std::max(amax, std::fabs(rot[g * g8 + i]));
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            s8_out[(size_t)t * (n / g8) + g] = sc;
            const float inv_s = 1.0f / sc;
            for (int i = 0; i < g8; ++i) {
                const float v = std::min(std::max(rot[g * g8 + i] * inv_s, -127.0f), 127.0f);
                q8_out[(size_t)t * n + g * g8 + i] = (int8_t)(int)std::nearbyintf(v);
            }
        }
    }
}

void test_moe_gather_i8g_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] moe_gather_inv_i8g (M=1..128, bf16/f32 ew, g8=128/256, chain parity)...\n");
    const int top_k = 16, n = 512;

    for (auto [M, f32_w, g8] : {
             std::tuple<int,bool,int>{1,   false, 128},
             std::tuple<int,bool,int>{16,  true,  256},
             std::tuple<int,bool,int>{32,  false, 128},
             std::tuple<int,bool,int>{33,  true,  128},
             std::tuple<int,bool,int>{64,  false, 256},
             std::tuple<int,bool,int>{65,  true,  128},
             std::tuple<int,bool,int>{128, false, 256},
         }) {
        const int T = M * top_k;
        std::vector<uint16_t> ye((size_t)T * n);
        for (auto& v : ye) v = f2bf(rndf(-0.6f, 0.6f));
        std::vector<float> ew_f((size_t)M * top_k);
        std::vector<uint16_t> ew_b((size_t)M * top_k);
        for (size_t i = 0; i < ew_f.size(); ++i) {
            const float w = rndf(0.02f, 0.25f);
            ew_b[i] = f2bf(w);
            ew_f[i] = f32_w ? w : bf2f(ew_b[i]);
        }
        std::vector<int32_t> inv((size_t)M * top_k);
        for (int t = 0; t < M; ++t) {
            for (int j = 0; j < top_k; ++j) {
                inv[(size_t)t * top_k + j] = ((t + j) % 13 == 5) ? -1 : ((t * top_k + j * 7 + 3) % T);
            }
        }

        std::vector<uint16_t> ref_y;
        std::vector<int8_t> ref_q8;
        std::vector<float> ref_s8;
        ref_moe_gather_inv_i8g(ye.data(), ew_f.data(), inv.data(), M, n, top_k, g8,
                               ref_y, ref_q8, ref_s8);

        DevBuf<uint16_t> d_ye(ye), d_ewb(ew_b), d_y0(M * n), d_y1(M * n);
        DevBuf<float> d_ewf(ew_f), d_s0(M * (n / g8)), d_s1(M * (n / g8));
        DevBuf<int32_t> d_inv(inv);
        DevBuf<int8_t> d_q0(M * n), d_q1(M * n);

        for (int ch : { 0, 1 }) {
            RadTensor ts[6] = {
                mk_t(d_ye.ptr, RAD_BF16, { T, n }),
                f32_w ? mk_t(d_ewf.ptr, RAD_F32, { M, top_k }) : mk_t(d_ewb.ptr, RAD_BF16, { M, top_k }),
                mk_t(d_inv.ptr, RAD_I32, { M, top_k }),
                mk_t(ch ? d_q1.ptr : d_q0.ptr, RAD_I8, { M, n }),
                mk_t(ch ? d_s1.ptr : d_s0.ptr, RAD_F32, { M, n / g8 }),
                mk_t(ch ? d_y1.ptr : d_y0.ptr, RAD_BF16, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("top_k", top_k),
                RAD_INT("group", g8), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.moe_gather_inv_i8g->launch(&a, nullptr) == RAD_OK, "moe_gather_inv_i8g launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto y0 = d_y0.to_host(), y1 = d_y1.to_host();
        const auto q0 = d_q0.to_host(), q1 = d_q1.to_host();
        const auto s0 = d_s0.to_host(), s1 = d_s1.to_host();
        check(y0 == y1 && q0 == q1 && s0 == s1, "moe_gather_inv_i8g chain=0 == chain=1 bit-exact");

        float max_ydiff = 0.0f, max_sdiff = 0.0f;
        int max_qdiff = 0;
        for (size_t i = 0; i < ref_y.size(); ++i)
            max_ydiff = std::max(max_ydiff, std::fabs(bf2f(y0[i]) - bf2f(ref_y[i])));
        for (size_t i = 0; i < ref_s8.size(); ++i)
            max_sdiff = std::max(max_sdiff, std::fabs(s0[i] - ref_s8[i]));
        for (size_t i = 0; i < ref_q8.size(); ++i)
            max_qdiff = std::max(max_qdiff, std::abs((int)q0[i] - (int)ref_q8[i]));

        check(max_ydiff <= 2e-2f, "moe_gather_inv_i8g y matches ref");
        check(max_sdiff <= 2e-3f, "moe_gather_inv_i8g q8_scale matches ref");
        check(max_qdiff <= 2, "moe_gather_inv_i8g q8 matches ref within 2 codes");
        std::printf("  ok moe_gather_inv_i8g M=%3d f32_w=%d g8=%3d y_diff=%.5f s_diff=%.5f q_diff=%d\n",
                    M, (int)f32_w, g8, max_ydiff, max_sdiff, max_qdiff);
    }

    /* Cross-check form=2 (wide) vs form=3 (16-slot decode) bit-exact parity at M=33. */
    {
        const int M = 33, T = M * top_k, g8 = 128;
        std::vector<uint16_t> ye((size_t)T * n);
        for (auto& v : ye) v = f2bf(rndf(-0.5f, 0.5f));
        std::vector<float> ew((size_t)M * top_k);
        for (auto& v : ew) v = rndf(0.05f, 0.2f);
        std::vector<int32_t> inv((size_t)M * top_k);
        for (int i = 0; i < T; ++i) inv[i] = i;
        DevBuf<uint16_t> d_ye(ye), d_y2(M * n), d_y3(M * n);
        DevBuf<float> d_ew(ew), d_s2(M * (n / g8)), d_s3(M * (n / g8));
        DevBuf<int32_t> d_inv(inv);
        DevBuf<int8_t> d_q2(M * n), d_q3(M * n);
        for (int form : { 2, 3 }) {
            RadTensor ts[6] = {
                mk_t(d_ye.ptr, RAD_BF16, { T, n }), mk_t(d_ew.ptr, RAD_F32, { M, top_k }),
                mk_t(d_inv.ptr, RAD_I32, { M, top_k }),
                mk_t(form == 2 ? d_q2.ptr : d_q3.ptr, RAD_I8, { M, n }),
                mk_t(form == 2 ? d_s2.ptr : d_s3.ptr, RAD_F32, { M, n / g8 }),
                mk_t(form == 2 ? d_y2.ptr : d_y3.ptr, RAD_BF16, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("top_k", top_k),
                RAD_INT("group", g8), RAD_STR("dtype", "bf16"), RAD_INT("form", form),
            };
            RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.moe_gather_inv_i8g->launch(&a, nullptr) == RAD_OK, "moe_gather_inv_i8g form pin ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_y2.to_host() == d_y3.to_host() && d_q2.to_host() == d_q3.to_host() &&
                  d_s2.to_host() == d_s3.to_host(),
              "moe_gather_inv_i8g form=2 == form=3 bit-exact");
    }
}

/* ================================================================ 3. mla_row_norm_rope_store & mla_sink */

void ref_mla_row_front(
    std::vector<uint16_t>& row, const float* gain,
    const int32_t* pos, bool imrope, int sec_h, int sec_w,
    const int32_t* slots, int M, int L, int R, int bs, int n_blocks,
    float eps, double theta, bool kvi8,
    std::vector<uint16_t>& kv_bf16, std::vector<uint8_t>& kv_i8)
{
    const int W = L + R;
    const int row_bytes_i8 = r4d_row_i8::row_bytes(L, R);
    for (int m = 0; m < M; ++m) {
        uint16_t* yr = row.data() + (size_t)m * W;
        double ss = 0.0;
        for (int i = 0; i < L; ++i) {
            const float v = bf2f(yr[i]);
            ss += (double)v * (double)v;
        }
        const float ns = 1.0f / std::sqrt((float)(ss / (double)L) + eps);
        for (int i = 0; i < L; ++i) yr[i] = f2bf(bf2f(yr[i]) * ns * gain[i]);

        for (int i = 0; i < R / 2; ++i) {
            const int comp = imrope ? host_imrope_comp(i, sec_h, sec_w) : 0;
            const int pv = imrope ? pos[(size_t)comp * M + m] : pos[m];
            const double inv_freq = 1.0 / std::pow(theta, (double)(2 * i) / (double)R);
            const double ang = (double)pv * inv_freq;
            const float cc = (float)std::cos(ang), sn = (float)std::sin(ang);
            const float x0 = bf2f(yr[L + 2 * i]), x1 = bf2f(yr[L + 2 * i + 1]);
            yr[L + 2 * i] = f2bf(x0 * cc - x1 * sn);
            yr[L + 2 * i + 1] = f2bf(x0 * sn + x1 * cc);
        }

        const int sl = slots[m];
        if (sl < 0 || sl / bs >= n_blocks) continue;
        const size_t base = (size_t)(sl / bs) * bs + (size_t)(sl % bs);
        if (!kvi8) {
            std::memcpy(kv_bf16.data() + base * W, yr, (size_t)W * sizeof(uint16_t));
        } else {
            uint8_t* dst = kv_i8.data() + base * row_bytes_i8;
            float* scs = (float*)(dst + r4d_row_i8::scales_offset(L));
            for (int b = 0; b < L / 128; ++b) {
                float v[128];
                for (int j = 0; j < 128; ++j) v[j] = bf2f(yr[b * 128 + j]);
                host_fwht_128(v);
                float amax = 0.0f;
                for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
                if (amax > 0.0f) {
                    const float qsc = amax * (1.0f / 127.0f);
                    scs[b] = qsc * r4d_row_i8::kRotScale;
                    for (int j = 0; j < 128; ++j) {
                        const float q = std::min(std::max(v[j] / qsc, -127.0f), 127.0f);
                        dst[b * 128 + j] = (uint8_t)(int8_t)(int)std::nearbyintf(q);
                    }
                } else {
                    scs[b] = 1.0f;
                    std::memset(dst + b * 128, 0, 128);
                }
            }
            std::memcpy(dst + r4d_row_i8::rope_offset(L), yr + L, (size_t)R * sizeof(uint16_t));
        }
    }
}

void ref_mla_sink(
    const uint16_t* q, const uint16_t* qrot, const void* kv, bool kv8, bool rot_out,
    const int32_t* bt, int bt_cols, const int32_t* used, const int32_t* cu, const int32_t* len,
    const float* sinks, uint16_t* out,
    int M, int heads, int seqs, int bs, int pages, int window, float scale, bool sel)
{
    constexpr int D = 512, RD = 64, W = D + RD;
    const int row_bytes_i8 = r4d_row_i8::row_bytes(D, RD);
    const int cap = bt_cols * bs;

    for (int r = 0; r < M; ++r) {
        int lo = 0, hi = 0, trow = r;
        if (sel) {
            lo = 0;
            hi = std::min(std::max(len[r], 0), cap);
            trow = r;
        } else {
            int s = 0;
            while (s + 1 < seqs && cu[s + 1] <= r) ++s;
            const int qlen = cu[s + 1] - cu[s], i = r - cu[s];
            const int p = used[s] - qlen + i;
            hi = std::clamp(p + 1, 0, cap);
            lo = (window > 0 && p + 1 - window > 0) ? std::min(p + 1 - window, hi) : 0;
            trow = s;
        }

        for (int h = 0; h < heads; ++h) {
            const uint16_t* qp = q + ((size_t)r * heads + h) * D;
            const uint16_t* rp = qrot + ((size_t)r * heads + h) * RD;
            std::vector<float> scores(std::max(hi - lo, 0), -INFINITY);
            float mx = -INFINITY;
            for (int tok = lo; tok < hi; ++tok) {
                const int pg = bt[(size_t)trow * bt_cols + (tok / bs)];
                if (pg < 0 || pg >= pages) continue;
                const size_t base = (size_t)pg * bs + (size_t)(tok % bs);
                double dot = 0.0;
                if (kv8) {
                    const uint8_t* krow = (const uint8_t*)kv + base * row_bytes_i8;
                    const float* scs = (const float*)(krow + r4d_row_i8::scales_offset(D));
                    const uint16_t* kr = (const uint16_t*)(krow + r4d_row_i8::rope_offset(D));
                    for (int d = 0; d < D; ++d) {
                        const float kv_val = bf2f(f2bf(scs[d / 128] * (float)(int8_t)krow[d]));
                        dot += (double)bf2f(qp[d]) * (double)kv_val;
                    }
                    for (int d = 0; d < RD; ++d) dot += (double)bf2f(rp[d]) * (double)bf2f(kr[d]);
                } else {
                    const uint16_t* krow = (const uint16_t*)kv + base * W;
                    for (int d = 0; d < D; ++d) dot += (double)bf2f(qp[d]) * (double)bf2f(krow[d]);
                    for (int d = 0; d < RD; ++d) dot += (double)bf2f(rp[d]) * (double)bf2f(krow[D + d]);
                }
                const float sc = (float)dot * scale;
                scores[tok - lo] = sc;
                if (sc > mx) mx = sc;
            }
            uint16_t* op = out + ((size_t)r * heads + h) * D;
            if (mx == -INFINITY) {
                std::memset(op, 0, D * sizeof(uint16_t));
                continue;
            }
            std::vector<float> acc(D, 0.0f);
            float den = 0.0f;
            for (int tok = lo; tok < hi; ++tok) {
                if (scores[tok - lo] == -INFINITY) continue;
                const float w = std::exp(scores[tok - lo] - mx);
                den += w;
                const int pg = bt[(size_t)trow * bt_cols + (tok / bs)];
                const size_t base = (size_t)pg * bs + (size_t)(tok % bs);
                if (kv8) {
                    const uint8_t* krow = (const uint8_t*)kv + base * row_bytes_i8;
                    const float* scs = (const float*)(krow + r4d_row_i8::scales_offset(D));
                    for (int d = 0; d < D; ++d) {
                        const float kv_val = bf2f(f2bf(scs[d / 128] * (float)(int8_t)krow[d]));
                        acc[d] += w * kv_val;
                    }
                } else {
                    const uint16_t* krow = (const uint16_t*)kv + base * W;
                    for (int d = 0; d < D; ++d) acc[d] += w * bf2f(krow[d]);
                }
            }
            const float top = std::max(mx, sinks[h]);
            const float c = std::exp(mx - top);
            const float inv = (den > 0.0f) ? (c / (den * c + std::exp(sinks[h] - top))) : 0.0f;
            if (rot_out) {
                for (int b = 0; b < D; b += 128) host_fwht_128(acc.data() + b);
                for (int d = 0; d < D; ++d) op[d] = f2bf(acc[d] * inv * r4d_row_i8::kRotScale);
            } else {
                for (int d = 0; d < D; ++d) op[d] = f2bf(acc[d] * inv);
            }
        }
    }
}

void test_mla_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] mla_row_norm_rope_store & mla_sink (bf16 + i8/wht128 KV, M=1..128)...\n");
    constexpr int L = 512, R = 64, W = L + R, bs = 16;
    const int row_bytes_i8 = r4d_row_i8::row_bytes(L, R);

    /* Part A: mla_row_norm_rope_store (bf16 & i8 KV, gptj & imrope_gptj, f32 & bf16 gain) */
    for (auto [M, kvi8, imrope, bf_gain] : {
             std::tuple<int,bool,bool,bool>{1,   false, false, false},
             std::tuple<int,bool,bool,bool>{16,  true,  false, true},
             std::tuple<int,bool,bool,bool>{64,  false, true,  false},
             std::tuple<int,bool,bool,bool>{65,  true,  true,  false},
             std::tuple<int,bool,bool,bool>{128, true,  false, false},
         }) {
        const int n_blocks = (M + bs - 1) / bs + 2;
        std::vector<uint16_t> row_init((size_t)M * W);
        for (auto& v : row_init) v = f2bf(rndf(-0.9f, 0.9f));
        std::vector<float> gain_f(L);
        std::vector<uint16_t> gain_b(L);
        for (int i = 0; i < L; ++i) {
            const float g = rndf(0.5f, 1.5f);
            gain_b[i] = f2bf(g);
            gain_f[i] = bf_gain ? bf2f(gain_b[i]) : g;
        }
        std::vector<int32_t> pos((size_t)(imrope ? 3 : 1) * M);
        for (int i = 0; i < (int)pos.size(); ++i) pos[i] = (i * 3 + 7) % 1024;
        std::vector<int32_t> slots(M);
        for (int m = 0; m < M; ++m) slots[m] = (m % 17 == 11) ? -1 : m;

        std::vector<uint16_t> ref_row = row_init;
        std::vector<uint16_t> ref_kv_b((size_t)n_blocks * bs * W, 0);
        std::vector<uint8_t> ref_kv_i((size_t)n_blocks * bs * row_bytes_i8, 0);
        ref_mla_row_front(ref_row, gain_f.data(), pos.data(), imrope, 10, 10,
                          slots.data(), M, L, R, bs, n_blocks, 1e-6f, 10000.0, kvi8,
                          ref_kv_b, ref_kv_i);

        DevBuf<uint16_t> d_r0(row_init), d_r1(row_init), d_gb(gain_b);
        DevBuf<float> d_gf(gain_f);
        DevBuf<int32_t> d_pos(pos), d_sl(slots);
        DevBuf<uint16_t> d_kvb0((size_t)n_blocks * bs * W), d_kvb1((size_t)n_blocks * bs * W);
        DevBuf<uint8_t> d_kvi0((size_t)n_blocks * bs * row_bytes_i8), d_kvi1((size_t)n_blocks * bs * row_bytes_i8);

        for (int ch : { 0, 1 }) {
            RadTensor ts[5] = {
                mk_t(ch ? d_r1.ptr : d_r0.ptr, RAD_BF16, { M, W }),
                bf_gain ? mk_t(d_gb.ptr, RAD_BF16, { L }) : mk_t(d_gf.ptr, RAD_F32, { L }),
                imrope ? mk_t(d_pos.ptr, RAD_I32, { 3, M }) : mk_t(d_pos.ptr, RAD_I32, { M }),
                mk_t(d_sl.ptr, RAD_I32, { M }),
                kvi8 ? mk_t(ch ? d_kvi1.ptr : d_kvi0.ptr, RAD_I8, { n_blocks, 1, bs, row_bytes_i8 })
                     : mk_t(ch ? d_kvb1.ptr : d_kvb0.ptr, RAD_BF16, { n_blocks, 1, bs, W }),
            };
            std::vector<RadParam> ps = {
                RAD_INT("M", M), RAD_INT("latent", L), RAD_INT("rope_dim", R),
                RAD_F64("eps", 1e-6), RAD_F64("theta", 10000.0), RAD_F64("scale", 1.0),
                RAD_STR("mode", imrope ? "imrope_gptj" : "gptj"),
                RAD_INT("block_size", bs), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            if (imrope) ps.push_back(RAD_STR("sections", "12 10 10"));
            RadArgs a{ ts, 5, ps.data(), (int)ps.size(), nullptr, 0 };
            check(hk.mla_row_norm_rope_store->launch(&a, nullptr) == RAD_OK,
                  "mla_row_norm_rope_store launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto r0 = d_r0.to_host(), r1 = d_r1.to_host();
        check(r0 == r1, "mla_row_norm_rope_store row chain=0 == chain=1 bit-exact");
        float max_rdiff = 0.0f;
        for (size_t i = 0; i < ref_row.size(); ++i)
            max_rdiff = std::max(max_rdiff, std::fabs(bf2f(r0[i]) - bf2f(ref_row[i])));
        check(max_rdiff <= 2e-2f, "mla_row_norm_rope_store row matches ref");

        if (!kvi8) {
            const auto k0 = d_kvb0.to_host(), k1 = d_kvb1.to_host();
            check(k0 == k1, "mla_row_norm_rope_store bf16 kv chain=0 == chain=1 bit-exact");
            float max_kdiff = 0.0f;
            for (size_t i = 0; i < ref_kv_b.size(); ++i)
                max_kdiff = std::max(max_kdiff, std::fabs(bf2f(k0[i]) - bf2f(ref_kv_b[i])));
            check(max_kdiff <= 2e-2f, "mla_row_norm_rope_store bf16 kv matches ref");
        } else {
            const auto k0 = d_kvi0.to_host(), k1 = d_kvi1.to_host();
            check(k0 == k1, "mla_row_norm_rope_store i8 kv chain=0 == chain=1 bit-exact");
            int max_cdiff = 0;
            for (int m = 0; m < M; ++m) {
                if (slots[m] < 0) continue;
                const size_t base = (size_t)slots[m] * row_bytes_i8;
                for (int d = 0; d < L; ++d) {
                    const int c0 = (int)(int8_t)k0[base + d];
                    const int cr = (int)(int8_t)ref_kv_i[base + d];
                    max_cdiff = std::max(max_cdiff, std::abs(c0 - cr));
                }
            }
            check(max_cdiff <= 2, "mla_row_norm_rope_store i8 codes match ref within 2");
        }
        std::printf("  ok mla_row_norm_rope_store M=%3d i8=%d imrope=%d bf_gain=%d rdiff=%.5f\n",
                    M, (int)kvi8, (int)imrope, (int)bf_gain, max_rdiff);
    }

    /* Part B: mla_attn_paged_sink & mla_attn_sel_sink (bf16 + i8/wht128 KV) */
    const int heads = 16, ctx_tokens = 96, n_blocks = ctx_tokens / bs;
    std::vector<uint16_t> kv_init_row((size_t)ctx_tokens * W);
    for (auto& v : kv_init_row) v = f2bf(rndf(-0.5f, 0.5f));
    std::vector<float> gain_one(L, 1.0f);
    std::vector<int32_t> pos_seq(ctx_tokens), slot_seq(ctx_tokens);
    for (int i = 0; i < ctx_tokens; ++i) { pos_seq[i] = i; slot_seq[i] = i; }

    /* Populate both bf16 and i8 KV caches through mla_row_norm_rope_store (end-to-end store->attend). */
    DevBuf<uint16_t> d_seed_b(kv_init_row), d_seed_i(kv_init_row);
    DevBuf<float> d_g1(gain_one);
    DevBuf<int32_t> d_pseq(pos_seq), d_sseq(slot_seq);
    DevBuf<uint16_t> d_kv_b((size_t)n_blocks * bs * W);
    DevBuf<uint8_t> d_kv_i((size_t)n_blocks * bs * row_bytes_i8);
    for (int is_i8 : { 0, 1 }) {
        RadTensor ts[5] = {
            mk_t(is_i8 ? d_seed_i.ptr : d_seed_b.ptr, RAD_BF16, { ctx_tokens, W }),
            mk_t(d_g1.ptr, RAD_F32, { L }),
            mk_t(d_pseq.ptr, RAD_I32, { ctx_tokens }),
            mk_t(d_sseq.ptr, RAD_I32, { ctx_tokens }),
            is_i8 ? mk_t(d_kv_i.ptr, RAD_I8, { n_blocks, 1, bs, row_bytes_i8 })
                  : mk_t(d_kv_b.ptr, RAD_BF16, { n_blocks, 1, bs, W }),
        };
        RadParam ps[] = {
            RAD_INT("M", ctx_tokens), RAD_INT("latent", L), RAD_INT("rope_dim", R),
            RAD_F64("eps", 1e-6), RAD_F64("theta", 10000.0), RAD_F64("scale", 1.0),
            RAD_STR("mode", "gptj"), RAD_INT("block_size", bs), RAD_STR("dtype", "bf16"),
        };
        RadArgs a{ ts, 5, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        check(hk.mla_row_norm_rope_store->launch(&a, nullptr) == RAD_OK, "seed MLA KV cache ok");
    }
    HIPCHECK(hipDeviceSynchronize());
    const auto h_kv_b = d_kv_b.to_host();
    const auto h_kv_i = d_kv_i.to_host();

    std::vector<float> sinks(heads);
    for (int h = 0; h < heads; ++h) sinks[h] = rndf(-1.0f, 1.5f);
    DevBuf<float> d_sinks(sinks);
    const float attn_scale = 1.0f / std::sqrt((float)W);

    for (auto [sel, kv8, M, window, stable] : {
             std::tuple<bool,bool,int,int,int>{false, false, 1,   64, 1},
             std::tuple<bool,bool,int,int,int>{false, true,  1,   64, 1},
             std::tuple<bool,bool,int,int,int>{false, false, 16,   0, 1},
             std::tuple<bool,bool,int,int,int>{false, true,  64,  64, 0},
             std::tuple<bool,bool,int,int,int>{false, false, 128,  0, 0},
             std::tuple<bool,bool,int,int,int>{true,  false, 16,   0, 1},
             std::tuple<bool,bool,int,int,int>{true,  true,  64,   0, 0},
         }) {
        std::vector<uint16_t> h_q((size_t)M * heads * L), h_qr((size_t)M * heads * R);
        for (auto& v : h_q) v = f2bf(rndf(-0.35f, 0.35f));
        for (auto& v : h_qr) v = f2bf(rndf(-0.35f, 0.35f));

        const int seqs = sel ? M : (M == 1 ? 1 : 2);
        std::vector<int32_t> bt((size_t)seqs * n_blocks);
        for (int s = 0; s < seqs; ++s)
            for (int b = 0; b < n_blocks; ++b) bt[(size_t)s * n_blocks + b] = b;
        std::vector<int32_t> cu, su, len;
        if (sel) {
            len.resize(M);
            for (int m = 0; m < M; ++m) len[m] = std::min(ctx_tokens, 16 + (m * 7) % (ctx_tokens - 15));
        } else {
            cu = (seqs == 1) ? std::vector<int32_t>{ 0, M } : std::vector<int32_t>{ 0, M / 2, M };
            su.assign(seqs, ctx_tokens);
        }

        std::vector<uint16_t> ref_o((size_t)M * heads * L, 0);
        ref_mla_sink(h_q.data(), h_qr.data(),
                     kv8 ? (const void*)h_kv_i.data() : (const void*)h_kv_b.data(),
                     kv8, kv8, bt.data(), n_blocks,
                     sel ? nullptr : su.data(), sel ? nullptr : cu.data(),
                     sel ? len.data() : nullptr,
                     sinks.data(), ref_o.data(),
                     M, heads, seqs, bs, n_blocks, window, attn_scale, sel);

        DevBuf<uint16_t> d_q(h_q), d_qr(h_qr), d_o0((size_t)M * heads * L), d_o1((size_t)M * heads * L);
        DevBuf<int32_t> d_bt(bt), d_su(su), d_cu(cu), d_len(len);

        const RadKernelInfo* ki = sel ? hk.mla_attn_sel_sink : hk.mla_attn_paged_sink;
        std::vector<RadParam> base_p = {
            RAD_INT("M", M), RAD_INT("heads", heads), RAD_INT("latent_dim", L),
            RAD_INT("rope_dim", R), RAD_INT("block_size", bs), RAD_F64("scale", attn_scale),
            RAD_INT("stable", stable),
            RAD_STR("kv_dtype", kv8 ? "i8" : "bf16"),
            RAD_STR("kv_rot", kv8 ? "wht128" : "none"),
        };
        if (sel) base_p.push_back(RAD_INT("blocks", n_blocks));
        else base_p.push_back(RAD_INT("window", window));

        RadArgs scr_a{ nullptr, 0, base_p.data(), (int)base_p.size(), nullptr, 0 };
        const int64_t sb = ki->scratch ? ki->scratch(&scr_a) : 0;
        check(sb >= 0, "mla_sink scratch query >= 0");
        DevBuf<uint8_t> d_scr((size_t)std::max<int64_t>(sb, 64));

        for (int ch : { 0, 1 }) {
            std::vector<RadParam> ps = base_p;
            ps.push_back(RAD_INT("chain", ch));
            RadTensor kv_t = kv8
                ? mk_t(d_kv_i.ptr, RAD_I8, { n_blocks, 1, bs, row_bytes_i8 })
                : mk_t(d_kv_b.ptr, RAD_BF16, { n_blocks, 1, bs, W });
            std::vector<RadTensor> ts;
            if (sel) {
                ts = {
                    mk_t(d_q.ptr, RAD_BF16, { M, heads, L }),
                    mk_t(d_qr.ptr, RAD_BF16, { M, heads, R }),
                    kv_t,
                    mk_t(d_bt.ptr, RAD_I32, { M, n_blocks }),
                    mk_t(d_len.ptr, RAD_I32, { M }),
                    mk_t(d_sinks.ptr, RAD_F32, { heads }),
                    mk_t(ch ? d_o1.ptr : d_o0.ptr, RAD_BF16, { M, heads, L }),
                };
            } else {
                ts = {
                    mk_t(d_q.ptr, RAD_BF16, { M, heads, L }),
                    mk_t(d_qr.ptr, RAD_BF16, { M, heads, R }),
                    kv_t,
                    mk_t(d_bt.ptr, RAD_I32, { seqs, n_blocks }),
                    mk_t(d_su.ptr, RAD_I32, { seqs }),
                    mk_t(d_cu.ptr, RAD_I32, { seqs + 1 }),
                    mk_t(d_sinks.ptr, RAD_F32, { heads }),
                    mk_t(ch ? d_o1.ptr : d_o0.ptr, RAD_BF16, { M, heads, L }),
                };
            }
            RadArgs a{ ts.data(), (int)ts.size(), ps.data(), (int)ps.size(), d_scr.ptr, sb };
            check(ki->launch(&a, nullptr) == RAD_OK, "mla_sink launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto o0 = d_o0.to_host(), o1 = d_o1.to_host();
        check(o0 == o1, "mla_sink chain=0 == chain=1 bit-exact");
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_o.size(); ++i)
            max_diff = std::max(max_diff, std::fabs(bf2f(o0[i]) - bf2f(ref_o[i])));
        check(max_diff <= 3e-2f, "mla_sink matches host ref");
        std::printf("  ok %-15s i8=%d M=%3d win=%2d stable=%d max_diff=%.5f\n",
                    sel ? "mla_sel_sink" : "mla_paged_sink", (int)kv8, M, window, stable, max_diff);
    }
}

/* ================================================================ 4. qsa_work_pool_tail */

void ref_qsa_work_pool_tail(
    const uint16_t* k, const int32_t* pos, const int32_t* cu,
    std::vector<uint16_t>& state, const int32_t* sidx, int sidx_ld,
    const int32_t* bt, int bt_ld,
    const float* wv, const float* wg, const float* ape, const float* gain,
    const int32_t* rope, int rplane,
    int T, int n, int ratio, int ring, int seqs, int slots, int W, int rd,
    float eps, double theta, bool imrope, int sec_h, int sec_w, int pages,
    std::vector<int32_t>& page_out, std::vector<int32_t>& bpos_out, int bstep,
    std::vector<int32_t>& nc_out, std::vector<uint16_t>& cache_out)
{
    page_out.assign(W, -1);
    bpos_out.assign((size_t)W * bstep, 0);
    nc_out.assign(seqs, 0);
    for (int s = 0; s < seqs; ++s) {
        const int t0 = cu[s], t1 = cu[s + 1];
        nc_out[s] = (t1 > t0) ? (pos[t1 - 1] + 1) / ratio : 0;
    }

    /* Gather before tail update (or note: under t1 - t0 <= ring - ratio + 1 they are disjoint). */
    std::vector<uint16_t> state_after = state;
    for (int s = 0; s < seqs; ++s) {
        const int t0 = cu[s], t1 = cu[s + 1];
        if (t1 - t0 > ring - ratio + 1) continue;
        const int sl = sidx[(size_t)s * sidx_ld];
        if (sl < 0 || sl >= slots) continue;
        for (int t = std::max(t0, t1 - ring); t < t1; ++t) {
            const size_t dst = ((size_t)sl * ring + (size_t)(pos[t] % ring)) * n;
            std::memcpy(state_after.data() + dst, k + (size_t)t * n, (size_t)n * sizeof(uint16_t));
        }
    }

    int run = 0;
    for (int s = 0; s < seqs; ++s) {
        const int t0 = cu[s], t1 = cu[s + 1];
        if (t1 <= t0) continue;
        const int p0 = pos[t0], p1 = pos[t1 - 1];
        const int lo = p0 / ratio;
        const int hi = (p1 + 1) / ratio - 1;
        for (int b = lo; b <= hi; ++b) {
            const int w = run + (b - lo);
            if (w >= W) break;
            const int first = b * ratio;
            const int sl = sidx[(size_t)s * sidx_ld];
            const int pg = (sl < 0) ? -1 : bt[(size_t)s * bt_ld + b];
            page_out[w] = pg;
            int ps[3] = { first, 0, 0 };
            if (imrope) {
                for (int j = 0; j < 3; ++j)
                    ps[j] = (first >= p0) ? rope[(size_t)j * rplane + t0 + (first - p0)]
                                          : first + (rope[t0] - p0);
            }
            for (int j = 0; j < (imrope ? 3 : 1); ++j) bpos_out[(size_t)w * bstep + j] = ps[j];

            if (pg < 0 || pg >= pages) continue;
            const int from = p0 - first;
            const int gp = from > 0 ? std::min(from, ratio) : 0;
            const int gt = t0 + first - p0;
            const int gq = first % ring;

            std::vector<float> xs((size_t)ratio * n, 0.0f);
            for (int i = 0; i < ratio; ++i) {
                const uint16_t* src = (i >= gp)
                    ? (k + (size_t)(gt + i) * n)
                    : (state.data() + ((size_t)sl * ring + (size_t)((gq + i) % ring)) * n);
                for (int c = 0; c < n; ++c) xs[(size_t)i * n + c] = bf2f(src[c]);
            }

            std::vector<float> y(n, 0.0f);
            for (int c = 0; c < n; ++c) {
                float val[4] = {}, gat[4] = {};
                for (int i = 0; i < ratio; ++i) {
                    float v = 0.0f, g = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        v += wv[(size_t)c * n + j] * xs[(size_t)i * n + j];
                        g += wg[(size_t)c * n + j] * xs[(size_t)i * n + j];
                    }
                    val[i] = v;
                    gat[i] = g + ape[(size_t)i * n + c];
                }
                float mx = gat[0];
                for (int i = 1; i < ratio; ++i) mx = std::max(mx, gat[i]);
                float ex[4], den = 0.0f;
                for (int i = 0; i < ratio; ++i) {
                    ex[i] = (float)std::exp((double)(gat[i] - mx));
                    den += ex[i];
                }
                float acc = 0.0f;
                for (int i = 0; i < ratio; ++i) acc += val[i] * (ex[i] / den);
                y[c] = acc;
            }
            double sq = 0.0;
            for (int c = 0; c < n; ++c) sq += (double)y[c] * (double)y[c];
            const float rs = 1.0f / std::sqrt((float)(sq / (double)n) + eps);
            std::vector<float> z(n);
            for (int c = 0; c < n; ++c) z[c] = bf2f(f2bf(gain[c] * (y[c] * rs)));

            uint16_t* dst = cache_out.data() + (size_t)pg * n;
            for (int c = 0; c < n; ++c) {
                float r = z[c];
                const int rc = c - (n - rd);
                if (rc >= 0) {
                    const int pair = rc >> 1;
                    const int comp = imrope ? host_imrope_comp(pair, sec_h, sec_w) : 0;
                    const float inv_freq = (float)(1.0 / std::pow(theta, (double)(2 * pair) / (double)rd));
                    const float ang = (float)ps[comp] * inv_freq;
                    const float cs = (float)std::cos((double)ang), sn = (float)std::sin((double)ang);
                    const float x0 = z[c & ~1], x1 = z[(c & ~1) | 1];
                    r = (rc & 1) ? bf2f(f2bf(x1 * cs + x0 * sn)) : bf2f(f2bf(x0 * cs - x1 * sn));
                }
                dst[c] = f2bf(r);
            }
        }
        run += (hi >= lo) ? (hi - lo + 1) : 0;
    }
    state = state_after;
}

void test_qsa_work_pool_tail_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] qsa_work_pool_tail (narrow/wide, gptj/imrope, strided sidx, T=1..128)...\n");
    constexpr int n = 128, ratio = 4, ring = 16, rd = 64, slots = 4;

    std::vector<float> wv(n * n), wg(n * n), ape(ratio * n), gain_f(n);
    std::vector<uint16_t> gain_b(n);
    for (auto& v : wv) v = rndf(-0.12f, 0.12f);
    for (auto& v : wg) v = rndf(-0.12f, 0.12f);
    for (auto& v : ape) v = rndf(-0.2f, 0.2f);
    for (int i = 0; i < n; ++i) {
        const float g = rndf(0.6f, 1.4f);
        gain_b[i] = f2bf(g);
        gain_f[i] = g;
    }

    for (auto [T, W, imrope, bf_gain] : {
             std::tuple<int,int,bool,bool>{1,   4,  false, false},
             std::tuple<int,int,bool,bool>{10,  8,  true,  true},
             std::tuple<int,int,bool,bool>{64,  20, false, false},
             std::tuple<int,int,bool,bool>{65,  24, true,  false},
             std::tuple<int,int,bool,bool>{128, 36, false, true},
         }) {
        const int seqs = (T == 1) ? 1 : 2;
        const int sidx_ld = 3, bt_ld = 40, pages = 80;
        const int bstep = imrope ? 3 : 1;
        std::vector<int32_t> cu = (seqs == 1) ? std::vector<int32_t>{ 0, T }
                                              : std::vector<int32_t>{ 0, T / 2, T };
        std::vector<int32_t> pos(T);
        for (int s = 0; s < seqs; ++s) {
            /* Start seq 0 at pos 3 so token 0 closes block 0 by straddling the pre-populated ring tail! */
            const int base_p = (s == 0) ? 3 : 5;
            for (int t = cu[s]; t < cu[s + 1]; ++t) pos[t] = base_p + (t - cu[s]);
        }
        std::vector<int32_t> rope((size_t)3 * T);
        for (int j = 0; j < 3; ++j)
            for (int t = 0; t < T; ++t) rope[(size_t)j * T + t] = pos[t] + j * 2;
        std::vector<int32_t> sidx((size_t)seqs * sidx_ld, -1);
        sidx[0 * sidx_ld] = 2;
        if (seqs > 1) sidx[1 * sidx_ld] = 0;
        std::vector<int32_t> bt((size_t)seqs * bt_ld, -1);
        for (int s = 0; s < seqs; ++s)
            for (int b = 0; b < bt_ld; ++b) bt[(size_t)s * bt_ld + b] = (s * 35 + b) % pages;

        std::vector<uint16_t> k((size_t)T * n);
        for (auto& v : k) v = f2bf(rndf(-0.7f, 0.7f));
        std::vector<uint16_t> st_init((size_t)slots * ring * n);
        for (auto& v : st_init) v = f2bf(rndf(-0.7f, 0.7f));

        std::vector<float> eff_gain(n);
        for (int i = 0; i < n; ++i) eff_gain[i] = bf_gain ? bf2f(gain_b[i]) : gain_f[i];

        std::vector<uint16_t> ref_st = st_init;
        std::vector<uint16_t> ref_cache((size_t)pages * n, 0);
        std::vector<int32_t> ref_page, ref_bpos, ref_nc;
        ref_qsa_work_pool_tail(k.data(), pos.data(), cu.data(), ref_st, sidx.data(), sidx_ld,
                               bt.data(), bt_ld, wv.data(), wg.data(), ape.data(), eff_gain.data(),
                               rope.data(), T, T, n, ratio, ring, seqs, slots, W, rd,
                               1e-6f, 10000.0, imrope, 10, 10, pages,
                               ref_page, ref_bpos, bstep, ref_nc, ref_cache);

        DevBuf<uint16_t> d_k(k), d_gb(gain_b), d_st0(st_init), d_st1(st_init);
        DevBuf<uint16_t> d_ca0((size_t)pages * n), d_ca1((size_t)pages * n);
        DevBuf<float> d_wv(wv), d_wg(wg), d_ape(ape), d_gf(gain_f);
        DevBuf<int32_t> d_pos(pos), d_cu(cu), d_sidx(sidx), d_bt(bt), d_rope(rope);
        DevBuf<int32_t> d_pg0(W), d_pg1(W), d_bp0((size_t)W * bstep), d_bp1((size_t)W * bstep);
        DevBuf<int32_t> d_nc0(seqs), d_nc1(seqs);

        for (int ch : { 0, 1 }) {
            RadTensor ts[15] = {
                mk_t(d_k.ptr, RAD_BF16, { T, n }),
                mk_t(d_pos.ptr, RAD_I32, { T }),
                mk_t(d_cu.ptr, RAD_I32, { seqs + 1 }),
                mk_t(ch ? d_st1.ptr : d_st0.ptr, RAD_BF16, { slots, 1, ring, n }),
                mk_t_pitch2(d_sidx.ptr, RAD_I32, seqs, 1, sidx_ld),
                mk_t(d_bt.ptr, RAD_I32, { seqs, bt_ld }),
                mk_t(d_wv.ptr, RAD_F32, { n, n }),
                mk_t(d_wg.ptr, RAD_F32, { n, n }),
                mk_t(d_ape.ptr, RAD_F32, { ratio, n }),
                bf_gain ? mk_t(d_gb.ptr, RAD_BF16, { n }) : mk_t(d_gf.ptr, RAD_F32, { n }),
                imrope ? mk_t(d_rope.ptr, RAD_I32, { 3, T }) : RadTensor{},
                mk_t(ch ? d_pg1.ptr : d_pg0.ptr, RAD_I32, { W }),
                mk_t(ch ? d_bp1.ptr : d_bp0.ptr, RAD_I32, { W, bstep }),
                mk_t(ch ? d_nc1.ptr : d_nc0.ptr, RAD_I32, { seqs }),
                mk_t(ch ? d_ca1.ptr : d_ca0.ptr, RAD_BF16, { pages, 1, ratio, n / ratio }),
            };
            std::vector<RadParam> ps = {
                RAD_INT("M", T), RAD_INT("n", n), RAD_INT("ratio", ratio),
                RAD_INT("ring", ring), RAD_INT("seqs", seqs), RAD_INT("rotary_dim", rd),
                RAD_F64("eps", 1e-6), RAD_F64("theta", 10000.0),
                RAD_STR("mode", imrope ? "imrope_gptj" : "gptj"),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            if (imrope) ps.push_back(RAD_STR("sections", "12 10 10"));
            RadArgs a{ ts, 15, ps.data(), (int)ps.size(), nullptr, 0 };
            check(hk.qsa_work_pool_tail->launch(&a, nullptr) == RAD_OK,
                  "qsa_work_pool_tail launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto pg0 = d_pg0.to_host(), pg1 = d_pg1.to_host();
        const auto bp0 = d_bp0.to_host(), bp1 = d_bp1.to_host();
        const auto nc0 = d_nc0.to_host(), nc1 = d_nc1.to_host();
        const auto st0 = d_st0.to_host(), st1 = d_st1.to_host();
        const auto ca0 = d_ca0.to_host(), ca1 = d_ca1.to_host();

        check(pg0 == ref_page && pg0 == pg1, "qsa_work_pool_tail page exact + chain parity");
        check(bp0 == ref_bpos && bp0 == bp1, "qsa_work_pool_tail bpos exact + chain parity");
        check(nc0 == ref_nc && nc0 == nc1, "qsa_work_pool_tail nc exact + chain parity");
        check(st0 == ref_st && st0 == st1, "qsa_work_pool_tail tail state exact + chain parity");
        check(ca0 == ca1, "qsa_work_pool_tail cache chain=0 == chain=1 bit-exact");

        float max_cdiff = 0.0f;
        for (size_t i = 0; i < ref_cache.size(); ++i)
            max_cdiff = std::max(max_cdiff, std::fabs(bf2f(ca0[i]) - bf2f(ref_cache[i])));
        check(max_cdiff <= 2e-2f, "qsa_work_pool_tail cache matches ref");
        std::printf("  ok qsa_work_pool_tail T=%3d W=%2d imrope=%d bf_gain=%d cdiff=%.5f\n",
                    T, W, (int)imrope, (int)bf_gain, max_cdiff);
    }
}

/* ================================================================ 5. ihc & engram_gate_ihc_attn */

void ref_engram_gate_ihc_attn(
    const uint16_t* key, const uint16_t* val, const int32_t* mask,
    const float* wk, const float* wq, const float* wv, const float* wb,
    std::vector<uint16_t>& h,
    const float* fn, const float* sc, const float* bs, const float* wn,
    int M, int n, int hc, bool has_post, float eg_eps, float eps, float ieps, float heps, float pmag,
    std::vector<uint16_t>& xn_out, std::vector<float>& post_out, std::vector<uint16_t>& x_out,
    std::vector<int8_t>& xq_out, std::vector<float>& xs_out)
{
    const int W = hc * n;
    const int rows = has_post ? 2 * hc : hc;
    xn_out.assign((size_t)M * n, 0);
    x_out.assign((size_t)M * n, 0);
    if (has_post) post_out.assign((size_t)M * hc, 0.0f);
    xq_out.assign((size_t)M * n, 0);
    xs_out.assign((size_t)M * (n / 128), 0.0f);

    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    const float inv_sqrt_n = (float)std::pow((double)n, -0.5);

    for (int r = 0; r < M; ++r) {
        uint16_t* hr = h.data() + (size_t)r * W;
        if (mask[r]) {
            const uint16_t* kr = key + (size_t)r * W;
            const uint16_t* vr = val + (size_t)r * n;
            double sv = 0.0;
            for (int i = 0; i < n; ++i) { const float v = bf2f(vr[i]); sv += (double)v * v; }
            const float inv_v = 1.0f / std::sqrt((float)(sv / n) + eg_eps);
            std::vector<float> gate(hc, 0.0f);
            for (int c = 0; c < hc; ++c) {
                double sk = 0.0, sh = 0.0;
                for (int i = 0; i < n; ++i) {
                    const float kv = bf2f(kr[(size_t)c * n + i]);
                    const float hv = bf2f(hr[(size_t)c * n + i]);
                    sk += (double)kv * kv;
                    sh += (double)hv * hv;
                }
                const float ik = 1.0f / std::sqrt((float)(sk / n) + eg_eps);
                const float iq = 1.0f / std::sqrt((float)(sh / n) + eg_eps);
                double dot = 0.0;
                for (int i = 0; i < n; ++i) {
                    const int j = c * n + i;
                    dot += (double)(wk[j] * bf2f(kr[j]) * ik) * (double)(wq[j] * bf2f(hr[j]) * iq);
                }
                const float d = (float)dot * inv_sqrt_n;
                const float sgn = d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f);
                gate[c] = sig(sgn * std::sqrt(std::max(std::fabs(d), 1e-6f)));
            }
            for (int i = 0; i < n; ++i) {
                const float mn = wv[i] * bf2f(vr[i]) * inv_v;
                for (int c = 0; c < hc; ++c) {
                    const int j = c * n + i;
                    const float upd = bf2f(f2bf(gate[c] * mn + wb[j] * mn));
                    hr[j] = f2bf(bf2f(hr[j]) + upd);
                }
            }
        }

        /* ihc_pre */
        double sh2 = 0.0;
        std::vector<double> dots(rows, 0.0);
        for (int i = 0; i < W; ++i) {
            const float fv = bf2f(hr[i]);
            sh2 += (double)fv * fv;
            for (int j = 0; j < rows; ++j) dots[j] += (double)fn[(size_t)j * W + i] * fv;
        }
        const float inv = 1.0f / std::sqrt((float)(sh2 / W) + ieps);
        std::vector<float> pre(hc, 0.0f);
        for (int j = 0; j < hc; ++j) pre[j] = sig((float)dots[j] * inv * sc[0] + bs[j]) + heps;
        if (has_post)
            for (int j = 0; j < hc; ++j)
                post_out[(size_t)r * hc + j] = pmag * sig((float)dots[hc + j] * inv * sc[1] + bs[hc + j]) + heps;

        std::vector<float> xbf(n);
        for (int i = 0; i < n; ++i) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += pre[j] * bf2f(hr[(size_t)j * n + i]);
            const uint16_t xb = f2bf(s);
            x_out[(size_t)r * n + i] = xb;
            xbf[i] = bf2f(xb);
        }

        /* rmsnorm(x, w_next) */
        double sx2 = 0.0;
        for (int i = 0; i < n; ++i) sx2 += (double)xbf[i] * xbf[i];
        const float nrs = 1.0f / std::sqrt((float)(sx2 / n) + eps);
        std::vector<float> xn_f(n);
        for (int i = 0; i < n; ++i) {
            const uint16_t b = f2bf(xbf[i] * nrs * wn[i]);
            xn_out[(size_t)r * n + i] = b;
            xn_f[i] = bf2f(b);
        }

        /* Optional rotated i8g codes of xn */
        for (int b = 0; b < n; b += 128) {
            float v[128];
            for (int j = 0; j < 128; ++j) v[j] = xn_f[b + j];
            host_fwht_128(v);
            float amax = 0.0f;
            for (int j = 0; j < 128; ++j) amax = std::max(amax, std::fabs(v[j]));
            const float s = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            xs_out[(size_t)r * (n / 128) + b / 128] = s;
            for (int j = 0; j < 128; ++j) {
                const float q = std::min(std::max(v[j] / s, -127.0f), 127.0f);
                xq_out[(size_t)r * n + b + j] = (int8_t)(int)std::nearbyintf(q);
            }
        }
    }
}

void test_ihc_and_engram_gate_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] ihc_pre/post, rmsnorm_ihc_junction, engram_gate_ihc_attn (M=1..128)...\n");
    constexpr int hc = 4, n = 256, W = hc * n;

    for (auto [M, has_post, with_codes, wf32] : {
             std::tuple<int,bool,bool,bool>{1,   true,  true,  true},
             std::tuple<int,bool,bool,bool>{16,  false, false, false},
             std::tuple<int,bool,bool,bool>{64,  true,  true,  false},
             std::tuple<int,bool,bool,bool>{65,  true,  false, true},
             std::tuple<int,bool,bool,bool>{128, false, true,  true},
         }) {
        const int rows = has_post ? 2 * hc : hc;
        std::vector<uint16_t> key((size_t)M * W), val((size_t)M * n), h_init((size_t)M * W);
        for (auto& v : key) v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : val) v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : h_init) v = f2bf(rndf(-0.7f, 0.7f));
        std::vector<int32_t> mask(M);
        for (int r = 0; r < M; ++r) mask[r] = (r % 3 == 1) ? 0 : 1;

        const bool use_f32 = wf32;
        std::vector<float> wk_f(W), wq_f(W), wv_f(n), wb_f(W);
        std::vector<uint16_t> wk_b(W), wq_b(W), wv_b(n), wb_b(W);
        auto fill_w = [&](std::vector<float>& vf, std::vector<uint16_t>& vb, float lo, float hi) {
            for (size_t i = 0; i < vf.size(); ++i) {
                const float x = rndf(lo, hi);
                vb[i] = f2bf(x);
                vf[i] = use_f32 ? x : bf2f(vb[i]);
            }
        };
        fill_w(wk_f, wk_b, 0.5f, 1.5f);
        fill_w(wq_f, wq_b, 0.5f, 1.5f);
        fill_w(wv_f, wv_b, 0.5f, 1.5f);
        fill_w(wb_f, wb_b, -0.3f, 0.3f);

        std::vector<float> fn((size_t)rows * W), sc(has_post ? 2 : 1), bs(rows), wn(n);
        for (auto& v : fn) v = rndf(-0.08f, 0.08f);
        for (auto& v : sc) v = rndf(0.4f, 1.2f);
        for (auto& v : bs) v = rndf(-0.5f, 0.5f);
        for (auto& v : wn) v = rndf(0.6f, 1.4f);

        std::vector<uint16_t> ref_h = h_init, ref_xn, ref_x;
        std::vector<float> ref_post, ref_xs;
        std::vector<int8_t> ref_xq;
        ref_engram_gate_ihc_attn(key.data(), val.data(), mask.data(),
                                 wk_f.data(), wq_f.data(), wv_f.data(), wb_f.data(),
                                 ref_h, fn.data(), sc.data(), bs.data(), wn.data(),
                                 M, n, hc, has_post, 1e-6f, 1e-6f, 1e-6f, 0.01f, 2.0f,
                                 ref_xn, ref_post, ref_x, ref_xq, ref_xs);

        DevBuf<uint16_t> d_key(key), d_val(val), d_h0(h_init), d_h1(h_init);
        DevBuf<uint16_t> d_wkb(wk_b), d_wqb(wq_b), d_wvb(wv_b), d_wbb(wb_b);
        DevBuf<float> d_wkf(wk_f), d_wqf(wq_f), d_wvf(wv_f), d_wbf(wb_f);
        DevBuf<int32_t> d_mask(mask);
        DevBuf<float> d_fn(fn), d_sc(sc), d_bs(bs), d_wn(wn);
        DevBuf<uint16_t> d_xn0((size_t)M * n), d_xn1((size_t)M * n);
        DevBuf<uint16_t> d_x0((size_t)M * n), d_x1((size_t)M * n);
        DevBuf<float> d_p0((size_t)M * hc), d_p1((size_t)M * hc);
        DevBuf<int8_t> d_xq0((size_t)M * n), d_xq1((size_t)M * n);
        DevBuf<float> d_xs0((size_t)M * (n / 128)), d_xs1((size_t)M * (n / 128));

        for (int ch : { 0, 1 }) {
            RadTensor ts[17] = {
                mk_t(d_key.ptr, RAD_BF16, { M, W }),
                mk_t(d_val.ptr, RAD_BF16, { M, n }),
                mk_t(d_mask.ptr, RAD_I32, { M }),
                wf32 ? mk_t(d_wkf.ptr, RAD_F32, { W }) : mk_t(d_wkb.ptr, RAD_BF16, { W }),
                wf32 ? mk_t(d_wqf.ptr, RAD_F32, { W }) : mk_t(d_wqb.ptr, RAD_BF16, { W }),
                wf32 ? mk_t(d_wvf.ptr, RAD_F32, { n }) : mk_t(d_wvb.ptr, RAD_BF16, { n }),
                wf32 ? mk_t(d_wbf.ptr, RAD_F32, { W }) : mk_t(d_wbb.ptr, RAD_BF16, { W }),
                mk_t(ch ? d_h1.ptr : d_h0.ptr, RAD_BF16, { M, W }),
                mk_t(d_fn.ptr, RAD_F32, { rows, W }),
                mk_t(d_sc.ptr, RAD_F32, { has_post ? 2 : 1 }),
                mk_t(d_bs.ptr, RAD_F32, { rows }),
                mk_t(d_wn.ptr, RAD_F32, { n }),
                mk_t(ch ? d_xn1.ptr : d_xn0.ptr, RAD_BF16, { M, n }),
                has_post ? mk_t(ch ? d_p1.ptr : d_p0.ptr, RAD_F32, { M, hc }) : RadTensor{},
                mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { M, n }),
                with_codes ? mk_t(ch ? d_xq1.ptr : d_xq0.ptr, RAD_I8, { M, n }) : RadTensor{},
                with_codes ? mk_t(ch ? d_xs1.ptr : d_xs0.ptr, RAD_F32, { M, n / 128 }) : RadTensor{},
            };
            std::vector<RadParam> ps = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("rows", rows),
                RAD_F64("engram_eps", 1e-6), RAD_F64("eps", 1e-6),
                RAD_F64("ihc_eps", 1e-6), RAD_F64("hc_eps", 0.01),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            if (has_post) ps.push_back(RAD_F64("post_mag", 2.0));
            if (with_codes) ps.push_back(RAD_INT("group", 128));
            RadArgs a{ ts, with_codes ? 17 : 15, ps.data(), (int)ps.size(), nullptr, 0 };
            check(hk.engram_gate_ihc_attn->launch(&a, nullptr) == RAD_OK,
                  "engram_gate_ihc_attn launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());

        const auto h0 = d_h0.to_host(), h1 = d_h1.to_host();
        const auto xn0 = d_xn0.to_host(), xn1 = d_xn1.to_host();
        const auto x0 = d_x0.to_host(), x1 = d_x1.to_host();
        check(h0 == h1 && xn0 == xn1 && x0 == x1, "engram_gate_ihc_attn chain=0 == chain=1 bit-exact");

        float max_hdiff = 0.0f, max_xndiff = 0.0f;
        for (size_t i = 0; i < ref_h.size(); ++i)
            max_hdiff = std::max(max_hdiff, std::fabs(bf2f(h0[i]) - bf2f(ref_h[i])));
        for (size_t i = 0; i < ref_xn.size(); ++i)
            max_xndiff = std::max(max_xndiff, std::fabs(bf2f(xn0[i]) - bf2f(ref_xn[i])));
        check(max_hdiff <= 2e-2f, "engram_gate_ihc_attn h matches ref");
        check(max_xndiff <= 2e-2f, "engram_gate_ihc_attn xn matches ref");

        /* Mask=0 rows must leave h completely untouched bit-for-bit. */
        int mask0_dirty = 0;
        for (int r = 0; r < M; ++r) {
            if (mask[r]) continue;
            for (int c = 0; c < W; ++c)
                if (h0[(size_t)r * W + c] != h_init[(size_t)r * W + c]) ++mask0_dirty;
        }
        check(mask0_dirty == 0, "engram_gate_ihc_attn mask=0 leaves h untouched");

        if (has_post) {
            const auto p0 = d_p0.to_host(), p1 = d_p1.to_host();
            check(p0 == p1, "engram_gate_ihc_attn post chain parity");
            float max_pdiff = 0.0f;
            for (size_t i = 0; i < ref_post.size(); ++i)
                max_pdiff = std::max(max_pdiff, std::fabs(p0[i] - ref_post[i]));
            check(max_pdiff <= 5e-4f, "engram_gate_ihc_attn post matches ref");
        }
        if (with_codes) {
            const auto xq0 = d_xq0.to_host(), xq1 = d_xq1.to_host();
            const auto xs0 = d_xs0.to_host(), xs1 = d_xs1.to_host();
            check(xq0 == xq1 && xs0 == xs1, "engram_gate_ihc_attn xq/xs chain parity");
            int max_qdiff = 0;
            for (size_t i = 0; i < ref_xq.size(); ++i)
                max_qdiff = std::max(max_qdiff, std::abs((int)xq0[i] - (int)ref_xq[i]));
            check(max_qdiff <= 2, "engram_gate_ihc_attn xq matches ref within 2 codes");
        }
        std::printf("  ok engram_gate_ihc_attn M=%3d post=%d codes=%d wf32=%d hdiff=%.5f xndiff=%.5f\n",
                    M, (int)has_post, (int)with_codes, (int)wf32, max_hdiff, max_xndiff);
    }

    /* Standalone ihc_pre, ihc_post, and rmsnorm_ihc_junction chain=0 vs chain=1 parity. */
    {
        const int M = 32, rows = 2 * hc;
        std::vector<uint16_t> h((size_t)M * W), y((size_t)M * n), a_in((size_t)M * n), b_in((size_t)M * n);
        for (auto& v : h) v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : y) v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : a_in) v = f2bf(rndf(-0.7f, 0.7f));
        for (auto& v : b_in) v = f2bf(rndf(-0.7f, 0.7f));
        std::vector<float> fn((size_t)rows * W), sc(2, 0.8f), bs(rows, 0.1f), wp(n, 1.0f), wn(n, 1.0f);
        std::vector<float> post((size_t)M * hc, 0.5f);
        for (auto& v : fn) v = rndf(-0.05f, 0.05f);

        /* ihc_pre */
        DevBuf<uint16_t> d_h(h), d_x0(M * n), d_x1(M * n);
        DevBuf<float> d_fn(fn), d_sc(sc), d_bs(bs), d_p0(M * hc), d_p1(M * hc);
        for (int ch : { 0, 1 }) {
            RadTensor ts[6] = {
                mk_t(d_h.ptr, RAD_BF16, { M, W }), mk_t(d_fn.ptr, RAD_F32, { rows, W }),
                mk_t(d_sc.ptr, RAD_F32, { 2 }), mk_t(d_bs.ptr, RAD_F32, { rows }),
                mk_t(ch ? d_x1.ptr : d_x0.ptr, RAD_BF16, { M, n }),
                mk_t(ch ? d_p1.ptr : d_p0.ptr, RAD_F32, { M, hc }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("rows", rows),
                RAD_F64("eps", 1e-6), RAD_F64("hc_eps", 0.01), RAD_F64("post_mag", 2.0),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.ihc_pre->launch(&a, nullptr) == RAD_OK, "ihc_pre launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_x0.to_host() == d_x1.to_host() && d_p0.to_host() == d_p1.to_host(),
              "ihc_pre chain=0 == chain=1 bit-exact");

        /* ihc_post */
        DevBuf<uint16_t> d_y(y), d_hp0(h), d_hp1(h);
        DevBuf<float> d_post(post);
        for (int ch : { 0, 1 }) {
            RadTensor ts[3] = {
                mk_t(d_y.ptr, RAD_BF16, { M, n }), mk_t(d_post.ptr, RAD_F32, { M, hc }),
                mk_t(ch ? d_hp1.ptr : d_hp0.ptr, RAD_BF16, { M, W }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
            check(hk.ihc_post->launch(&a, nullptr) == RAD_OK, "ihc_post launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_hp0.to_host() == d_hp1.to_host(), "ihc_post chain=0 == chain=1 bit-exact");

        /* rmsnorm_ihc_junction (with add + tail + post) */
        DevBuf<uint16_t> d_a0(a_in), d_a1(a_in), d_b(b_in), d_jh0(h), d_jh1(h), d_jxn0(M * n), d_jxn1(M * n);
        DevBuf<float> d_wp(wp), d_wn(wn), d_jp0(post), d_jp1(post);
        for (int ch : { 0, 1 }) {
            RadTensor ts[10] = {
                mk_t(ch ? d_a1.ptr : d_a0.ptr, RAD_BF16, { M, n }),
                mk_t(d_b.ptr, RAD_BF16, { M, n }),
                mk_t(d_wp.ptr, RAD_F32, { n }),
                mk_t(ch ? d_jp1.ptr : d_jp0.ptr, RAD_F32, { M, hc }),
                mk_t(ch ? d_jh1.ptr : d_jh0.ptr, RAD_BF16, { M, W }),
                mk_t(d_fn.ptr, RAD_F32, { rows, W }),
                mk_t(d_sc.ptr, RAD_F32, { 2 }),
                mk_t(d_bs.ptr, RAD_F32, { rows }),
                mk_t(d_wn.ptr, RAD_F32, { n }),
                mk_t(ch ? d_jxn1.ptr : d_jxn0.ptr, RAD_BF16, { M, n }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc), RAD_INT("rows", rows),
                RAD_F64("eps", 1e-6), RAD_F64("ihc_eps", 1e-6), RAD_F64("hc_eps", 0.01),
                RAD_F64("post_mag", 2.0), RAD_INT("tail", 1), RAD_STR("dtype", "bf16"),
                RAD_INT("chain", ch),
            };
            RadArgs a{ ts, 10, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
            check(hk.rmsnorm_ihc_junction->launch(&a, nullptr) == RAD_OK,
                  "rmsnorm_ihc_junction launch ok");
        }
        HIPCHECK(hipDeviceSynchronize());
        check(d_a0.to_host() == d_a1.to_host() && d_jh0.to_host() == d_jh1.to_host() &&
                  d_jp0.to_host() == d_jp1.to_host() && d_jxn0.to_host() == d_jxn1.to_host(),
              "rmsnorm_ihc_junction chain=0 == chain=1 bit-exact");
        std::printf("  ok ihc_pre / ihc_post / rmsnorm_ihc_junction chain parity (M=%d)\n", M);
    }
}

void test_dsa_query_i8_suite(const Hy4Kernels& hk) {
    std::printf("[GPU] dsa_query_i8 (standard [M, 128] + multi-head [T, 64*128] flatten)...\n");
    if (!hk.dsa_query_i8) return;
    struct Case { int T; int H; };
    const Case cases[] = { { 17, 1 }, { 6, 64 }, { 27, 64 } };
    for (const Case& c : cases) {
        const int M = c.T * c.H;
        std::vector<uint16_t> h_x((size_t)M * 128);
        for (auto& v : h_x) v = f2bf(rndf(-3.0f, 3.0f));
        std::vector<int8_t> ref_q((size_t)M * 128);
        std::vector<float> ref_s((size_t)M);
        for (int r = 0; r < M; ++r) {
            float v[128];
            for (int d = 0; d < 128; ++d) v[d] = bf2f(h_x[(size_t)r * 128 + d]);
            host_fwht_128(v);
            float am = 1e-4f;
            for (int d = 0; d < 128; ++d) {
                v[d] *= 0.08838834764831845f;
                am = std::max(am, std::fabs(v[d]));
            }
            const float sc = am * (1.0f / 127.0f);
            ref_s[(size_t)r] = sc;
            const float inv = 1.0f / sc;
            for (int d = 0; d < 128; ++d) {
                const float clamped = std::min(std::max(v[d] * inv, -127.0f), 127.0f);
                ref_q[(size_t)r * 128 + d] = (int8_t)std::lrintf(clamped);
            }
        }
        DevBuf<uint16_t> d_x(h_x);
        DevBuf<int8_t> d_q((size_t)M * 128);
        DevBuf<float> d_s((size_t)M);
        RadTensor ts[] = {
            mk_t(d_x.ptr, RAD_BF16, { c.T, c.H * 128 }),
            mk_t(d_q.ptr, RAD_I8, { M, 128 }),
            mk_t(d_s.ptr, RAD_F32, { M, 1 }),
        };
        RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 128), RAD_STR("dtype", "bf16") };
        RadArgs a{ ts, 3, ps, 3, nullptr, 0 };
        check(hk.dsa_query_i8->launch(&a, nullptr) == RAD_OK, "dsa_query_i8 launch ok");
        HIPCHECK(hipDeviceSynchronize());
        auto got_q = d_q.to_host();
        auto got_s = d_s.to_host();
        int max_qdiff = 0;
        float max_srel = 0.0f;
        for (int r = 0; r < M; ++r) {
            const float rel = std::fabs(got_s[(size_t)r] - ref_s[(size_t)r]) /
                              std::max(1e-6f, std::fabs(ref_s[(size_t)r]));
            if (rel > max_srel) max_srel = rel;
            for (int d = 0; d < 128; ++d) {
                const int diff = std::abs((int)got_q[(size_t)r * 128 + d] - (int)ref_q[(size_t)r * 128 + d]);
                if (diff > max_qdiff) max_qdiff = diff;
            }
        }
        check(max_qdiff <= 1 && max_srel < 1e-4f, "dsa_query_i8 matches CPU FWHT+i8 reference");
        std::printf("  ok dsa_query_i8 T=%d H=%d M=%d (max_qdiff=%d max_srel=%.2e)\n",
                    c.T, c.H, M, max_qdiff, max_srel);
    }
}

void test_refusals(const Hy4Kernels& hk) {
    std::printf("[GPU] libr4d_hy4flash launch-shim refusals...\n");
    RadArgs empty{};
    check(hk.engram_ids->launch(&empty, nullptr) == RAD_E_INVAL, "engram_ids empty args refused");
    check(hk.engram_ids_multi->launch(&empty, nullptr) == RAD_E_INVAL, "engram_ids_multi empty args refused");
    check(hk.moe_gather_inv_i8g->launch(&empty, nullptr) == RAD_E_INVAL, "moe_gather_inv_i8g empty args refused");
    check(hk.mla_row_norm_rope_store->launch(&empty, nullptr) == RAD_E_INVAL, "mla_row_norm_rope_store empty args refused");
    check(hk.mla_attn_paged_sink->launch(&empty, nullptr) == RAD_E_INVAL, "mla_attn_paged_sink empty args refused");
    check(hk.mla_attn_sel_sink->launch(&empty, nullptr) == RAD_E_INVAL, "mla_attn_sel_sink empty args refused");
    check(hk.qsa_work_pool_tail->launch(&empty, nullptr) == RAD_E_INVAL, "qsa_work_pool_tail empty args refused");
    check(hk.engram_gate_ihc_attn->launch(&empty, nullptr) == RAD_E_INVAL, "engram_gate_ihc_attn empty args refused");
    check(hk.ihc_pre->launch(&empty, nullptr) == RAD_E_INVAL, "ihc_pre empty args refused");
    check(hk.ihc_post->launch(&empty, nullptr) == RAD_E_INVAL, "ihc_post empty args refused");
    check(hk.rmsnorm_ihc_junction->launch(&empty, nullptr) == RAD_E_INVAL, "rmsnorm_ihc_junction empty args refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_hy4flash.so\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "No HIP devices visible\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    const Hy4Kernels hk = load_plugin(argv[1]);
    test_engram_ids_suite(hk);
    test_moe_gather_i8g_suite(hk);
    test_mla_suite(hk);
    test_qsa_work_pool_tail_suite(hk);
    test_ihc_and_engram_gate_suite(hk);
    test_dsa_query_i8_suite(hk);
    test_refusals(hk);

    dlclose(hk.handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_hy4flash_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_hy4flash_gpu_test: all checks passed\n");
    return 0;
}
