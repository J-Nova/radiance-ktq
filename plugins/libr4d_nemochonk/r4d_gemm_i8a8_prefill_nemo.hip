// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
/* r4d_gemm_i8a8_prefill_nemo.hip -- radiance's int8 prefill GEMM (gemm_i8a8_tiled, gemm_iq8r_tiled), copied so
 * that NemoChonk's trunk prefill can be worked on out of tree. Meant to go back upstream.
 *
 * Source: StillDeadcode/radiance v2.13.0, commit fdf733d9. The tile is r4d_gemm_8a8_prefill.h; the code between
 * the "from libr4d/..." marks here is cut from the named file, comments included. Our changes: the two kernels are named
 * nemo_*, the scale group is kBlock instead of a call into libr4d, the entry point at the end.
 *
 * Operands and weight layouts are the stock rows' (r4d.i8h.w.frag64 with r4d.i8.s.t16 or r4d.iq8r.s.t16), so prefill
 * and decode share one weight allocation. Claimed from 65 rows on (r4d_rows.cpp): up to 64 the narrow tiles serve.
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

/* ---- from libr4d/r4d_fp8_wmma.h and kernelcommon/rad_gpu_fp8_frag.h: what the int8 tile uses */
namespace r4d_fp8 {

enum { kFragRows = 16, kFragK = 16, kSuperK = 64, kTileBytes = 1024, kLaneBytes = 32 };

// A/B operand widths are RDNA4's: half of RDNA3's, since RDNA4 dropped the cross-half
// replication. A gfx11-width vector fails to compile here.
typedef int   i2v __attribute__((ext_vector_type(2)));   // fp8 A or B, 2 VGPRs
typedef float f8v __attribute__((ext_vector_type(8)));   // f32 accumulator, 8 VGPRs

constexpr uint32_t kM = 16, kN = 16, kK = 16;

// Int8 form: v_wmma_i32_16x16x16_iu8, both operands signed, at the fp8 rate. The int32 accumulator
// is carried in f8v registers as bits so one accumulator type serves both forms; acc_i32 reads a
// slot back as a number. A 128-K block sums at most 128 * 127 * 127, well inside int32.
typedef int i8v __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f8v mma_i8(i2v a, i2v b, f8v c) {
    return __builtin_bit_cast(f8v, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                       true, a, true, b, __builtin_bit_cast(i8v, c), false));
}
__device__ __forceinline__ float acc_i32(float x) { return (float)__builtin_bit_cast(int, x); }

__device__ __forceinline__ uint32_t frag_c (uint32_t lane) { return lane & 15u; }
__device__ __forceinline__ uint32_t frag_k0(uint32_t lane) { return (lane >> 4) * 8u; }
// Row of D that accumulator slot `j` holds; the column is frag_c(lane).
__device__ __forceinline__ uint32_t acc_row(uint32_t lane, uint32_t j) {
    return (lane >> 4) * 8u + j;
}

__device__ __forceinline__ f8v acc_zero() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

// ---- bf16 scale ---------------------------------------------------------------------------------
//
// A bf16 scale decodes with one shift and one bitcast, and needs no zero test: `0u << 16` is +0.0f.
__device__ __forceinline__ float bscale(uint16_t s) {
    return __uint_as_float((uint32_t)s << 16);
}

// ---- LDS staging ---------------------------------------------------------------------------
//
// A fragment is 8 B per lane, so a 64 B row holds 8 granules, and a fragment read is one granule
// column over sixteen consecutive rows. LDS has 32 banks of 4 B; a row pitch of P bytes puts row r
// at bank (r * P/4) % 32. With the tile width as pitch (64 or 256 B) rows collide and the read
// serialises.
//
// An XOR granule swizzle `(k >> 3) ^ (row & 7)` only permutes within a row, so it separates at most
// 8 rows: rows r and r+8 still collide and the read takes two bank cycles.
//
// A padded pitch P = FK + 8 separates all sixteen. At FK = 64, P/4 = 18 words and 18r % 32 over
// r = 0..15 is
//
//     0 18 4 22 8 26 12 30 16 2 20 6 24 10 28 14
//
// sixteen distinct even banks, so the read is one bank cycle. At FK = 256, 66r % 32 = 2r % 32,
// likewise distinct. The pad must be a multiple of 8 to keep the granule aligned for ds_read_b64;
// +16 (4r % 32, period 8) collides again. The cost is 8 B per row: the prefill tile is 36 KiB per
// block instead of 32, allowing 3 resident blocks per WGP instead of 4, which the saved bank
// cycle outweighs.
template <uint32_t FK>
__device__ __forceinline__ constexpr uint32_t lds_pitch() { return FK + 8u; }

// The 32 bytes a thread stages, held in registers between the global load and the LDS store.
// Load and store are split so the next load can be issued before the barrier; as one call, a
// thread has a single 32-byte request in flight and the K loop becomes a chain of latencies.
struct StageU4 {
    uint32_t x, y, z, w;
    __host__ __device__ StageU4() = default;
    __host__ __device__ constexpr StageU4(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
        : x(a), y(b), z(c), w(d) {}
    __host__ __device__ __forceinline__ explicit StageU4(const uint4& u) : x(u.x), y(u.y), z(u.z), w(u.w) {}
    __host__ __device__ __forceinline__ StageU4& operator=(const uint4& u) {
        x = u.x; y = u.y; z = u.z; w = u.w;
        return *this;
    }
    __host__ __device__ __forceinline__ operator uint4() const { return make_uint4(x, y, z, w); }
};
struct Stage8 { StageU4 v, w; };

// Fragment `t` (bytes 8t) of a 32-byte fragment-order load: 0 and 1 from `v`, 2 and 3 from `w`.
// `t` is constant after unrolling, so this is a register rename, not a branch.
__device__ __forceinline__ i2v frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = { make_uint2(s.v.x, s.v.y), make_uint2(s.v.z, s.v.w),
                         make_uint2(s.w.x, s.w.y), make_uint2(s.w.z, s.w.w) };
    i2v f;
    f[0] = (int)g[t].x;
    f[1] = (int)g[t].y;
    return f;
}

__device__ __forceinline__ Stage8 stage8_load(const uint8_t* __restrict__ src, bool live) {
    Stage8 r;
    r.v = make_uint4(0, 0, 0, 0);
    r.w = make_uint4(0, 0, 0, 0);
    if (live) {
        r.v = *(const uint4*)src;
        r.w = *(const uint4*)(src + 16);
    }
    return r;
}

}  // namespace r4d_fp8

/* ---- from libr4d/r4d_gemm_i8a8.hip */
namespace {

using namespace r4d_fp8;

constexpr uint32_t kWave = 32;

// The scale group along K. The weight's scale grid, the activation quantiser's group
// (r4d_quant_act_fp8) and this fold must agree, so it is one constant, not a build flag.
constexpr uint32_t kBlock = 128;

#include "r4d_gemm_8a8_prefill.h"

template <int RB = 0, uint32_t SB = kBlock>
__global__ __launch_bounds__(kPWaves * kWave) R4D_WAVES(6)
void nemo_gemm_8a8_prefill_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                             const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                             uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
                             uint32_t a_ld, uint32_t sa_ld, uint32_t sw_ld) {
    gemm_8a8_prefill_body<RB, PrefillPlain, false, SB>(A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld,
                                                       sw_ld, PrefillPlain{});
}

/* 4-wave 128(N) x 64(M) prefill tile for small-grid prefill shapes (fewer than 96 128x128 blocks),
 * doubling workgroup parallelism across the 32 WGPs while keeping bit-identical wave accumulators
 * and fold order. */
__global__ __launch_bounds__(kPWW * kWave) R4D_WAVES(6)
void nemo_gemm_8a8_prefill_m64_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Sa,
                                 const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw,
                                 uint16_t* __restrict__ C, uint32_t M, uint32_t K, uint32_t N,
                                 uint32_t a_ld, uint32_t sa_ld, uint32_t sw_ld) {
    gemm_8a8_prefill_body<0, PrefillPlain, false, kBlock, false, 1u>(
        A, Sa, W, Sw, C, M, K, N, a_ld, sa_ld, sw_ld, PrefillPlain{});
}

/* ---- from libr4d/r4d_quant_args.h */
enum { F_A = 0, F_ASCALE = 1, F_B = 2, F_BSCALE = 3, F_Y = 4 };

struct I8GemmOps {
    const RadTensor *a, *ascale, *b, *bscale, *y;
    long long M, N, K, nkb;
    /* The scale group along K: R4D_I8_GROUP, or R4D_I8_GROUP_WIDE for an int8 row-scale weight
     * whose op says `group` 256 (IQ8R). Both scale planes have K / group columns. */
    long long group;
    long a_ld, sa_ld, w_ld, sw_ld;    /* a_ld / w_ld in elements here; see the note at each use */
};

/* Reads and checks the int8 GEMM family's operands and pitches. libr4d takes the weight pitch in
 * bytes and the scale pitch in elements: an int8 row is bytes, a bf16 scale row is not. The
 * weight's scale plane is one bf16 per row per `group` of K (R4D_I8_GROUP, or R4D_I8_GROUP_WIDE
 * for IQ8R). */
static inline int i8_gemm_ops(const RadArgs* a, I8GemmOps* g) {
    std::memset(g, 0, sizeof(*g));
    /* No int8 GEMM here reads a partitioned weight's `pb1`/`pb2`; refuse rather than ignore. */
    if (r4d_geti_or(a, "pb1", 0) > 0 || r4d_geti_or(a, "pb2", 0) > 0) return R4D_NO(RAD_E_UNSUPPORTED);
    g->a      = r4d_opt(a, F_A);
    g->ascale = r4d_opt(a, F_ASCALE);
    g->b      = r4d_opt(a, F_B);
    g->bscale = r4d_opt(a, F_BSCALE);
    g->y      = r4d_opt(a, F_Y);
    if (!g->a || !g->ascale || !g->b || !g->bscale || !g->y) return R4D_NO(RAD_E_INVAL);

    if (g->b->rank != 2 || g->bscale->rank != 2) return R4D_NO(RAD_E_SHAPE);
    /* Rows are dim 0 and everything after it is the row, as in r4d_rad_quant_act_i8g. A gated
     * attention q|gate projection is declared [tokens, heads, 2*head_dim] for the de-interleave
     * that follows; to the GEMM its N is heads*2*head_dim, so rank > 2 must be accepted. */
    if (g->y->rank < 2) return R4D_NO(RAD_E_SHAPE);
    g->M = g->y->shape[0];
    if (g->M < 1 || r4d_numel(g->y) % g->M) return R4D_NO(RAD_E_SHAPE);
    g->N = r4d_numel(g->y) / g->M;
    g->K = g->b->shape[1];
    if (g->b->shape[0] != g->N) return R4D_NO(RAD_E_SHAPE);
    if (g->N < 1 || g->K < 1) return R4D_NO(RAD_E_SHAPE);

    /* The layout hook and the container use R4D_I8_GROUP and libr4d compiles its own copy; a
     * mismatch would be a silently wrong scale grid. */
    const long long blk = (long long)kBlock;
    if (blk != R4D_I8_GROUP) return R4D_NO(RAD_E_SHAPE);
    g->group = r4d_geti_or(a, "group", blk);
    if (g->group != blk && g->group != R4D_I8_GROUP_WIDE) return R4D_NO(RAD_E_SHAPE);
    if (g->group != blk && g->K % g->group) return R4D_NO(RAD_E_SHAPE);
    g->nkb = (g->K + g->group - 1) / g->group;
    /* Check the scale plane's extents: a wrong grid still reads plausible numbers. A trellis
     * weight's two-level scale (u8 per row per group under a second level) is a view of two
     * planes, declared at the weight's logical extents [N][K] (which no one-level scale is); its
     * layout widens it to the bf16 [N][K/group] a one-level scale is, at that plane's pitch. */
    const bool two = g->bscale->shape[0] == g->N && g->bscale->shape[1] == g->K;
    if (!two) {
        if (g->bscale->shape[0] != g->N || g->bscale->shape[1] != g->nkb)
            return R4D_NO(RAD_E_SHAPE);
    }

    const long long wp = r4d_row_pitch(g->b), sp = two ? g->nkb : r4d_row_pitch(g->bscale);
    const long long yp = r4d_row_pitch(g->y);
    if (wp < 0 || sp < 0 || yp < 0) return R4D_NO(RAD_E_STRIDE);
    /* The output has no pitch argument -- libr4d writes C[r*N + c]. */
    if (yp != g->N) return R4D_NO(RAD_E_STRIDE);
    g->w_ld = wp;      /* elements == bytes for int8 */
    g->sw_ld = sp;

    if (g->a->rank < 2) return R4D_NO(RAD_E_SHAPE);
    if (g->a->shape[0] != g->M || r4d_numel(g->a) != g->M * g->K) return R4D_NO(RAD_E_SHAPE);
    const long long ap = r4d_row_pitch(g->a);
    if (ap < 0) return R4D_NO(RAD_E_STRIDE);
    g->a_ld = ap;
    if (g->ascale->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (g->ascale->shape[0] != g->M || g->ascale->shape[1] != g->nkb) return R4D_NO(RAD_E_SHAPE);
    const long long asp = r4d_row_pitch(g->ascale);
    if (asp < 0) return R4D_NO(RAD_E_STRIDE);
    g->sa_ld = asp;
    /* 16 bytes: the widest weight load in the family is a uint4 (matvec) or a 32-byte staged pair
     * (GEMM), both at a 16-byte offset from the row base. */
    if (!r4d_aligned(g->a->data, 16) || !r4d_aligned(g->b->data, 16)) return R4D_NO(RAD_E_ALIGN);
    return RAD_OK;
}

/* ---- from libr4d/r4d_gemm_i8a8.hip */
template <int RB, uint32_t SB>
static int gemm_8a8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int a_ld, int sa_ld, int w_ld, int sw_ld, long stream) {
    if (!a || !ascale || !wq || !ws || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    // Required: the fold assumes whole SB-column scale blocks, and a block's 128 weight rows are
    // one scale row.
    if (K % (int)SB) return -4;
    if (N % (int)kPBN) return -5;
    // C is written 16 bytes at a time.
    if ((uintptr_t)c & 15u) return -3;
    if (!a_ld)  a_ld  = K;
    (void)w_ld;   // the fragment-order plane has no row pitch
    const int nkb = (K + (int)SB - 1) / (int)SB;
    if (!sa_ld) sa_ld = nkb;
    if (!sw_ld) sw_ld = nkb;

    const uint32_t m_blks = ((uint32_t)M + kPBM - 1u) / kPBM;
    const uint32_t n_blks = (uint32_t)N / kPBN;
    if constexpr (RB == 0 && SB == kBlock) {
        if (m_blks * n_blks < 96u) {
            constexpr uint32_t kM64 = kPBM / 2u;
            const uint32_t m64_blks = ((uint32_t)M + kM64 - 1u) / kM64;
            const dim3 grid(r4d_cliff_rows(m64_blks * n_blks, 1u, kPWW), 1u, 1u);
            const int rc = R4D_EMIT((RadStream)(uintptr_t)stream, nemo_gemm_8a8_prefill_m64_kernel,
                                    grid, dim3(kPWW * kWave), 0, (const uint8_t*)a,
                                    (const float*)ascale, (const uint8_t*)wq, (const uint16_t*)ws,
                                    (uint16_t*)c, (uint32_t)M, (uint32_t)K, (uint32_t)N,
                                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)sw_ld);
            return rc == RAD_OK && hipGetLastError() == hipSuccess ? 0 : -6;
        }
    }
    const dim3 grid(r4d_cliff_rows(m_blks * n_blks, 1u, kPWaves), 1u, 1u);
    const int rc = R4D_EMIT((RadStream)(uintptr_t)stream, (nemo_gemm_8a8_prefill_kernel<RB, SB>), grid,
                            dim3(kPWaves * kWave), 0, (const uint8_t*)a, (const float*)ascale,
                            (const uint8_t*)wq, (const uint16_t*)ws, (uint16_t*)c, (uint32_t)M,
                            (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)sa_ld,
                            (uint32_t)sw_ld);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? 0 : -6;
}

/* The operands of an int8 linear, with the activation's dtype checked. */
static int i8_gemm_ops_checked(const RadArgs* a, I8GemmOps* g) {
    const int rc = i8_gemm_ops(a, g);
    if (rc != RAD_OK) return rc;
    if (g->a->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_nemo_gemm_i8a8_prefill(const RadArgs* a, RadStream s) {
    I8GemmOps g;
    const int rc = i8_gemm_ops_checked(a, &g);
    if (rc != RAD_OK) return rc;
    const auto launch = g.group == R4D_I8_GROUP_WIDE ? gemm_8a8_tiled<0, 256u> : gemm_8a8_tiled<0, kBlock>;
    return launch(r4d_addr(g.a), r4d_addr(g.ascale), r4d_addr(g.b), r4d_addr(g.bscale), r4d_addr(g.y),
                  (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld, (int)g.w_ld, (int)g.sw_ld,
                  (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_SHAPE;
}
