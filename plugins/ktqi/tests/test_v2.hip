// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// test_v2.hip -- the KTQ-V2 draft (include/ktqi_code.h) through the plugin ABI: every value a launch's kernels decode, against the oracle.
//   test_v2 KTQI.so [--rates 2,2.5,3,3.5,4] [--quick 1] [--cases SUBSTR] [--v1 1]
//     (--v1: V1 weights in V1's encoding only, so any ktqi.so can run it: a failure here is not the draft's)
// A launch's inputs are rows of the 128-point Hadamard matrix with unit scales, so a rotated row is one unit vector and an output row the transform of one column
// of the decoded matrix: f32 outputs give the values back to well under half a step of the code, and each must round to the oracle's (ktqi_decode_tile_code: the
// exact values, or the int8 grid's where an int8 form runs). Random records; both activation modes; the row counts of every form (GEMV, the decode
// form, the K split, the slab form, the int8 GEMM fused and in two passes, T2).
// A stacked weight's suh.1 is a buffer of its own, as the loader gives it; "alias" launches pass suh's pointer for both (once counted as one plane by the
// kernels and two by the host: wrong rows from the second on).
// And: a V2 weight with V1's own constants, window and no ring gives V1's output byte for byte; the encoding reads back and other drafts, tags and
// windows are refused. Last line PASS / FAIL.
#include <hip/hip_runtime.h>
#include "ktqi.h"
#include "ktqi_code.h"
#include "ktqi_dev.h"
#include "ktq_decode.h"
#include "ktqi_pin.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static uint64_t RNG = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (uint32_t)(RNG >> 16); }
static const RadKernelInfo *F16 = nullptr, *A8 = nullptr;
static void (*PIN)(int, int64_t) = nullptr;
static bool V1_ONLY = false, ALIAS = false;
static long FAILS = 0, RUNS = 0, VALUES = 0;

static RadTensor tensor(void* d, uint32_t dt, int64_t r0, int64_t r1) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r0; t.shape[1] = r1; t.stride[0] = r1; t.stride[1] = 1;
    return t;
}
static void* up(const void* p, size_t n) { void* d; HIPCHECK(hipMalloc(&d, n)); HIPCHECK(hipMemcpy(d, p, n, hipMemcpyHostToDevice)); return d; }

struct Weight {
    Ktq2Weight w;
    RadEncoding e;
    char rate[16], cb[KTQ2_CB_STR];
    std::vector<uint32_t> rec;
    void *drec = nullptr, *suh = nullptr, *suh1 = nullptr, *svh = nullptr;
    std::vector<uint16_t> val[2];   // the oracle's fp16 value of every weight [rows][cols], rotated basis: exact, int8 grid
};

static std::vector<RadParam> params(const Weight& W, int64_t T, const char* act) {
    return { RAD_INT("M", T), RAD_INT("N", W.w.rows), RAD_INT("K", W.w.cols), RAD_STR("rate", W.rate), RAD_STR("codebook", W.cb), RAD_STR("act", act) };
}

static bool store(Weight& W) {   // the plugin's layout hook on the record
    auto p = params(W, 16, "f16");
    RadTensor pl = tensor(W.rec.data(), RAD_U32, W.w.rows / 16, ktqi_row_words(W.w.cols, W.w.m));
    RadLayout L;
    int sel = KTQI_PLANE_RECORD;
    if (F16->layout(p.data(), 6, KTQI_OPD_RECORD, &W.e, &sel, &pl, 1, &L) != RAD_OK) return false;
    std::vector<char> b((size_t)L.bytes);
    F16->relayout(p.data(), 6, KTQI_OPD_RECORD, &W.e, &sel, &pl, 1, b.data(), L.bytes);
    W.drec = up(b.data(), b.size());
    std::vector<uint16_t> one((size_t)std::max(W.w.rows, W.w.cols), 0x3C00);
    W.suh = up(one.data(), (size_t)W.w.cols * 2);
    W.suh1 = up(one.data(), (size_t)W.w.cols * 2);
    W.svh = up(one.data(), (size_t)W.w.rows * 2);
    return true;
}
static void drop(Weight& W) { for (void* p : { W.drec, W.suh, W.suh1, W.svh }) if (p) (void)hipFree(p); }

static void oracle(Weight& W) {   // the tiles in their rings (one matrix: not stacked, or each half its own)
    const int64_t N = W.w.rows, K = W.w.cols, tn = N / 16, tk = K / 16, half = W.w.stacked ? tn / 2 : tn, nw = W.w.m / 2;
    const int64_t g = half / 8, q = g % W.w.code.parts ? g : g / W.w.code.parts;
    for (auto& v : W.val) v.resize((size_t)(N * K));
    for (int64_t c = 0; c < tn; ++c) {
        const int64_t c0 = c >= half ? half : 0, ct = c - c0, cp = c0 + ktqi_ring_prev(ct / 8, q, W.w.code.ring) * 8 + ct % 8;
        for (int64_t a = 0; a < tk; ++a) {
            uint16_t v[256];
            int8_t q8[256];
            const bool grid = W.w.code.kind != KTQI_CB_CUB;
            if (ktqi_decode_tile_code(&W.rec[(size_t)((c * tk + a) * nw)], &W.rec[(size_t)((cp * tk + a) * nw)], W.w.m, &W.w.code, v, grid ? q8 : nullptr, nullptr)) { std::printf("oracle\n"); std::exit(2); }
            for (int p = 0; p < 256; ++p) {
                int r, cc;
                ktq_pos_to_tile(p, &r, &cc);
                const size_t at = (size_t)((c * 16 + cc) * K + a * 16 + r);
                W.val[0][at] = v[p];
                W.val[1][at] = grid ? ktq_half_from_double((double)((float)q8[p] * 4.0f * ktq_half_to_float(0x1EEE))) : v[p];
            }
        }
    }
}

static void fwht(float* v) { for (int w = 1; w < 128; w <<= 1) for (int i = 0; i < 128; ++i) if (!(i & w)) { const float a = v[i], b = v[i + w]; v[i] = a + b; v[i + w] = a - b; } }

// one launch of T rows over columns cols[T]; y [T][N], f32 (dt RAD_F32) or bf16
static std::vector<char> launch(const Weight& W, const char* act, const std::vector<int>& cols, uint32_t dt, bool random_x = false) {
    const int64_t T = (int64_t)cols.size(), N = W.w.rows, K = W.w.cols;
    std::vector<uint16_t> x((size_t)(T * K), 0);
    for (int64_t t = 0; t < T; ++t) {
        const int c = cols[(size_t)t], b = c / 128 * 128;
        for (int i = 0; i < (random_x ? (int)K : 128); ++i) x[(size_t)(t * K + (random_x ? i : b + i))] = random_x ? (uint16_t)((rnd() & 0x807F) | 0x3F00) : __builtin_parity((unsigned)(i & (c - b))) ? 0xBF80 : 0x3F80;
    }
    void *dx = up(x.data(), x.size() * 2), *y;
    const size_t yb = (size_t)(T * N) * (dt == RAD_F32 ? 4 : 2);
    HIPCHECK(hipMalloc(&y, yb));
    HIPCHECK(hipMemset(y, 0xFF, yb));
    auto p = params(W, T, act);
    RadTensor t[6]{};
    t[0] = tensor(dx, RAD_BF16, T, K);
    t[1] = tensor(W.drec, KTQI_DT_TILES, N / 16, ktqi_row_words(K, W.w.m));
    t[2] = tensor(W.suh, RAD_F16, 1, K);
    t[3] = tensor(W.svh, RAD_F16, N, 1);
    t[4] = tensor(!W.w.stacked ? nullptr : ALIAS ? W.suh : W.suh1, RAD_F16, 1, K);
    t[5] = tensor(y, dt, T, N);
    RadArgs a{};
    a.t = t; a.n_t = 6; a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
    const RadKernelInfo* k = std::strcmp(act, "f16") ? A8 : F16;
    const int64_t sb = k->scratch(&a);
    void* sc = nullptr;
    if (sb > 0) HIPCHECK(hipMalloc(&sc, (size_t)sb));
    a.scratch = sc; a.scratch_bytes = sb;
    const int rc = k->launch(&a, nullptr);
    HIPCHECK(hipDeviceSynchronize());
    std::vector<char> out(yb);
    HIPCHECK(hipMemcpy(out.data(), y, yb, hipMemcpyDeviceToHost));
    (void)hipFree(dx); (void)hipFree(y);
    if (sc) (void)hipFree(sc);
    if (rc != RAD_OK) { ++FAILS; std::printf("  launch failed: %d (%s, %s, T %lld)\n", rc, W.cb, act, (long long)T); out.clear(); }
    return out;
}

// Every value of the columns a launch reads, rounded to the code's steps, against the oracle's. grid: the int8 forms' values.
static void check(const Weight& W, const char* what, const char* act, int T, int first) {
    const int64_t N = W.w.rows, K = W.w.cols;
    std::vector<int> cols((size_t)T);
    for (int t = 0; t < T; ++t) cols[(size_t)t] = (int)((first + (int64_t)t * 37) % K);
    const auto out = launch(W, act, cols, RAD_F32);
    if (out.empty()) return;
    const float* y = (const float*)out.data();
    long bad[2] = { 0, 0 };
    double worst[2] = { 0, 0 };
    std::vector<float> v(128);
    for (int t = 0; t < T; ++t)
        for (int64_t b = 0; b < N; b += 128) {
            std::memcpy(v.data(), y + t * N + b, 512);
            fwht(v.data());
            for (int i = 0; i < 128; ++i)
                for (int g = 0; g < 2; ++g) {
                    const double e = std::fabs((double)v[(size_t)i] / 128 - ktq_half_to_float(W.val[g][(size_t)((b + i) * K + cols[(size_t)t])]));
                    worst[g] = std::max(worst[g], e);
                    bad[g] += !(e < 0.5 * 0.00676727294921875);   // half of the smallest step (K_INV; cub: tighter near 0, its own bound below)
                }
        }
    const int g = bad[1] < bad[0] ? 1 : 0;   // which of the two values this form serves
    ++RUNS; VALUES += (long)T * N;
    const bool ok = bad[g] == 0;
    if (!ok) ++FAILS;
    std::printf("  %-10s %-7s T %4d  %s values, wrong %ld, worst error %.5f%s\n", what, act, T, bad[0] == bad[1] ? "exact = int8" : g ? "int8" : "exact", bad[g], worst[g], ok ? "" : "  FAIL");
}

static bool make(Weight& W, const char* line, int m, int L, int ring, int parts, int64_t N, int64_t K, bool stacked, int act) {
    std::memset(&W.w, 0, sizeof W.w);
    if (ktqi_code_parse(line, &W.w.code)) return false;
    W.w.code.window = L ? L : ktqi_code_reach(&W.w.code, m); W.w.code.ring = ring; W.w.code.parts = parts;
    W.w.m = m; W.w.rows = N; W.w.cols = K; W.w.stacked = stacked; W.w.act = act;
    if (ktqi_code_unserved(&W.w.code, m) || ktq2_encoding_make(&W.w, &W.e) != RAD_OK) return false;
    ktqi_rate_str(m, W.rate);
    ktqi_code_param(&W.w.code, N, stacked, W.cb);
    if (V1_ONLY && ktqi_encoding_make(m, KTQI_CB_MAD, stacked, N, K, &W.e) != RAD_OK) return false;   // the code is V1's: only the record's spelling differs
    W.rec.resize((size_t)(N / 16 * ktqi_row_words(K, m)));
    for (auto& x : W.rec) x = rnd() ^ (rnd() << 16);
    return true;
}

static void encodings() {   // refusals by the reader
    Ktq2Weight w{}, r;
    const char* why = nullptr;
    char t[KTQ2_CODE_STR];
    RadEncoding e, x;
    ktqi_code_parse("pkb a=12345679 s=8,8 mask=ff step=1eee", &w.code);   // constants no table has
    w.code.window = 16; w.code.ring = 8; w.code.parts = 4; w.m = 40; w.rows = 34816; w.cols = 5120; w.stacked = 1;
    bool ok = ktq2_encoding_make(&w, &e) == RAD_OK;
    ok = ok && ktq2_encoding_read(&e, nullptr, &r, &why) == RAD_E_FORMAT && ktq2_encoding_read(&e, ktqi_code_table(KTQI_LINE_PKB), &r, &why) == RAD_E_FORMAT;
    ok = ok && ktq2_encoding_read(&e, ktqi_code_text(&w.code, t), &r, &why) == RAD_OK && !std::memcmp(&r, &w, sizeof r);
    int m, cb, st; int64_t er, ec;
    ok = ok && ktqi_encoding_read(&e, &m, &cb, &st, &er, &ec) == RAD_E_UNSUPPORTED;   // a V1 reader does not take it
    x = e; x.scheme[6] = '2';
    ok = ok && ktq2_encoding_read(&x, t, &r, &why) == RAD_E_FORMAT && std::strstr(why, "another draft");
    ktqi_code_parse(ktqi_code_table(KTQI_LINE_MAD), &w.code);
    w.code.window = 24; w.code.ring = 8; w.code.parts = 4; w.m = 56;
    ok = ok && ktqi_code_unserved(&w.code, w.m) != nullptr;
    w.code.window = 25;
    ok = ok && ktq2_encoding_make(&w, &e) != RAD_OK;
    if (!ok) ++FAILS;
    std::printf("encoding: read back, unknown constants, another draft, a window past the word reads: %s\n", ok ? "ok" : "FAIL");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_v2 KTQI.so [--rates a,b] [--quick 1]\n"); return 2; }
    std::string rates = "2,2.125,2.25,2.5,2.625,2.75,2.875,3,3.125,3.25,3.5,3.875,4";
    bool quick = false;
    std::string only;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--rates")) rates = argv[i + 1];
        else if (!std::strcmp(argv[i], "--cases")) only = argv[i + 1];
        else if (!std::strcmp(argv[i], "--v1")) V1_ONLY = std::atoi(argv[i + 1]) != 0;
        else if (!std::strcmp(argv[i], "--quick")) quick = std::atoi(argv[i + 1]) != 0;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto cnt = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    for (int i = 0; i < cnt(); ++i) {
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt")) F16 = at(i);
        if (!std::strcmp(at(i)->name, "ktqi_gemm_nt_a8")) A8 = at(i);
    }
    PIN = (void (*)(int, int64_t))dlsym(h, "ktqi_test_pin");
    if (!F16 || !A8 || !PIN) { std::fprintf(stderr, "no ktqi kernels\n"); return 2; }
    if (!V1_ONLY) encodings();
    struct Case { const char* name; int line, L, ring, parts; };
    static const Case CASES[] = {
        { "mad L16", KTQI_LINE_MAD, 16, 1, 1 }, { "mad L20 c8p4", KTQI_LINE_MAD, 20, 8, 4 }, { "mad L24 c8p4", KTQI_LINE_MAD, 24, 8, 4 }, { "mad L18 c3p2", KTQI_LINE_MAD, 18, 3, 2 },
        { "mad L22 c8p4", KTQI_LINE_MAD, 22, 8, 4 }, { "pkb L22 c8p4", KTQI_LINE_PKB22, 0, 8, 4 },
        { "n8 K3 c8p4", KTQI_LINE_N8, 0, 8, 4 }, { "n8 K2 c8p4", KTQI_LINE_N8K2, 0, 8, 4 }, { "n8 K2.5 c8p4", KTQI_LINE_N8K25, 0, 8, 4 }, { "n8 K4", KTQI_LINE_N8K4, 0, 1, 1 },
        { "pkb L16", KTQI_LINE_PKB16, 0, 1, 1 }, { "pkb L16 masked", KTQI_LINE_PKB16M, 0, 1, 1 }, { "pkb pair c8p4", KTQI_LINE_PKB, 0, 8, 4 },
        { "pkb pair masked c8p4", KTQI_LINE_PKBM, 0, 8, 4 }, { "pkb L24 c8p4", KTQI_LINE_PKB24, 0, 8, 4 }, { "cub", KTQI_LINE_CUB, 0, 1, 1 },
    };
    std::vector<std::string> rs;
    for (size_t p = 0; p <= rates.size();) { size_t q = rates.find(',', p); if (q == std::string::npos) q = rates.size(); rs.push_back(rates.substr(p, q - p)); p = q + 1; }
    for (const Case& c : CASES) {
        if (!std::strstr(c.name, only.c_str()) || (V1_ONLY && (c.line != KTQI_LINE_MAD || c.L != 16))) continue;
        for (const std::string& r : c.line == KTQI_LINE_CUB ? std::vector<std::string>{ "7", "7.5", "8" } : rs)
            for (int shape = 0; shape < 2; ++shape) {
                Weight W;
                const int m = ktq2_rate_parse(r.c_str());
                const bool cub = c.line == KTQI_LINE_CUB, stacked = shape == 1;
                const int64_t N = stacked ? 128 * 2 * 20 : 128 * 28, K = stacked ? 2048 : 1024;   // 20 and 28 blocks: rings of 5 and 7 at p4, of uneven length at c3p2
                if (!make(W, ktqi_code_table(c.line), m, c.L, c.ring, c.parts, N, K, stacked, cub)) continue;   // a pair this tree has no kernel for
                if (!store(W)) { ++FAILS; std::printf("%s K %s: layout refused\n", c.name, r.c_str()); continue; }
                oracle(W);
                std::printf("%s K %s [%lld, %lld]%s: %s | %s\n", c.name, r.c_str(), (long long)N, (long long)K, stacked ? " stacked" : "", W.e.scheme, W.e.transform);
                const int first = (int)(rnd() % (unsigned)K);
                for (int T : { 1, 4, 16, 32, 128 }) check(W, "nt", "f16", T, first);
                if (!quick) check(W, "T2", "f16", 600, first);
                if (!cub) {
                    PIN(KTQI_PIN_MAD_GEMV_T, 8);
                    for (int T : { 1, 2, 4, 8 }) check(W, "GEMV", "a8g128", T, first);
                    PIN(KTQI_PIN_MAD_GEMV_T, 0);
                    PIN(KTQI_PIN_MAD_GEMV_OFF, 1);
                    for (int T : { 1, 8, 24 }) check(W, "nt", "a8g128", T, first);
                    PIN(KTQI_PIN_MAD_GEMV_OFF, 0);
                    PIN(KTQI_PIN_INT8_VERIFY, 1);
                    check(W, "verify8", "a8g128", 40, first);
                    PIN(KTQI_PIN_INT8_VERIFY, 0);
                    check(W, "A8 fused", "a8g128", 160, first);
                    PIN(KTQI_PIN_A8_FUSE_OFF, 1);
                    check(W, "A8 2-pass", "a8g128", 520, first);
                    PIN(KTQI_PIN_A8_FUSE_OFF, 0);
                }
                if (stacked && !cub) {
                    ALIAS = true;
                    PIN(KTQI_PIN_MAD_GEMV_T, 8);
                    for (int T : { 2, 8 }) check(W, "GEMV alias", "a8g128", T, first);
                    PIN(KTQI_PIN_MAD_GEMV_T, 0);
                    PIN(KTQI_PIN_INT8_VERIFY, 1);
                    check(W, "ver8 alias", "a8g128", 40, first);
                    PIN(KTQI_PIN_INT8_VERIFY, 0);
                    check(W, "A8 alias", "a8g128", 160, first);
                    check(W, "nt alias", "f16", 4, first);
                    ALIAS = false;
                }
                if (c.line == KTQI_LINE_MAD && c.L == 16 && !V1_ONLY) {   // the V2 kernels at V1's constants against V1's
                    Weight V = W;
                    std::snprintf(V.cb, sizeof V.cb, "%s l=16 c=1 q=1", ktqi_code_table(KTQI_LINE_MAD));
                    for (const char* act : { "f16", "a8g128" })
                        for (int T : { 1, 2, 5, 8, 16, 32, 100, 200, 600 }) {
                            const uint64_t s = RNG;
                            const auto a = launch(W, act, std::vector<int>((size_t)T, 0), RAD_BF16, true);
                            RNG = s;
                            const auto b = launch(V, act, std::vector<int>((size_t)T, 0), RAD_BF16, true);
                            ++RUNS;
                            if (a != b) { ++FAILS; std::printf("  V1 against V2 kernels: %s T %d differ  FAIL\n", act, T); }
                        }
                }
                drop(W);
            }
    }
    std::printf("%ld launches, %ld values checked, %ld failures\n%s\n", RUNS, VALUES, FAILS, FAILS ? "FAIL" : "PASS");
    return FAILS ? 1 : 0;
}
