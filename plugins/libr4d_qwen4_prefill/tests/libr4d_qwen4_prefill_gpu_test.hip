// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_qwen4_prefill_gpu_test.hip -- RDNA4 GPU correctness + microbenchmark tests for
 * libr4d_qwen4_prefill.so:
 *   1. attn_qsa_pair_ghq_h256_gqa8_bs4_i8 (TP1 n_head=16, TP2 n_head=8):
 *      - BQ=2 paired-row sparse QSA prefill (odd num_seqs=37, scrambled physical page IDs,
 *        partial tail pages tail=0..3, zero-context padded slot, strided gate view g_ld=512).
 *      - Split-KV decode fallback (num_seqs < 32).
 *   2. attn_qsa_quad_ghq_h256_gqa4_bs4_i8 (TP4 n_head=4, kv_heads=1):
 *      - BQ=4 quad-row sparse QSA prefill (non-multiple-of-4 num_seqs=37/38/39/64, 4-way divergent
 *        and re-syncing block tables, 4 distinct NaN-poisoned partial tail pages, zero-context slot).
 *      - Split-KV decode fallback (num_seqs < 32).
 *   3. Exact FP64 host reference verification of bf16 out, f32 q8_scale, and int8 FWHT128 q8.
 *   4. --bench mode: Qwen4-35B-A3B exact prefill shapes for TP1 (gqa=8), TP2 (gqa=8), TP4 (gqa=4).
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

namespace {

int FAILS = 0;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_f32_h(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_h(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32_h(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (float)h;
}

void fwht128_host(double* v) {
    for (int st = 1; st < 128; st <<= 1) {
        for (int i = 0; i < 128; i += 2 * st) {
            for (int j = 0; j < st; ++j) {
                const double a = v[i + j], b = v[i + j + st];
                v[i + j]      = a + b;
                v[i + j + st] = a - b;
            }
        }
    }
}

const RadKernelInfo* find_row(void* lib, const char* name) {
    const auto kc = reinterpret_cast<int (*)()>(dlsym(lib, "rad_kernel_count"));
    const auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(lib, "rad_kernel_at"));
    if (!kc || !ka) return nullptr;
    for (int i = 0; i < kc(); ++i) {
        const RadKernelInfo* k = ka(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

RadTensor make_t(void* data, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{};
    t.data  = data;
    t.dtype = dt;
    t.rank  = (uint32_t)sh.size();
    int idx = 0;
    for (int64_t s : sh) t.shape[idx++] = s;
    int64_t st = 1;
    for (int i = (int)t.rank - 1; i >= 0; --i) {
        t.stride[i] = st;
        st *= t.shape[i];
    }
    return t;
}

/* ============================================================================
 * Test 1 & 2: attn_qsa_pair_ghq (gqa=8) and attn_qsa_quad_ghq (gqa=4)
 * ============================================================================ */
void test_attn_qsa(const RadKernelInfo* k, int gqa, int num_seqs, int n_head, int n_pool_blocks,
                   int max_blocks, uint32_t seed, const char* tag, bool chain = false) {
    constexpr int HD   = 256;
    constexpr int BS   = 4;
    constexpr int ROWB = 2 * HD + 4;
    const int kv_heads = n_head / gqa;
    const float scale  = 1.0f / std::sqrt((float)HD);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint16_t> h_q((size_t)num_seqs * n_head * HD);
    for (auto& v : h_q) v = f32_to_bf16_rne(nd(rng));

    /* Strided [q|gate] buffer: each head row has pitch 512 (2*HD), gate starts at offset +HD. */
    const int g_ld = 2 * HD;
    std::vector<uint16_t> h_qg((size_t)num_seqs * n_head * g_ld);
    for (auto& v : h_qg) v = f32_to_bf16_rne(nd(rng));

    /* KV cache: [n_pool_blocks, kv_heads, BS, ROWB] */
    const size_t kv_bytes = (size_t)n_pool_blocks * kv_heads * BS * ROWB;
    std::vector<uint8_t> h_kv(kv_bytes, 0);
    for (int b = 0; b < n_pool_blocks; ++b) {
        for (int kh = 0; kh < kv_heads; ++kh) {
            for (int sl = 0; sl < BS; ++sl) {
                uint8_t* p = h_kv.data() + (((size_t)b * kv_heads + kh) * BS + sl) * ROWB;
                float kmax = 0.0f, vmax = 0.0f;
                float kf[HD], vf[HD];
                for (int d = 0; d < HD; ++d) {
                    kf[d] = nd(rng);
                    vf[d] = nd(rng);
                    kmax = std::max(kmax, std::fabs(kf[d]));
                    vmax = std::max(vmax, std::fabs(vf[d]));
                }
                const float ks = std::max(kmax / 127.0f, 1e-3f);
                const float vs = std::max(vmax / 127.0f, 1e-3f);
                const uint16_t ksh = f32_to_f16_h(ks);
                const uint16_t vsh = f32_to_f16_h(vs);
                const float ksf = f16_to_f32_h(ksh);
                const float vsf = f16_to_f32_h(vsh);
                for (int d = 0; d < HD; ++d) {
                    int ik = (int)std::lrint(std::clamp(kf[d] / ksf, -127.0f, 127.0f));
                    int iv = (int)std::lrint(std::clamp(vf[d] / vsf, -127.0f, 127.0f));
                    p[d]      = (uint8_t)(int8_t)ik;
                    p[HD + d] = (uint8_t)(int8_t)iv;
                }
                std::memcpy(p + 2 * HD,     &ksh, 2);
                std::memcpy(p + 2 * HD + 2, &vsh, 2);
            }
        }
    }

    /* Reserve the last 32 blocks as dedicated partial-tail pages so poisoning unused slots
     * tail..3 with NaN never touches any complete 4-token block read by another sequence. */
    const int n_full_pool = n_pool_blocks - 32;
    std::vector<int> perm(n_full_pool);
    for (int i = 0; i < n_full_pool; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int32_t> h_bt((size_t)num_seqs * max_blocks, 0);
    std::vector<int32_t> h_seq(num_seqs, 0);
    for (int s = 0; s < num_seqs; ++s) {
        if (num_seqs >= 4 && s == num_seqs - 2) {
            h_seq[s] = 0; /* padded zero-context slot */
            continue;
        }
        const int tail = s % 4;
        const int nb_full = std::min(max_blocks - 1, 6 + (s % 11));
        h_seq[s] = nb_full * 4 + tail;
        /* Pick ascending logical indices in perm[], including a wide 12-block divergent span
         * (with 4-way divergence for gqa=4 quads) followed by shared blocks to exercise re-sync. */
        int cur = 0;
        for (int i = 0; i < nb_full; ++i) {
            if (s >= 20 && i < 12) {
                h_bt[(size_t)s * max_blocks + i] = perm[(i * 4 + (s & 3)) % n_full_pool];
            } else {
                cur += 1 + ((i + (s / 4)) % 3 == 0 ? 1 : 0);
                if ((s & 1) && (i % 5 == 0)) cur += 1;
                if ((s & 2) && (i % 7 == 0)) cur += 1;
                h_bt[(size_t)s * max_blocks + i] = perm[(48 + cur) % n_full_pool];
            }
        }
        if (tail > 0) {
            /* Dedicated partial-tail page (distinct per tail length 1..3 and quad lane so
             * 4 distinct NaN-poisoned tail pages and shared tail pages are both exercised). */
            const int tb = n_full_pool + (tail - 1) * 8 + ((s >= 16 ? s : (s / 4)) % 8);
            h_bt[(size_t)s * max_blocks + nb_full] = tb;
            for (int kh = 0; kh < kv_heads; ++kh) {
                for (int sl = tail; sl < BS; ++sl) {
                    uint8_t* p = h_kv.data() + (((size_t)tb * kv_heads + kh) * BS + sl) * ROWB;
                    const uint16_t nan16 = 0x7FFFu;
                    std::memcpy(p + 2 * HD,     &nan16, 2);
                    std::memcpy(p + 2 * HD + 2, &nan16, 2);
                }
            }
        }
    }

    /* Device allocations */
    void *d_q = nullptr, *d_kv = nullptr, *d_bt = nullptr, *d_seq = nullptr;
    void *d_qg = nullptr, *d_out = nullptr, *d_q8 = nullptr, *d_q8s = nullptr, *d_scr = nullptr;
    hip_ok(hipMalloc(&d_q,   h_q.size() * 2),   "malloc q");
    hip_ok(hipMalloc(&d_kv,  h_kv.size()),      "malloc kv");
    hip_ok(hipMalloc(&d_bt,  h_bt.size() * 4),  "malloc bt");
    hip_ok(hipMalloc(&d_seq, h_seq.size() * 4), "malloc seq");
    hip_ok(hipMalloc(&d_qg,  h_qg.size() * 2),  "malloc qg");
    hip_ok(hipMalloc(&d_out, h_q.size() * 2),   "malloc out");
    hip_ok(hipMalloc(&d_q8,  h_q.size()),       "malloc q8");
    hip_ok(hipMalloc(&d_q8s, (size_t)num_seqs * n_head * 2 * 4), "malloc q8s");

    hip_ok(hipMemcpy(d_q,   h_q.data(),   h_q.size() * 2,   hipMemcpyHostToDevice), "cpy q");
    hip_ok(hipMemcpy(d_kv,  h_kv.data(),  h_kv.size(),      hipMemcpyHostToDevice), "cpy kv");
    hip_ok(hipMemcpy(d_bt,  h_bt.data(),  h_bt.size() * 4,  hipMemcpyHostToDevice), "cpy bt");
    hip_ok(hipMemcpy(d_seq, h_seq.data(), h_seq.size() * 4, hipMemcpyHostToDevice), "cpy seq");
    hip_ok(hipMemcpy(d_qg,  h_qg.data(),  h_qg.size() * 2,  hipMemcpyHostToDevice), "cpy qg");

    RadTensor ops[11]{};
    ops[0] = make_t(d_q,   RAD_BF16, { num_seqs, n_head, HD });
    ops[1] = make_t(d_kv,  RAD_U8,   { n_pool_blocks, kv_heads, BS, ROWB });
    ops[2] = make_t(d_bt,  RAD_I32,  { num_seqs, max_blocks });
    ops[3] = make_t(d_seq, RAD_I32,  { num_seqs });
    ops[7] = make_t(d_out, RAD_BF16, { num_seqs, n_head, HD });
    /* Gate strided view: offset +HD into d_qg, row pitch g_ld */
    ops[8].data      = (uint16_t*)d_qg + HD;
    ops[8].dtype     = RAD_BF16;
    ops[8].rank      = 2;
    ops[8].shape[0]  = (int64_t)num_seqs * n_head;
    ops[8].shape[1]  = HD;
    ops[8].stride[0] = g_ld;
    ops[8].stride[1] = 1;
    ops[9]  = make_t(d_q8,  RAD_I8,  { num_seqs * n_head, HD });
    ops[10] = make_t(d_q8s, RAD_F32, { num_seqs * n_head, 2 });

    RadParam ps[] = {
        RAD_INT("q_len", 1), RAD_INT("head_dim", HD), RAD_INT("gqa", gqa),
        RAD_INT("block_size", BS), RAD_INT("causal", 1), RAD_INT("window", 0),
        RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
        RAD_F64("scale", (double)scale), RAD_INT("max_ctx", max_blocks * BS),
        RAD_INT("n_head", n_head), RAD_INT("max_seqs", num_seqs),
        RAD_INT("group", 128), RAD_STR("act", "sigmoid"),
        RAD_INT("chain", chain ? 1 : 0),
    };
    RadArgs a{ ops, 11, ps, 15, nullptr, 0 };
    const int64_t need = k->scratch(&a);
    if (need > 0) {
        hip_ok(hipMalloc(&d_scr, (size_t)need), "malloc scr");
        a.scratch = d_scr;
        a.scratch_bytes = need;
    }

    const int rc = k->launch(&a, nullptr);
    hip_ok(hipDeviceSynchronize(), "sync attn");
    if (rc != RAD_OK) {
        std::fprintf(stderr, "FAIL [%s]: launch returned %d\n", tag, rc);
        ++FAILS;
        return;
    }

    std::vector<uint16_t> g_out(h_q.size());
    std::vector<int8_t>   g_q8(h_q.size());
    std::vector<float>    g_q8s((size_t)num_seqs * n_head * 2);
    hip_ok(hipMemcpy(g_out.data(), d_out, g_out.size() * 2, hipMemcpyDeviceToHost), "d2h out");
    hip_ok(hipMemcpy(g_q8.data(),  d_q8,  g_q8.size(),      hipMemcpyDeviceToHost), "d2h q8");
    hip_ok(hipMemcpy(g_q8s.data(), d_q8s, g_q8s.size() * 4, hipMemcpyDeviceToHost), "d2h q8s");

    /* Compare against exact FP64 host reference */
    double max_out_err = 0.0, max_sc_rel = 0.0, max_dq_err = 0.0;
    int bad_q8 = 0;
    for (int s = 0; s < num_seqs; ++s) {
        const int ctx = h_seq[s];
        for (int qh = 0; qh < n_head; ++qh) {
            const int kh = qh / gqa;
            const size_t job = (size_t)s * n_head + qh;
            double ref_o[HD]{};
            if (ctx > 0) {
                std::vector<double> scores(ctx, 0.0);
                double smax = -1e300;
                for (int t = 0; t < ctx; ++t) {
                    const int blk = h_bt[(size_t)s * max_blocks + (t >> 2)];
                    const int sl  = t & 3;
                    const uint8_t* p = h_kv.data() + (((size_t)blk * kv_heads + kh) * BS + sl) * ROWB;
                    uint16_t ksh; std::memcpy(&ksh, p + 2 * HD, 2);
                    const double ksf = f16_to_f32_h(ksh);
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) {
                        const double qv = bf16_to_f32_h(h_q[job * HD + d]);
                        const double kv = (double)(int8_t)p[d] * ksf;
                        dot += qv * kv;
                    }
                    scores[t] = dot * scale;
                    if (scores[t] > smax) smax = scores[t];
                }
                double lsum = 0.0;
                for (int t = 0; t < ctx; ++t) {
                    const double w = std::exp(scores[t] - smax);
                    lsum += w;
                    const int blk = h_bt[(size_t)s * max_blocks + (t >> 2)];
                    const int sl  = t & 3;
                    const uint8_t* p = h_kv.data() + (((size_t)blk * kv_heads + kh) * BS + sl) * ROWB;
                    uint16_t vsh; std::memcpy(&vsh, p + 2 * HD + 2, 2);
                    const double vsf = f16_to_f32_h(vsh);
                    for (int d = 0; d < HD; ++d)
                        ref_o[d] += w * ((double)(int8_t)p[HD + d] * vsf);
                }
                for (int d = 0; d < HD; ++d) ref_o[d] /= lsum;
            }
            /* Gate + bf16 out + FWHT128 + i8 quant */
            double gated[HD];
            for (int d = 0; d < HD; ++d) {
                const uint16_t ob = f32_to_bf16_rne((float)ref_o[d]);
                const uint16_t gb = h_qg[job * g_ld + HD + d];
                const uint16_t ab = f32_to_bf16_rne(1.0f / (1.0f + std::exp(-bf16_to_f32_h(gb))));
                const uint16_t go = f32_to_bf16_rne(bf16_to_f32_h(ab) * bf16_to_f32_h(ob));
                const double rv = bf16_to_f32_h(go);
                const double gv = bf16_to_f32_h(g_out[job * HD + d]);
                if (!std::isfinite(gv)) ++bad_q8;
                max_out_err = std::max(max_out_err, std::fabs(rv - gv));
                gated[d] = rv;
            }
            for (int grp = 0; grp < 2; ++grp) {
                double fv[128];
                for (int d = 0; d < 128; ++d) fv[d] = gated[grp * 128 + d];
                fwht128_host(fv);
                double amax = 0.0;
                for (int d = 0; d < 128; ++d) amax = std::max(amax, std::fabs(fv[d]));
                const double sc = amax > 0.0 ? amax / 127.0 : 1.0;
                const double gsc = (double)g_q8s[job * 2 + grp];
                if (!std::isfinite(gsc)) ++bad_q8;
                max_sc_rel = std::max(max_sc_rel, std::fabs(gsc - sc) / std::max(sc, 1e-6));
                for (int d = 0; d < 128; ++d) {
                    const double dq = (double)g_q8[job * HD + grp * 128 + d] * gsc;
                    const double err = std::fabs(dq - fv[d]);
                    max_dq_err = std::max(max_dq_err, err);
                    if (err > std::max(0.08, 3.0 * sc)) ++bad_q8;
                }
            }
        }
    }

    std::printf("[%s] seqs=%d heads=%d max_out_err=%.5f max_sc_rel=%.5f max_dq_err=%.5f bad_q8=%d\n",
                tag, num_seqs, n_head, max_out_err, max_sc_rel, max_dq_err, bad_q8);
    if (max_out_err > 1e-2 || max_sc_rel > 2e-2 || bad_q8 > 0) {
        std::fprintf(stderr, "FAIL [%s]: error exceeded tolerance\n", tag);
        ++FAILS;
    }

    (void)hipFree(d_q); (void)hipFree(d_kv); (void)hipFree(d_bt); (void)hipFree(d_seq);
    (void)hipFree(d_qg); (void)hipFree(d_out); (void)hipFree(d_q8); (void)hipFree(d_q8s);
    if (d_scr) (void)hipFree(d_scr);
}

/* ============================================================================
 * Microbenchmarks (--bench)
 * ============================================================================ */
void bench_qsa_cfg(hipEvent_t e0, hipEvent_t e1, const RadKernelInfo* ka,
                   int gqa, int n_head, const char* label) {
    constexpr int HD = 256, BS = 4, ROWB = 516;
    const int kv_heads = n_head / gqa;
    for (int num_seqs : { 1, 2048, 8192 }) {
        const int max_blocks = 513;
        const int n_pool = 4096;
        std::vector<int32_t> h_bt((size_t)num_seqs * max_blocks);
        std::vector<int32_t> h_seq(num_seqs, 2048);
        /* Realistic QSA block lists: consecutive tokens share ~80% of 512 selected pages
         * with intermittent 12-block divergent spans. */
        for (int s = 0; s < num_seqs; ++s) {
            const int base = (s / 8) * 4;
            for (int b = 0; b < 512; ++b) {
                const bool div = (b >= 64 && b < 76) || (b % 6 == 0);
                h_bt[(size_t)s * max_blocks + b] = (base + b * 3 + (div ? (s & 3) : 0)) % n_pool;
            }
        }
        void *dq=0, *dkv=0, *dbt=0, *dseq=0, *dqg=0, *dout=0, *dq8=0, *dq8s=0, *dscr=0;
        hip_ok(hipMalloc(&dq,   (size_t)num_seqs * n_head * HD * 2), "bq");
        hip_ok(hipMalloc(&dkv,  (size_t)n_pool * kv_heads * BS * ROWB), "bkv");
        hip_ok(hipMalloc(&dbt,  h_bt.size() * 4), "bbt");
        hip_ok(hipMalloc(&dseq, h_seq.size() * 4), "bseq");
        hip_ok(hipMalloc(&dqg,  (size_t)num_seqs * n_head * 2 * HD * 2), "bqg");
        hip_ok(hipMalloc(&dout, (size_t)num_seqs * n_head * HD * 2), "bout");
        hip_ok(hipMalloc(&dq8,  (size_t)num_seqs * n_head * HD), "bq8");
        hip_ok(hipMalloc(&dq8s, (size_t)num_seqs * n_head * 2 * 4), "bq8s");
        hip_ok(hipMemset(dq, 0, (size_t)num_seqs * n_head * HD * 2), "z1");
        hip_ok(hipMemset(dkv, 0, (size_t)n_pool * kv_heads * BS * ROWB), "z2");
        hip_ok(hipMemcpy(dbt, h_bt.data(), h_bt.size() * 4, hipMemcpyHostToDevice), "cp1");
        hip_ok(hipMemcpy(dseq, h_seq.data(), h_seq.size() * 4, hipMemcpyHostToDevice), "cp2");

        RadTensor ops[11]{};
        ops[0] = make_t(dq,   RAD_BF16, { num_seqs, n_head, HD });
        ops[1] = make_t(dkv,  RAD_U8,   { n_pool, kv_heads, BS, ROWB });
        ops[2] = make_t(dbt,  RAD_I32,  { num_seqs, max_blocks });
        ops[3] = make_t(dseq, RAD_I32,  { num_seqs });
        ops[7] = make_t(dout, RAD_BF16, { num_seqs, n_head, HD });
        ops[8].data = (uint16_t*)dqg + HD; ops[8].dtype = RAD_BF16; ops[8].rank = 2;
        ops[8].shape[0] = (int64_t)num_seqs * n_head; ops[8].shape[1] = HD;
        ops[8].stride[0] = 2 * HD; ops[8].stride[1] = 1;
        ops[9]  = make_t(dq8,  RAD_I8,  { num_seqs * n_head, HD });
        ops[10] = make_t(dq8s, RAD_F32, { num_seqs * n_head, 2 });
        RadParam ps[] = {
            RAD_INT("q_len", 1), RAD_INT("head_dim", HD), RAD_INT("gqa", gqa),
            RAD_INT("block_size", BS), RAD_INT("causal", 1), RAD_INT("window", 0),
            RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", "i8"),
            RAD_F64("scale", 1.0 / 16.0), RAD_INT("max_ctx", 2048),
            RAD_INT("n_head", n_head), RAD_INT("max_seqs", num_seqs),
            RAD_INT("group", 128), RAD_STR("act", "sigmoid"),
        };
        RadArgs a{ ops, 11, ps, 14, nullptr, 0 };
        const int64_t need = ka->scratch(&a);
        if (need > 0) { hip_ok(hipMalloc(&dscr, (size_t)need), "bscr"); a.scratch = dscr; a.scratch_bytes = need; }
        for (int i = 0; i < 3; ++i) ka->launch(&a, nullptr);
        hip_ok(hipDeviceSynchronize(), "warm");
        const int iters = (num_seqs >= 2048) ? 10 : 50;
        hip_ok(hipEventRecord(e0), "r0");
        for (int i = 0; i < iters; ++i) ka->launch(&a, nullptr);
        hip_ok(hipEventRecord(e1), "r1");
        hip_ok(hipEventSynchronize(e1), "s1");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, e0, e1), "et");
        std::printf("[BENCH %s] num_seqs=%d n_head=%d gqa=%d ctx=2048: %.1f us/call\n",
                    label, num_seqs, n_head, gqa, (ms * 1000.0f) / iters);
        (void)hipFree(dq); (void)hipFree(dkv); (void)hipFree(dbt); (void)hipFree(dseq);
        (void)hipFree(dqg); (void)hipFree(dout); (void)hipFree(dq8); (void)hipFree(dq8s);
        if (dscr) (void)hipFree(dscr);
    }
}

void bench_all(const RadKernelInfo* k8, const RadKernelInfo* k4) {
    hipEvent_t e0, e1;
    hip_ok(hipEventCreate(&e0), "ev0");
    hip_ok(hipEventCreate(&e1), "ev1");
    bench_qsa_cfg(e0, e1, k8, 8, 16, "attn_qsa_pair_tp1");
    bench_qsa_cfg(e0, e1, k8, 8,  8, "attn_qsa_pair_tp2");
    bench_qsa_cfg(e0, e1, k4, 4,  4, "attn_qsa_quad_tp4");
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s libr4d_qwen4_prefill.so [--bench]\n", argv[0]);
        return 2;
    }
    const bool do_bench = (argc >= 3 && std::strcmp(argv[2], "--bench") == 0);
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen(%s): %s\n", argv[1], dlerror());
        return 2;
    }
    const RadKernelInfo* k8 = find_row(lib, "attn_qsa_pair_ghq_h256_gqa8_bs4_i8");
    const RadKernelInfo* k4 = find_row(lib, "attn_qsa_quad_ghq_h256_gqa4_bs4_i8");
    if (!k8 || !k4) {
        std::fprintf(stderr, "missing expected kernel row(s) in %s\n", argv[1]);
        return 2;
    }

    test_attn_qsa(k8, 8, 37, 16, 160, 24, 101u, "attn_pair_tp1_odd37");
    test_attn_qsa(k8, 8, 37, 16, 160, 24, 101u, "attn_pair_tp1_odd37_chain", true);
    test_attn_qsa(k8, 8, 34, 8,  160, 24, 202u, "attn_pair_tp2_34");
    test_attn_qsa(k8, 8, 5,  16, 160, 24, 303u, "attn_split_tp1_5");
    test_attn_qsa(k8, 8, 3,  8,  160, 24, 404u, "attn_split_tp2_3");

    test_attn_qsa(k4, 4, 37, 4,  160, 24, 505u, "attn_quad_tp4_37_rem1");
    test_attn_qsa(k4, 4, 37, 4,  160, 24, 505u, "attn_quad_tp4_37_rem1_chain", true);
    test_attn_qsa(k4, 4, 38, 4,  160, 24, 606u, "attn_quad_tp4_38_rem2");
    test_attn_qsa(k4, 4, 39, 4,  160, 24, 707u, "attn_quad_tp4_39_rem3");
    test_attn_qsa(k4, 4, 64, 4,  160, 24, 808u, "attn_quad_tp4_64");
    test_attn_qsa(k4, 4, 5,  4,  160, 24, 909u, "attn_split_tp4_5");
    test_attn_qsa(k4, 4, 1,  4,  160, 24, 950u, "attn_split_tp4_1");

    if (do_bench) bench_all(k8, k4);

    dlclose(lib);
    if (FAILS) {
        std::fprintf(stderr, "%d GPU test(s) failed\n", FAILS);
        return 1;
    }
    std::printf("ALL libr4d_qwen4_prefill_gpu_test CHECKS PASSED\n");
    return 0;
}
