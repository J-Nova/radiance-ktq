// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* libr4d_nemochonk_engram_gpu_test.hip -- standalone RDNA 4 (gfx1201) GPU parity & chain test
 * for nemo_engram_l1_graft_bf16 in libr4d_nemochonk.so (ABI 52).
 *
 * Usage: libr4d_nemochonk_engram_gpu_test /path/to/libr4d_nemochonk.so
 *
 * Verifies exact CPU FP32 reference parity (matching nano95b_model.py Layer1EngramGraftV1) and
 * chain=0 vs chain=1 bit-exactness across:
 *   - Nano-95B shape (d_model=3072, d_engram=6144, streams=3): BOTH BF16 and Q8_0 g128 adapters
 *   - Flash-422B shape (d_model=5632, d_engram=6144, streams=3): Q8_0 g128 adapter
 *   - Row counts M in {1, 4, 5, 16, 64, 128, 513} (GEMV, WMMA-small, WMMA-tiled, >kChunkM)
 *   - valid=0, alpha=0.0, and sparse-gate tau cutoff (g_tilde <= 0) bit-exact no-op on S */
#include <hip/hip_runtime.h>
#include <rad_abi.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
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

uint64_t g_rng = 0x517CC1B727220A95ull;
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

float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
        HIPCHECK(hipMemset(ptr, 0, std::max<size_t>(n, 1) * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void copy_from(const std::vector<T>& h) {
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

RadTensor mk_t(void* p, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor t{};
    t.data  = p;
    t.dtype = dt;
    t.rank  = (uint32_t)sh.size();
    int64_t s = 1;
    int idx = (int)sh.size() - 1;
    for (auto it = sh.end(); it != sh.begin(); ) {
        --it;
        t.shape[idx]  = *it;
        t.stride[idx] = s;
        s *= *it;
        --idx;
    }
    return t;
}

void append_le64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t)((x >> (8 * i)) & 0xFFu));
}

struct AdapterFixture {
    std::string path;
    int64_t d_engram = 6144;
    int64_t d_model  = 3072;
    int64_t streams  = 3;
    bool    is_q8    = false;
    float   tau      = 0.4f;
    float   gate_bias = 0.25f;
    float   gamma     = 0.45f;

    std::vector<float>    norm_e, norm_h, norm_k;
    std::vector<float>    wres_r, wres_w;
    /* Effective dequantized BF16-precision weights [d_model, d_engram] for CPU reference. */
    std::vector<uint16_t> w_val_bf16, w_key_bf16;
    std::vector<int8_t>   w_val_q, w_key_q;
    std::vector<uint16_t> w_val_s, w_key_s;

    AdapterFixture(const std::string& dir, const std::string& name,
                   int64_t dm, int64_t de, int64_t st, bool q8, float tau_v, float gb_v)
        : d_engram(de), d_model(dm), streams(st), is_q8(q8), tau(tau_v), gate_bias(gb_v) {
        path = dir + "/" + name;
        norm_e.resize((size_t)de);
        norm_h.resize((size_t)dm);
        norm_k.resize((size_t)dm);
        wres_r.resize((size_t)st);
        wres_w.resize((size_t)st);
        for (auto& x : norm_e) x = rndf(0.6f, 1.4f);
        for (auto& x : norm_h) x = rndf(0.6f, 1.4f);
        for (auto& x : norm_k) x = rndf(0.6f, 1.4f);
        for (int s = 0; s < st; ++s) {
            wres_r[(size_t)s] = rndf(-0.6f, 0.6f);
            wres_w[(size_t)s] = rndf(-0.4f, 0.8f);
        }

        const size_t mn = (size_t)dm * (size_t)de;
        const size_t ng = (size_t)(de / 128);
        w_val_bf16.resize(mn);
        w_key_bf16.resize(mn);

        auto gen_q8 = [&](std::vector<int8_t>& q, std::vector<uint16_t>& sc,
                          std::vector<uint16_t>& ref_bf) {
            q.resize(mn);
            sc.resize((size_t)dm * ng);
            for (int64_t n = 0; n < dm; ++n) {
                for (size_t g = 0; g < ng; ++g) {
                    /* Match BF16 fixture weight scale [-0.08, +0.08] (127 * 0.00063 ~= 0.08). */
                    const uint16_t s_bf = f2bf(rndf(0.00015f, 0.00063f));
                    sc[(size_t)n * ng + g] = s_bf;
                    const float sf = bf2f(s_bf);
                    for (int k = 0; k < 128; ++k) {
                        const int8_t qv = (int8_t)((int)(rnd() % 255u) - 127);
                        const size_t idx = (size_t)n * (size_t)de + g * 128u + (size_t)k;
                        q[idx] = qv;
                        ref_bf[idx] = f2bf((float)qv * sf);
                    }
                }
            }
        };

        if (q8) {
            gen_q8(w_val_q, w_val_s, w_val_bf16);
            gen_q8(w_key_q, w_key_s, w_key_bf16);
        } else {
            for (size_t i = 0; i < mn; ++i) {
                w_val_bf16[i] = f2bf(rndf(-0.08f, 0.08f));
                w_key_bf16[i] = f2bf(rndf(-0.08f, 0.08f));
            }
        }

        /* Serialize safetensors matching canonical block0_post.engram_graft schema. */
        uint64_t off = 0;
        auto rng = [&](uint64_t sz) {
            const uint64_t a = off;
            off += sz;
            return "[" + std::to_string(a) + "," + std::to_string(off) + "]";
        };
        const std::string p = "block0_post.engram_graft.";
        char tau_buf[32];
        std::snprintf(tau_buf, sizeof tau_buf, "%.6f", (double)tau);

        std::string hdr = "{\"__metadata__\":{\"calibrated_tau\":\"" + std::string(tau_buf) +
                          "\",\"weight_quant\":\"" + (q8 ? "q8_0_g128" : "bf16") + "\"},";
        hdr += "\"" + p + "norm_e.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(de) +
               "],\"data_offsets\":" + rng((uint64_t)de * 4ull) + "},";
        hdr += "\"" + p + "norm_h.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(dm) +
               "],\"data_offsets\":" + rng((uint64_t)dm * 4ull) + "},";
        hdr += "\"" + p + "norm_k.weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(dm) +
               "],\"data_offsets\":" + rng((uint64_t)dm * 4ull) + "},";
        if (q8) {
            hdr += "\"" + p + "w_val.weight\":{\"dtype\":\"I8\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(de) + "],\"data_offsets\":" + rng((uint64_t)mn) + "},";
            hdr += "\"" + p + "w_val.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(ng) + "],\"data_offsets\":" + rng((uint64_t)dm * ng * 2ull) + "},";
            hdr += "\"" + p + "w_key.weight\":{\"dtype\":\"I8\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(de) + "],\"data_offsets\":" + rng((uint64_t)mn) + "},";
            hdr += "\"" + p + "w_key.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(ng) + "],\"data_offsets\":" + rng((uint64_t)dm * ng * 2ull) + "},";
        } else {
            hdr += "\"" + p + "w_val.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(de) + "],\"data_offsets\":" + rng((uint64_t)mn * 2ull) + "},";
            hdr += "\"" + p + "w_key.weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(dm) +
                   "," + std::to_string(de) + "],\"data_offsets\":" + rng((uint64_t)mn * 2ull) + "},";
        }
        hdr += "\"" + p + "wres_read_logit\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(st) +
               "],\"data_offsets\":" + rng((uint64_t)st * 4ull) + "},";
        hdr += "\"" + p + "wres_write_logit\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(st) +
               "],\"data_offsets\":" + rng((uint64_t)st * 4ull) + "},";
        hdr += "\"" + p + "gate_bias\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":" + rng(4) + "},";
        hdr += "\"" + p + "gamma\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":" + rng(4) + "}}";

        std::vector<uint8_t> bin;
        bin.reserve(8 + hdr.size() + (size_t)off);
        append_le64(bin, (uint64_t)hdr.size());
        bin.insert(bin.end(), hdr.begin(), hdr.end());
        auto push_bytes = [&](const void* src, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(src);
            bin.insert(bin.end(), b, b + n);
        };
        push_bytes(norm_e.data(), norm_e.size() * 4u);
        push_bytes(norm_h.data(), norm_h.size() * 4u);
        push_bytes(norm_k.data(), norm_k.size() * 4u);
        if (q8) {
            push_bytes(w_val_q.data(), w_val_q.size());
            push_bytes(w_val_s.data(), w_val_s.size() * 2u);
            push_bytes(w_key_q.data(), w_key_q.size());
            push_bytes(w_key_s.data(), w_key_s.size() * 2u);
        } else {
            push_bytes(w_val_bf16.data(), w_val_bf16.size() * 2u);
            push_bytes(w_key_bf16.data(), w_key_bf16.size() * 2u);
        }
        push_bytes(wres_r.data(), wres_r.size() * 4u);
        push_bytes(wres_w.data(), wres_w.size() * 4u);
        push_bytes(&gate_bias, 4u);
        push_bytes(&gamma, 4u);

        FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr, "open adapter fixture for write");
        if (f) {
            check(std::fwrite(bin.data(), 1, bin.size(), f) == bin.size(), "write adapter fixture");
            std::fclose(f);
        }
    }

    ~AdapterFixture() { std::remove(path.c_str()); }

    /* Exact CPU FP32 reference matching nano95b_model.py Layer1EngramGraftV1::forward. */
    void cpu_ref(std::vector<uint16_t>& S, const std::vector<uint16_t>& e_in,
                 const std::vector<uint8_t>& valid, int M, float alpha, float eps) const {
        if (alpha == 0.0f) return;
        const int64_t dm = d_model;
        const int64_t de = d_engram;
        const int64_t st = streams;

        /* Precompute softmax(wres_read_logit) and bf16(2 * sigmoid(wres_write_logit)). */
        std::vector<float> rw((size_t)st), ww((size_t)st);
        float rmax = wres_r[0];
        for (int s = 1; s < st; ++s) rmax = std::max(rmax, wres_r[(size_t)s]);
        float rsum = 0.0f;
        for (int s = 0; s < st; ++s) {
            rw[(size_t)s] = std::exp(wres_r[(size_t)s] - rmax);
            rsum += rw[(size_t)s];
        }
        for (int s = 0; s < st; ++s) {
            rw[(size_t)s] /= rsum;
            ww[(size_t)s] = bf2f(f2bf(2.0f * sigmoidf_(wres_w[(size_t)s])));
        }

        const float inv_sqrt_d = 1.0f / std::sqrt((float)dm);
        std::vector<uint16_t> e_n((size_t)de);
        std::vector<uint16_t> v_bf((size_t)dm), k_bf((size_t)dm);
        std::vector<float>    h_in((size_t)dm);

        for (int m = 0; m < M; ++m) {
            if (valid[(size_t)m] == 0u) continue;
            const uint16_t* er = e_in.data() + (size_t)m * (size_t)de;
            double ss_e = 0.0;
            for (int64_t c = 0; c < de; ++c) {
                const float x = bf2f(er[c]);
                ss_e += (double)x * (double)x;
            }
            const float inv_e = 1.0f / std::sqrt((float)(ss_e / (double)de) + eps);
            for (int64_t c = 0; c < de; ++c) {
                e_n[(size_t)c] = f2bf(bf2f(er[c]) * inv_e * norm_e[(size_t)c]);
            }

            /* v = e_n @ W_val^T, k = e_n @ W_key^T */
            const size_t ng = (size_t)(de / 128);
            for (int64_t n = 0; n < dm; ++n) {
                float av = 0.0f, ak = 0.0f;
                if (is_q8) {
                    const int8_t* wvq = w_val_q.data() + (size_t)n * (size_t)de;
                    const int8_t* wkq = w_key_q.data() + (size_t)n * (size_t)de;
                    const uint16_t* wvs = w_val_s.data() + (size_t)n * ng;
                    const uint16_t* wks = w_key_s.data() + (size_t)n * ng;
                    for (size_t g = 0; g < ng; ++g) {
                        const float sv = bf2f(wvs[g]);
                        const float sk = bf2f(wks[g]);
                        const size_t base = g * 128u;
                        for (size_t j = 0; j < 128u; ++j) {
                            const float en = bf2f(e_n[base + j]);
                            av += en * ((float)wvq[base + j] * sv);
                            ak += en * ((float)wkq[base + j] * sk);
                        }
                    }
                } else {
                    const uint16_t* wvr = w_val_bf16.data() + (size_t)n * (size_t)de;
                    const uint16_t* wkr = w_key_bf16.data() + (size_t)n * (size_t)de;
                    for (int64_t c = 0; c < de; ++c) {
                        const float en = bf2f(e_n[(size_t)c]);
                        av += en * bf2f(wvr[c]);
                        ak += en * bf2f(wkr[c]);
                    }
                }
                v_bf[(size_t)n] = f2bf(av);
                k_bf[(size_t)n] = f2bf(ak);
            }

            uint16_t* sr = S.data() + (size_t)m * (size_t)(st * dm);
            double ss_h = 0.0, ss_k = 0.0;
            for (int64_t c = 0; c < dm; ++c) {
                float hacc = 0.0f;
                for (int s = 0; s < st; ++s) hacc += rw[(size_t)s] * bf2f(sr[(size_t)s * (size_t)dm + (size_t)c]);
                const float hb = bf2f(f2bf(hacc));
                h_in[(size_t)c] = hb;
                ss_h += (double)hb * (double)hb;
                const float kf = bf2f(k_bf[(size_t)c]);
                ss_k += (double)kf * (double)kf;
            }
            const float inv_h = 1.0f / std::sqrt((float)(ss_h / (double)dm) + eps);
            const float inv_k = 1.0f / std::sqrt((float)(ss_k / (double)dm) + eps);

            double dot = 0.0;
            for (int64_t c = 0; c < dm; ++c) {
                const float hn = h_in[(size_t)c] * inv_h * norm_h[(size_t)c];
                const float kn = bf2f(k_bf[(size_t)c]) * inv_k * norm_k[(size_t)c];
                dot += (double)hn * (double)kn;
            }
            const float z = (float)dot * inv_sqrt_d + gate_bias;
            const float gt = std::max(sigmoidf_(z) - tau, 0.0f);
            if (gt <= 0.0f) continue;

            const float sc = bf2f(f2bf(alpha * gamma * gt));
            for (int64_t c = 0; c < dm; ++c) {
                const float u = bf2f(f2bf(sc * bf2f(v_bf[(size_t)c])));
                for (int s = 0; s < st; ++s) {
                    const size_t idx = (size_t)s * (size_t)dm + (size_t)c;
                    const float upd = bf2f(f2bf(ww[(size_t)s] * u));
                    sr[idx] = f2bf(bf2f(sr[idx]) + upd);
                }
            }
        }
    }
};

void run_case(const RadKernelInfo* ki, const AdapterFixture& fx, const char* tag,
              const std::vector<int>& ms, float alpha, bool force_gate_zero = false) {
    const int64_t dm = fx.d_model;
    const int64_t de = fx.d_engram;
    const int64_t st = fx.streams;
    const float eps  = 1e-5f;

    RadParam init_ps[] = {
        RAD_INT("M", 513),
        RAD_INT("d_engram", de),
        RAD_INT("d_model", dm),
        RAD_INT("streams", st),
        RAD_F64("alpha", (double)alpha),
        RAD_F64("eps", (double)eps),
        RAD_STR("adapter", fx.path.c_str()),
        RAD_STR("dtype", "bf16"),
    };
    void* inst = nullptr;
    check(ki->init(init_ps, 8, 0, 1, &inst) == RAD_OK && inst != nullptr,
          "nemo_engram_l1_graft init");
    if (!inst) return;

    for (int M : ms) {
        std::vector<uint16_t> h_S((size_t)M * (size_t)(st * dm));
        std::vector<uint16_t> h_e((size_t)M * (size_t)de);
        std::vector<uint8_t>  h_v((size_t)M, 1u);
        for (auto& x : h_S) x = f2bf(rndf(-1.5f, 1.5f));
        for (auto& x : h_e) x = f2bf(rndf(-1.0f, 1.0f));
        if (M >= 2) h_v[0] = 0u; /* verify valid=0 bit-exact preservation */
        if (M >= 5) h_v[M - 1] = 0u;

        std::vector<uint16_t> ref_S = h_S;
        /* Only run full CPU matmul ref for M <= 16 and spot-check first/last 4 rows for large M. */
        const bool full_ref = (M <= 16);
        if (full_ref || force_gate_zero || alpha == 0.0f) {
            fx.cpu_ref(ref_S, h_e, h_v, M, alpha, eps);
        }

        DevBuf<uint16_t> d_S0(h_S), d_S1(h_S), d_e(h_e);
        DevBuf<uint8_t>  d_v(h_v);

        RadTensor probe_ts[] = {
            mk_t(d_S0.ptr, RAD_BF16, { M, st * dm }),
            mk_t(d_e.ptr,  RAD_BF16, { M, de }),
            mk_t(d_v.ptr,  RAD_U8,   { M }),
        };
        RadParam ps0[] = {
            RAD_INT("M", M), RAD_INT("d_engram", de), RAD_INT("d_model", dm),
            RAD_INT("streams", st), RAD_F64("alpha", (double)alpha), RAD_F64("eps", (double)eps),
            RAD_STR("adapter", fx.path.c_str()), RAD_STR("dtype", "bf16"), RAD_INT("chain", 0),
        };
        RadArgs a_scr{ probe_ts, 3, ps0, 9, nullptr, 0 };
        a_scr.instance = inst;
        const int64_t scr_bytes = ki->scratch(&a_scr);
        check(scr_bytes > 0, "nemo_engram_l1_graft scratch > 0");
        DevBuf<uint8_t> d_scr((size_t)scr_bytes);

        for (int ch = 0; ch < 2; ++ch) {
            RadTensor ts[] = {
                mk_t(ch ? d_S1.ptr : d_S0.ptr, RAD_BF16, { M, st * dm }),
                mk_t(d_e.ptr, RAD_BF16, { M, de }),
                mk_t(d_v.ptr, RAD_U8,   { M }),
            };
            RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("d_engram", de), RAD_INT("d_model", dm),
                RAD_INT("streams", st), RAD_F64("alpha", (double)alpha), RAD_F64("eps", (double)eps),
                RAD_STR("adapter", fx.path.c_str()), RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
            };
            RadArgs args{ ts, 3, ps, 9, d_scr.ptr, scr_bytes };
            args.instance = inst;
            check(ki->launch(&args, nullptr) == RAD_OK, "nemo_engram_l1_graft launch");
        }
        HIPCHECK(hipDeviceSynchronize());

        auto got0 = d_S0.to_host();
        auto got1 = d_S1.to_host();
        const bool chain_eq = (got0 == got1);
        check(chain_eq, "nemo_engram_l1_graft chain=0 == chain=1");

        /* Every invalid row (valid == 0) must be bit-identical to original h_S. */
        bool inv_exact = true;
        for (int m = 0; m < M; ++m) {
            if (h_v[(size_t)m] != 0u) continue;
            const size_t base = (size_t)m * (size_t)(st * dm);
            if (std::memcmp(got0.data() + base, h_S.data() + base, (size_t)(st * dm) * 2u) != 0)
                inv_exact = false;
        }
        check(inv_exact, "nemo_engram_l1_graft valid=0 bit-exact no-op");

        auto bf16_tol = [](float ref_v) -> float {
            const float a = std::fabs(ref_v);
            /* BF16 WMMA (6144-K accumulation after BF16 weight dequant) vs FP32 CPU ref:
             * allow <= 0.032 (~2 BF16 ULPs at |S|=2) or 3 BF16 ULPs at larger magnitudes. */
            return std::max(3.2e-2f, a * (3.0f / 128.0f));
        };
        float max_diff = 0.0f;
        bool parity_ok = true;
        if (alpha == 0.0f || force_gate_zero) {
            check(got0 == h_S, "nemo_engram_l1_graft zero-update bit-exact no-op");
        } else if (full_ref) {
            for (size_t i = 0; i < got0.size(); ++i) {
                const float r = bf2f(ref_S[i]);
                const float d = std::fabs(bf2f(got0[i]) - r);
                max_diff = std::max(max_diff, d);
                if (d > bf16_tol(r)) parity_ok = false;
            }
            check(parity_ok, "nemo_engram_l1_graft CPU reference parity");
        } else {
            /* Spot-check rows {1, M-2} via CPU reference to keep large-M test under 2 seconds. */
            const int spot[2] = { 1, M - 2 };
            for (int r : spot) {
                std::vector<uint16_t> s1(h_S.begin() + (size_t)r * (size_t)(st * dm),
                                         h_S.begin() + (size_t)(r + 1) * (size_t)(st * dm));
                std::vector<uint16_t> e1(h_e.begin() + (size_t)r * (size_t)de,
                                         h_e.begin() + (size_t)(r + 1) * (size_t)de);
                std::vector<uint8_t>  v1 = { h_v[(size_t)r] };
                fx.cpu_ref(s1, e1, v1, 1, alpha, eps);
                for (size_t c = 0; c < (size_t)(st * dm); ++c) {
                    const float rv = bf2f(s1[c]);
                    const float d = std::fabs(bf2f(got0[(size_t)r * (size_t)(st * dm) + c]) - rv);
                    max_diff = std::max(max_diff, d);
                    if (d > bf16_tol(rv)) parity_ok = false;
                }
            }
            check(parity_ok, "nemo_engram_l1_graft large-M spot CPU parity");
        }
        std::printf("  ok %-22s M=%-3d max_diff=%.6f chain_exact=%d inv_exact=%d\n",
                    tag, M, max_diff, (int)chain_eq, (int)inv_exact);
    }

    ki->fini(inst);
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_nemochonk.so\n", argv[0]);
        return 2;
    }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen(%s): %s\n", argv[1], dlerror());
        return 2;
    }
    const auto kc = reinterpret_cast<int (*)()>(dlsym(h, "rad_kernel_count"));
    const auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
    if (!kc || !ka) {
        std::fprintf(stderr, "missing rad_kernel_count/at in %s\n", argv[1]);
        dlclose(h);
        return 2;
    }
    const RadKernelInfo* ki = nullptr;
    for (int i = 0; i < kc(); ++i) {
        const RadKernelInfo* k = ka(i);
        if (k && k->name && std::strcmp(k->name, "nemo_engram_l1_graft_bf16") == 0) {
            ki = k;
            break;
        }
    }
    check(ki != nullptr, "find nemo_engram_l1_graft_bf16");
    if (!ki) { dlclose(h); return 1; }

    char tmpl[] = "/tmp/r4d_nemo_engram_gpu_XXXXXX";
    char* tmpdir = ::mkdtemp(tmpl);
    check(tmpdir != nullptr, "mkdtemp");
    if (!tmpdir) { dlclose(h); return 1; }
    const std::string dir(tmpdir);

    std::printf("libr4d_nemochonk_engram_gpu_test:\n");
    {
        /* 1. Nano-95B BF16 adapter across GEMV, WMMA-small, WMMA-tiled, and >kChunkM (513). */
        AdapterFixture fx_nano_bf16(dir, "nano_bf16.safetensors", 3072, 6144, 3, false, 0.35f, 0.25f);
        run_case(ki, fx_nano_bf16, "nano-3072-bf16", { 1, 4, 5, 16, 64, 128, 513 }, 1.0f);
        run_case(ki, fx_nano_bf16, "nano-3072-alpha0", { 4 }, 0.0f);

        /* 2. Nano-95B Q8_0 g128 adapter across full M sweep. */
        AdapterFixture fx_nano_q8(dir, "nano_q8.safetensors", 3072, 6144, 3, true, 0.35f, 0.25f);
        run_case(ki, fx_nano_q8, "nano-3072-q8g128", { 1, 4, 5, 16, 64, 128, 513 }, 1.0f);

        /* 3. Sparse-gate tau cutoff (tau=0.9999 -> g_tilde == 0 -> bit-exact no-op on S). */
        AdapterFixture fx_tau_off(dir, "nano_tau_off.safetensors", 3072, 6144, 3, true, 0.9999f, -6.0f);
        run_case(ki, fx_tau_off, "nano-tau-cutoff", { 1, 16 }, 1.0f, true);

        /* 4. Flash-422B Q8_0 g128 adapter (d_model=5632, streams=3). */
        AdapterFixture fx_flash_q8(dir, "flash_q8.safetensors", 5632, 6144, 3, true, 0.35f, 0.25f);
        run_case(ki, fx_flash_q8, "flash-5632-q8g128", { 1, 5, 16, 64, 513 }, 1.0f);
    }

    ::rmdir(dir.c_str());
    dlclose(h);

    if (g_fails) {
        std::fprintf(stderr, "libr4d_nemochonk_engram_gpu_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL libr4d_nemochonk_engram_gpu_test CHECKS PASSED\n");
    return 0;
}
