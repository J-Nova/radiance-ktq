// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* r4d_nemo_engram.hip -- chained RDNA 4 (gfx1201) Layer-1 Sparse Engram Graft kernel op for
 * NemoChonk (Nano-95B d_model=3072 and Flash-422B d_model=5632, 3-stream Wide Residual, ABI 52).
 *
 * Implements the exact Variant-A post-Block-0 / pre-Block-1 math on S [M, streams * d_model]:
 *   1. Sidecar device adapter cache (loaded once per (device_id, canonical_path) on op init;
 *      freed when refcount hits zero in op fini; fails closed on invalid files or shapes).
 *      Supports both BF16 (w_val.weight/w_key.weight BF16/F32) and Q8_0 g128
 *      (w_val.weight/w_key.weight I8 + w_val.weight_scale/w_key.weight_scale BF16/F16/F32).
 *   2. Exact four-stage chunked GPU forward pass (chunk M <= 512 rows, zero external BLAS):
 *        e_n     = valid ? bf16((e_in.f32 * rsqrt(mean(e_in^2) + eps)) * norm_e.f32) : 0
 *        v       = e_n @ W_val^T                                         [cm, d_model] BF16
 *        k       = e_n @ W_key^T                                         [cm, d_model] BF16
 *        h_in    = bf16(sum_{s=0..streams-1} softmax(wres_read_logit)[s] * S_s)
 *        hn      = (h_in.f32 * rsqrt(mean(h_in^2) + eps)) * norm_h.f32   [cm, d_model] F32
 *        kn      = (k.f32    * rsqrt(mean(k^2)    + eps)) * norm_k.f32   [cm, d_model] F32
 *        z       = dot(hn, kn) / sqrt(d_model) + gate_bias               [cm]          F32
 *        g_tilde = valid ? max(sigmoid(z) - tau, 0.0) : 0.0              [cm]          F32
 *        u       = bf16(bf16(alpha * gamma * g_tilde) * v)               [cm, d_model] BF16
 *        S_s    += bf16(bf16(2 * sigmoid(wres_write_logit[s])) * u)      (skipped if g_tilde<=0)
 *   3. Full ABI 52 r4dchain compliance (r4d_chain_wait / r4d_chain_done, plain path preserved).
 */
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "r4d_nemo_engram.hip requires wave32 (RDNA 4 / gfx12)"
#endif

namespace nemo_engram_gpu {

constexpr int      kMaxStreams      = 8;
constexpr int64_t  kChunkM          = 512;
constexpr uint32_t kNormThr         = 256u;
constexpr uint32_t kNormWaves       = kNormThr / 32u;
constexpr uint32_t kNormChainMaxBl  = 32u;   /* 32 * 8 = 256 waves <= chain_room */
constexpr uint32_t kNormPlainMaxBl  = 128u;
constexpr uint32_t kNormMaxRegVec   = 4u;    /* 256 * 4 * 8 = 8192 elems (covers 3072, 5632, 6144) */

constexpr uint32_t kGemvThr         = 256u;
constexpr uint32_t kGemvWaves       = kGemvThr / 32u;
constexpr uint32_t kGemvChainMaxBl  = 32u;
constexpr uint32_t kGemvPlainMaxBl  = 128u;

constexpr uint32_t kWmmaThr         = 128u;  /* 4 waves/WG */
constexpr uint32_t kWmmaWaves       = kWmmaThr / 32u;
constexpr uint32_t kWmmaChainMaxBl  = 64u;   /* 64 * 4 = 256 waves */
constexpr uint32_t kWmmaPlainMaxBl  = 256u;

typedef short        eg_v8s   __attribute__((ext_vector_type(8)));
typedef float        eg_v8f   __attribute__((ext_vector_type(8)));
typedef unsigned int eg_u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const eg_u32x4* eg_gu4;

struct WresCoefs {
    float r_w[kMaxStreams];
    float w_w[kMaxStreams];
};

__device__ __forceinline__ eg_v8f wmma_bf16(eg_v8s a, eg_v8s b, eg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

static inline bool chain_unbounded() {
    static const bool on = []() {
        const char* e = std::getenv("RADIANCE_CHAIN_UNBOUNDED");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

static inline int64_t align256(int64_t v) { return (v + 255LL) & ~255LL; }

static inline uint16_t host_f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u | 0x00400000u) >> 16);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static inline float host_bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static inline float host_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            float v = std::ldexp((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static bool host_pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (got <= 0) return false;
        done += (size_t)got;
    }
    return true;
}

/* ======================================================== minimal safetensors header parser */

struct MiniJson {
    const char* s = nullptr;
    size_t      n = 0;
    size_t      i = 0;

    MiniJson(const char* p, size_t len) : s(p), n(len), i(0) {}

    void ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    char peek() { ws(); return i < n ? s[i] : '\0'; }
    bool eat(char c) { ws(); if (i < n && s[i] == c) { ++i; return true; } return false; }

    bool parse_str(std::string& out) {
        out.clear();
        if (!eat('"')) return false;
        while (i < n) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                const char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > n) return false;
                        unsigned cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[i++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                            else return false;
                        }
                        out.push_back(cp < 0x80u ? (char)cp : '?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_i64(int64_t& out) {
        ws();
        if (i >= n) return false;
        const size_t start = i;
        if (s[i] == '-') ++i;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        char buf[64];
        const size_t len = i - start;
        if (len >= sizeof buf) return false;
        std::memcpy(buf, s + start, len);
        buf[len] = '\0';
        char* end = nullptr;
        out = std::strtoll(buf, &end, 10);
        return end && *end == '\0';
    }

    bool skip_val() {
        const char c = peek();
        if (c == '"') { std::string tmp; return parse_str(tmp); }
        if (c == '{') {
            ++i;
            if (eat('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_str(k) || !eat(':') || !skip_val()) return false;
                if (eat('}')) return true;
                if (!eat(',')) return false;
            }
        }
        if (c == '[') {
            ++i;
            if (eat(']')) return true;
            for (;;) {
                if (!skip_val()) return false;
                if (eat(']')) return true;
                if (!eat(',')) return false;
            }
        }
        if (c == 't' && i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; return true; }
        if (c == 'f' && i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; return true; }
        if (c == 'n' && i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) { i += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (s[i] == '-') ++i;
            if (i >= n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            if (i < n && s[i] == '.') {
                ++i;
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
            if (i < n && (s[i] == 'e' || s[i] == 'E')) {
                ++i;
                if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
            }
            return true;
        }
        return false;
    }
};

struct StEntry {
    bool                 present = false;
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             beg = 0;
    uint64_t             end = 0;
};

static bool parse_st_entry(MiniJson& js, StEntry& out) {
    out = StEntry{};
    if (!js.eat('{')) return false;
    if (js.eat('}')) return false;
    bool got_off = false;
    for (;;) {
        std::string k;
        if (!js.parse_str(k) || !js.eat(':')) return false;
        if (k == "dtype") {
            if (!js.parse_str(out.dtype)) return false;
        } else if (k == "shape") {
            if (!js.eat('[')) return false;
            if (!js.eat(']')) {
                for (;;) {
                    int64_t v = 0;
                    if (!js.parse_i64(v)) return false;
                    out.shape.push_back(v);
                    if (js.eat(']')) break;
                    if (!js.eat(',')) return false;
                }
            }
        } else if (k == "data_offsets") {
            int64_t a = -1, b = -1;
            if (!js.eat('[') || !js.parse_i64(a) || !js.eat(',') || !js.parse_i64(b) || !js.eat(']'))
                return false;
            if (a < 0 || b < a) return false;
            out.beg = (uint64_t)a;
            out.end = (uint64_t)b;
            got_off = true;
        } else {
            if (!js.skip_val()) return false;
        }
        if (js.eat('}')) break;
        if (!js.eat(',')) return false;
    }
    out.present = got_off && !out.dtype.empty();
    return out.present;
}

static bool read_1d_f32_from_st(int fd, uint64_t base, uint64_t fsz, const StEntry& e,
                                int64_t want_n, std::vector<float>& dst) {
    if (!e.present || e.shape.size() != 1 || e.shape[0] != want_n || base + e.end > fsz)
        return false;
    const uint64_t bytes = e.end - e.beg;
    dst.resize((size_t)want_n);
    if (e.dtype == "F32") {
        if (bytes != (uint64_t)want_n * 4ull) return false;
        if (!host_pread_exact(fd, dst.data(), (size_t)bytes, base + e.beg)) return false;
        for (float v : dst) if (!std::isfinite(v)) return false;
        return true;
    }
    if (e.dtype == "BF16") {
        if (bytes != (uint64_t)want_n * 2ull) return false;
        std::vector<uint16_t> tmp((size_t)want_n);
        if (!host_pread_exact(fd, tmp.data(), (size_t)bytes, base + e.beg)) return false;
        for (int64_t i = 0; i < want_n; ++i) {
            dst[(size_t)i] = host_bf16_to_f32(tmp[(size_t)i]);
            if (!std::isfinite(dst[(size_t)i])) return false;
        }
        return true;
    }
    return false;
}

static bool read_2d_bf16_from_st(int fd, uint64_t base, uint64_t fsz, const StEntry& e,
                                 int64_t want_r, int64_t want_c, std::vector<uint16_t>& dst) {
    if (!e.present || e.shape.size() != 2 || e.shape[0] != want_r || e.shape[1] != want_c ||
        base + e.end > fsz)
        return false;
    const uint64_t elems = (uint64_t)want_r * (uint64_t)want_c;
    const uint64_t bytes = e.end - e.beg;
    dst.resize((size_t)elems);
    if (e.dtype == "BF16") {
        if (bytes != elems * 2ull) return false;
        return host_pread_exact(fd, dst.data(), (size_t)bytes, base + e.beg);
    }
    if (e.dtype == "F32") {
        if (bytes != elems * 4ull) return false;
        std::vector<float> tmp((size_t)elems);
        if (!host_pread_exact(fd, tmp.data(), (size_t)bytes, base + e.beg)) return false;
        for (uint64_t i = 0; i < elems; ++i) dst[(size_t)i] = host_f32_to_bf16_rne(tmp[(size_t)i]);
        return true;
    }
    if (e.dtype == "F16") {
        if (bytes != elems * 2ull) return false;
        std::vector<uint16_t> tmp((size_t)elems);
        if (!host_pread_exact(fd, tmp.data(), (size_t)bytes, base + e.beg)) return false;
        for (uint64_t i = 0; i < elems; ++i)
            dst[(size_t)i] = host_f32_to_bf16_rne(host_f16_to_f32(tmp[(size_t)i]));
        return true;
    }
    return false;
}

static bool read_2d_i8_from_st(int fd, uint64_t base, uint64_t fsz, const StEntry& e,
                               int64_t want_r, int64_t want_c, std::vector<int8_t>& dst) {
    if (!e.present || e.dtype != "I8" || e.shape.size() != 2 ||
        e.shape[0] != want_r || e.shape[1] != want_c || base + e.end > fsz)
        return false;
    const uint64_t elems = (uint64_t)want_r * (uint64_t)want_c;
    if (e.end - e.beg != elems) return false;
    dst.resize((size_t)elems);
    return host_pread_exact(fd, dst.data(), (size_t)elems, base + e.beg);
}

static bool read_scalar_f32_from_st(int fd, uint64_t base, uint64_t fsz, const StEntry& e,
                                    float& out) {
    if (!e.present || base + e.end > fsz) return false;
    int64_t elems = 1;
    for (int64_t d : e.shape) elems *= d;
    if (elems != 1) return false;
    const uint64_t bytes = e.end - e.beg;
    if (e.dtype == "F32" && bytes == 4ull) {
        return host_pread_exact(fd, &out, 4, base + e.beg) && std::isfinite(out);
    }
    if (e.dtype == "BF16" && bytes == 2ull) {
        uint16_t h = 0;
        if (!host_pread_exact(fd, &h, 2, base + e.beg)) return false;
        out = host_bf16_to_f32(h);
        return std::isfinite(out);
    }
    return false;
}

/* ======================================================== process-wide device adapter cache */

struct AdapterDevEntry {
    int       device    = 0;
    int64_t   d_engram  = 0;
    int64_t   d_model   = 0;
    int64_t   streams   = 0;
    bool      is_q8     = false;
    void*     dev_blob  = nullptr;
    float*    d_norm_e  = nullptr;
    float*    d_norm_h  = nullptr;
    float*    d_norm_k  = nullptr;
    uint16_t* d_w_val   = nullptr;   /* BF16 path */
    uint16_t* d_w_key   = nullptr;   /* BF16 path */
    int8_t*   d_wv_q    = nullptr;   /* Q8_0 g128 path */
    uint16_t* d_wv_s    = nullptr;   /* Q8_0 g128 path [d_model, d_engram/128] BF16 */
    int8_t*   d_wk_q    = nullptr;   /* Q8_0 g128 path */
    uint16_t* d_wk_s    = nullptr;   /* Q8_0 g128 path [d_model, d_engram/128] BF16 */
    WresCoefs coefs{};
    float     gate_bias = 0.0f;
    float     gamma     = 0.0f;
    float     tau       = 0.4f;
    int       refs      = 0;
};

struct AdapterCacheKey {
    int         device = 0;
    std::string path;
    bool operator<(const AdapterCacheKey& o) const {
        if (device != o.device) return device < o.device;
        return path < o.path;
    }
};

struct NemoEngramInst {
    AdapterCacheKey  key;
    AdapterDevEntry* entry = nullptr;
};

static std::mutex g_cache_mu;
static std::map<AdapterCacheKey, AdapterDevEntry*> g_cache;

static std::string canonicalize_path(const char* raw) {
    char buf[PATH_MAX];
    if (raw && ::realpath(raw, buf) != nullptr) return std::string(buf);
    return raw ? std::string(raw) : std::string();
}

static int load_adapter_to_device(const std::string& path, int dev,
                                  int64_t d_engram, int64_t d_model, int64_t streams,
                                  AdapterDevEntry** out_entry) {
    *out_entry = nullptr;
    if (streams < 1 || streams > kMaxStreams) return R4D_NO(RAD_E_INVAL);

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return R4D_NO(RAD_E_IO);

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        return R4D_NO(RAD_E_IO);
    }
    const uint64_t fsz = (uint64_t)st.st_size;
    uint8_t hl_raw[8] = {};
    if (!host_pread_exact(fd, hl_raw, 8, 0)) {
        ::close(fd);
        return R4D_NO(RAD_E_IO);
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= ((uint64_t)hl_raw[i]) << (8 * i);
    if (hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > fsz) {
        ::close(fd);
        return R4D_NO(RAD_E_INVAL);
    }

    std::string hdr((size_t)hlen, '\0');
    if (!host_pread_exact(fd, &hdr[0], (size_t)hlen, 8)) {
        ::close(fd);
        return R4D_NO(RAD_E_IO);
    }

    StEntry t_norm_e, t_norm_h, t_norm_k, t_w_val, t_w_val_s, t_w_key, t_w_key_s;
    StEntry alt_wv_q, alt_wv_s, alt_wk_q, alt_wk_s;
    StEntry t_rlog, t_wlog, t_gb, t_gamma;
    std::string tau_str = "0.4";

    MiniJson js(hdr.data(), hdr.size());
    if (!js.eat('{')) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
    if (!js.eat('}')) {
        for (;;) {
            std::string k;
            if (!js.parse_str(k) || !js.eat(':')) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
            bool ok = true;
            if (k == "__metadata__") {
                if (!js.eat('{')) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
                if (!js.eat('}')) {
                    for (;;) {
                        std::string mk;
                        if (!js.parse_str(mk) || !js.eat(':')) {
                            ::close(fd); return R4D_NO(RAD_E_INVAL);
                        }
                        if (mk == "calibrated_tau") ok = js.parse_str(tau_str);
                        else ok = js.skip_val();
                        if (!ok) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
                        if (js.eat('}')) break;
                        if (!js.eat(',')) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
                    }
                }
            } else if (k == "block0_post.engram_graft.norm_e.weight")     ok = parse_st_entry(js, t_norm_e);
            else if (k == "block0_post.engram_graft.norm_h.weight")       ok = parse_st_entry(js, t_norm_h);
            else if (k == "block0_post.engram_graft.norm_k.weight")       ok = parse_st_entry(js, t_norm_k);
            else if (k == "block0_post.engram_graft.w_val.weight")        ok = parse_st_entry(js, t_w_val);
            else if (k == "block0_post.engram_graft.w_val.qweight")       ok = parse_st_entry(js, alt_wv_q);
            else if (k == "block0_post.engram_graft.w_val.weight_scale")  ok = parse_st_entry(js, t_w_val_s);
            else if (k == "block0_post.engram_graft.w_val.scale")         ok = parse_st_entry(js, alt_wv_s);
            else if (k == "block0_post.engram_graft.w_key.weight")        ok = parse_st_entry(js, t_w_key);
            else if (k == "block0_post.engram_graft.w_key.qweight")       ok = parse_st_entry(js, alt_wk_q);
            else if (k == "block0_post.engram_graft.w_key.weight_scale")  ok = parse_st_entry(js, t_w_key_s);
            else if (k == "block0_post.engram_graft.w_key.scale")         ok = parse_st_entry(js, alt_wk_s);
            else if (k == "block0_post.engram_graft.wres_read_logit")     ok = parse_st_entry(js, t_rlog);
            else if (k == "block0_post.engram_graft.wres_write_logit")    ok = parse_st_entry(js, t_wlog);
            else if (k == "block0_post.engram_graft.gate_bias")           ok = parse_st_entry(js, t_gb);
            else if (k == "block0_post.engram_graft.gamma")               ok = parse_st_entry(js, t_gamma);
            else                                                          ok = js.skip_val();
            if (!ok) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
            if (js.eat('}')) break;
            if (!js.eat(',')) { ::close(fd); return R4D_NO(RAD_E_INVAL); }
        }
    }

    if (!t_w_val.present && alt_wv_q.present) t_w_val = alt_wv_q;
    if (!t_w_val_s.present && alt_wv_s.present) t_w_val_s = alt_wv_s;
    if (!t_w_key.present && alt_wk_q.present) t_w_key = alt_wk_q;
    if (!t_w_key_s.present && alt_wk_s.present) t_w_key_s = alt_wk_s;

    char* tau_end = nullptr;
    const double tau_d = std::strtod(tau_str.c_str(), &tau_end);
    if (!tau_end || tau_end == tau_str.c_str() || !std::isfinite(tau_d) ||
        tau_d < 0.0 || tau_d >= 1.0) {
        ::close(fd);
        return R4D_NO(RAD_E_INVAL);
    }

    const bool is_q8 = (t_w_val.present && t_w_val.dtype == "I8");
    if (is_q8 != (t_w_key.present && t_w_key.dtype == "I8")) {
        ::close(fd);
        return R4D_NO(RAD_E_DTYPE);
    }
    if (is_q8 && (d_engram % 128LL) != 0LL) {
        ::close(fd);
        return R4D_NO(RAD_E_SHAPE);
    }

    const uint64_t base = 8ull + hlen;
    std::vector<float>    h_ne, h_nh, h_nk, h_rlog, h_wlog;
    std::vector<uint16_t> h_wv_bf16, h_wk_bf16, h_wv_s, h_wk_s;
    std::vector<int8_t>   h_wv_q, h_wk_q;
    float gate_bias = 0.0f, gamma = 0.0f;

    bool read_ok =
        read_1d_f32_from_st(fd, base, fsz, t_norm_e, d_engram, h_ne) &&
        read_1d_f32_from_st(fd, base, fsz, t_norm_h, d_model,  h_nh) &&
        read_1d_f32_from_st(fd, base, fsz, t_norm_k, d_model,  h_nk) &&
        read_1d_f32_from_st(fd, base, fsz, t_rlog,   streams,  h_rlog) &&
        read_1d_f32_from_st(fd, base, fsz, t_wlog,   streams,  h_wlog) &&
        read_scalar_f32_from_st(fd, base, fsz, t_gb,    gate_bias) &&
        read_scalar_f32_from_st(fd, base, fsz, t_gamma, gamma);
    if (read_ok) {
        if (is_q8) {
            const int64_t ng = d_engram / 128LL;
            read_ok =
                read_2d_i8_from_st(fd, base, fsz, t_w_val,   d_model, d_engram, h_wv_q) &&
                read_2d_bf16_from_st(fd, base, fsz, t_w_val_s, d_model, ng,       h_wv_s) &&
                read_2d_i8_from_st(fd, base, fsz, t_w_key,   d_model, d_engram, h_wk_q) &&
                read_2d_bf16_from_st(fd, base, fsz, t_w_key_s, d_model, ng,       h_wk_s);
        } else {
            read_ok =
                read_2d_bf16_from_st(fd, base, fsz, t_w_val, d_model, d_engram, h_wv_bf16) &&
                read_2d_bf16_from_st(fd, base, fsz, t_w_key, d_model, d_engram, h_wk_bf16);
        }
    }
    ::close(fd);
    if (!read_ok) return R4D_NO(RAD_E_SHAPE);

    /* Precompute exact softmax(wres_read_logit) and bf16(2 * sigmoid(wres_write_logit)). */
    WresCoefs coefs{};
    double r_max = (double)h_rlog[0];
    for (int64_t k = 1; k < streams; ++k) r_max = std::max(r_max, (double)h_rlog[(size_t)k]);
    double r_sum = 0.0;
    double r_exp[kMaxStreams] = {};
    for (int64_t k = 0; k < streams; ++k) {
        r_exp[k] = std::exp((double)h_rlog[(size_t)k] - r_max);
        r_sum += r_exp[k];
    }
    for (int64_t k = 0; k < streams; ++k) {
        coefs.r_w[k] = (float)(r_exp[k] / r_sum);
        const double wl = (double)h_wlog[(size_t)k];
        const float w2s = (float)(2.0 / (1.0 + std::exp(-wl)));
        coefs.w_w[k] = host_bf16_to_f32(host_f32_to_bf16_rne(w2s));
    }

    const int64_t b_ne = align256((int64_t)h_ne.size() * 4LL);
    const int64_t b_nh = align256((int64_t)h_nh.size() * 4LL);
    const int64_t b_nk = align256((int64_t)h_nk.size() * 4LL);
    int64_t total_bytes = b_ne + b_nh + b_nk;
    int64_t b_wv = 0, b_wk = 0, b_wvs = 0, b_wks = 0;
    if (is_q8) {
        b_wv  = align256((int64_t)h_wv_q.size());
        b_wvs = align256((int64_t)h_wv_s.size() * 2LL);
        b_wk  = align256((int64_t)h_wk_q.size());
        b_wks = align256((int64_t)h_wk_s.size() * 2LL);
        total_bytes += b_wv + b_wvs + b_wk + b_wks;
    } else {
        b_wv = align256((int64_t)h_wv_bf16.size() * 2LL);
        b_wk = align256((int64_t)h_wk_bf16.size() * 2LL);
        total_bytes += b_wv + b_wk;
    }

    void* blob = nullptr;
    if (hipMalloc(&blob, (size_t)total_bytes) != hipSuccess || !blob)
        return R4D_NO(RAD_E_NOMEM);

    char* p = static_cast<char*>(blob);
    float* d_ne = reinterpret_cast<float*>(p); p += b_ne;
    float* d_nh = reinterpret_cast<float*>(p); p += b_nh;
    float* d_nk = reinterpret_cast<float*>(p); p += b_nk;

    bool copy_ok =
        hipMemcpy(d_ne, h_ne.data(), h_ne.size() * 4u, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_nh, h_nh.data(), h_nh.size() * 4u, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_nk, h_nk.data(), h_nk.size() * 4u, hipMemcpyHostToDevice) == hipSuccess;

    uint16_t* d_wv_bf16 = nullptr;
    uint16_t* d_wk_bf16 = nullptr;
    int8_t*   d_wv_q    = nullptr;
    uint16_t* d_wv_s    = nullptr;
    int8_t*   d_wk_q    = nullptr;
    uint16_t* d_wk_s    = nullptr;

    if (is_q8) {
        d_wv_q = reinterpret_cast<int8_t*>(p);   p += b_wv;
        d_wv_s = reinterpret_cast<uint16_t*>(p); p += b_wvs;
        d_wk_q = reinterpret_cast<int8_t*>(p);   p += b_wk;
        d_wk_s = reinterpret_cast<uint16_t*>(p);
        copy_ok = copy_ok &&
            hipMemcpy(d_wv_q, h_wv_q.data(), h_wv_q.size(), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_wv_s, h_wv_s.data(), h_wv_s.size() * 2u, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_wk_q, h_wk_q.data(), h_wk_q.size(), hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_wk_s, h_wk_s.data(), h_wk_s.size() * 2u, hipMemcpyHostToDevice) == hipSuccess;
    } else {
        d_wv_bf16 = reinterpret_cast<uint16_t*>(p); p += b_wv;
        d_wk_bf16 = reinterpret_cast<uint16_t*>(p);
        copy_ok = copy_ok &&
            hipMemcpy(d_wv_bf16, h_wv_bf16.data(), h_wv_bf16.size() * 2u, hipMemcpyHostToDevice) == hipSuccess &&
            hipMemcpy(d_wk_bf16, h_wk_bf16.data(), h_wk_bf16.size() * 2u, hipMemcpyHostToDevice) == hipSuccess;
    }

    if (!copy_ok) {
        (void)hipFree(blob);
        return R4D_NO(RAD_E_DEVICE);
    }

    AdapterDevEntry* ent = new (std::nothrow) AdapterDevEntry();
    if (!ent) {
        (void)hipFree(blob);
        return R4D_NO(RAD_E_NOMEM);
    }
    ent->device    = dev;
    ent->d_engram  = d_engram;
    ent->d_model   = d_model;
    ent->streams   = streams;
    ent->is_q8     = is_q8;
    ent->dev_blob  = blob;
    ent->d_norm_e  = d_ne;
    ent->d_norm_h  = d_nh;
    ent->d_norm_k  = d_nk;
    ent->d_w_val   = d_wv_bf16;
    ent->d_w_key   = d_wk_bf16;
    ent->d_wv_q    = d_wv_q;
    ent->d_wv_s    = d_wv_s;
    ent->d_wk_q    = d_wk_q;
    ent->d_wk_s    = d_wk_s;
    ent->coefs     = coefs;
    ent->gate_bias = gate_bias;
    ent->gamma     = gamma;
    ent->tau       = (float)tau_d;
    ent->refs      = 1;
    *out_entry     = ent;
    return RAD_OK;
}

/* ======================================================== Stage 1: RMSNorm(e_in, norm_e_f32) */

template <bool VEC8>
__device__ __forceinline__ void rms_norm_e_body(
    const uint16_t* __restrict__ e_in, const float* __restrict__ norm_e,
    const uint8_t* __restrict__ valid, uint16_t* __restrict__ e_out,
    uint32_t M, uint32_t D, uint32_t e_ld, float eps) {
    __shared__ float s_wave[kNormWaves];
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const float    inv_d = 1.0f / (float)D;

    for (uint32_t m = blockIdx.x; m < M; m += gridDim.x) {
        uint16_t* const dst = e_out + (size_t)m * (size_t)D;
        if (valid[m] == 0u) {
            if constexpr (VEC8) {
                const uint32_t n8 = D >> 3;
                uint4* const d4 = reinterpret_cast<uint4*>(dst);
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = tid; c < n8; c += kNormThr) d4[c] = z4;
            } else {
                for (uint32_t c = tid; c < D; c += kNormThr) dst[c] = 0u;
            }
            continue;
        }
        const uint16_t* const src = e_in + (size_t)m * (size_t)e_ld;
        if constexpr (VEC8) {
            const uint32_t n8 = D >> 3;
            const uint4* const  s4 = reinterpret_cast<const uint4*>(src);
            const float4* const w4 = reinterpret_cast<const float4*>(norm_e);
            uint4* const        d4 = reinterpret_cast<uint4*>(dst);
            uint4 reg[kNormMaxRegVec];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kNormMaxRegVec; ++k) {
                const uint32_t c = tid + k * kNormThr;
                if (c < n8) {
                    const uint4 v = s4[c];
                    reg[k] = v;
                    const float x0 = bf16w_lo(v.x), x1 = bf16w_hi(v.x);
                    const float x2 = bf16w_lo(v.y), x3 = bf16w_hi(v.y);
                    const float x4 = bf16w_lo(v.z), x5 = bf16w_hi(v.z);
                    const float x6 = bf16w_lo(v.w), x7 = bf16w_hi(v.w);
                    ss = fmaf(x0, x0, ss); ss = fmaf(x1, x1, ss);
                    ss = fmaf(x2, x2, ss); ss = fmaf(x3, x3, ss);
                    ss = fmaf(x4, x4, ss); ss = fmaf(x5, x5, ss);
                    ss = fmaf(x6, x6, ss); ss = fmaf(x7, x7, ss);
                }
            }
            ss = r4d_wave_sum(ss);
            if (lane == 0u) s_wave[wave] = ss;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) tot += s_wave[w];
            const float inv = rsqrtf(tot * inv_d + eps);
#pragma unroll
            for (uint32_t k = 0u; k < kNormMaxRegVec; ++k) {
                const uint32_t c = tid + k * kNormThr;
                if (c < n8) {
                    const uint4  v  = reg[k];
                    const float4 g0 = w4[c * 2u + 0u];
                    const float4 g1 = w4[c * 2u + 1u];
                    d4[c] = make_uint4(
                        bf16x2_rne_nan((bf16w_lo(v.x) * inv) * g0.x, (bf16w_hi(v.x) * inv) * g0.y),
                        bf16x2_rne_nan((bf16w_lo(v.y) * inv) * g0.z, (bf16w_hi(v.y) * inv) * g0.w),
                        bf16x2_rne_nan((bf16w_lo(v.z) * inv) * g1.x, (bf16w_hi(v.z) * inv) * g1.y),
                        bf16x2_rne_nan((bf16w_lo(v.w) * inv) * g1.z, (bf16w_hi(v.w) * inv) * g1.w));
                }
            }
        } else {
            float ss = 0.0f;
            for (uint32_t c = tid; c < D; c += kNormThr) {
                const float x = bf16_to_f32(src[c]);
                ss = fmaf(x, x, ss);
            }
            ss = r4d_wave_sum(ss);
            if (lane == 0u) s_wave[wave] = ss;
            lds_barrier();
            float tot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) tot += s_wave[w];
            const float inv = rsqrtf(tot * inv_d + eps);
            for (uint32_t c = tid; c < D; c += kNormThr) {
                dst[c] = f32_to_bf16((bf16_to_f32(src[c]) * inv) * norm_e[c]);
            }
        }
        if (m + gridDim.x < M) lds_barrier();
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kNormThr) void nemo_engram_rms_norm_e_kernel(
    const uint16_t* __restrict__ e_in, const float* __restrict__ norm_e,
    const uint8_t* __restrict__ valid, uint16_t* __restrict__ e_out,
    uint32_t M, uint32_t D, uint32_t e_ld, float eps) {
    if constexpr (CH::on) r4d_chain_wait();
    rms_norm_e_body<VEC8>(e_in, norm_e, valid, e_out, M, D, e_ld, eps);
    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== Stage 2/3A: BF16 Linear (GEMV / WMMA) */

template <int MF, bool VEC8>
__device__ __forceinline__ void gemv_bf16_body(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, uint16_t* __restrict__ Y,
    int K, int N) {
    const int lane  = (int)(threadIdx.x & 31u);
    const int wave  = (int)(threadIdx.x >> 5);
    const int n0    = (int)blockIdx.x * (int)kGemvWaves + wave;
    const int nstep = (int)gridDim.x * (int)kGemvWaves;

    for (int n = n0; n < N; n += nstep) {
        const uint16_t* const wr = W + (size_t)n * (size_t)K;
        float acc[MF];
#pragma unroll
        for (int m = 0; m < MF; ++m) acc[m] = 0.0f;

        if constexpr (VEC8) {
            const uint4* const w4 = reinterpret_cast<const uint4*>(wr);
            const int k8 = K >> 3;
            for (int c = lane; c < k8; c += 32) {
                const uint4 wv = w4[c];
                const float w0 = bf16w_lo(wv.x), w1 = bf16w_hi(wv.x);
                const float w2 = bf16w_lo(wv.y), w3 = bf16w_hi(wv.y);
                const float w4f = bf16w_lo(wv.z), w5 = bf16w_hi(wv.z);
                const float w6 = bf16w_lo(wv.w), w7 = bf16w_hi(wv.w);
#pragma unroll
                for (int m = 0; m < MF; ++m) {
                    const uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)m * (size_t)K)[c];
                    float p0 = fmaf(w0, bf16w_lo(xv.x), 0.0f);
                    float p1 = fmaf(w1, bf16w_hi(xv.x), 0.0f);
                    float p2 = fmaf(w2, bf16w_lo(xv.y), 0.0f);
                    float p3 = fmaf(w3, bf16w_hi(xv.y), 0.0f);
                    p0 = fmaf(w4f, bf16w_lo(xv.z), p0);
                    p1 = fmaf(w5,  bf16w_hi(xv.z), p1);
                    p2 = fmaf(w6,  bf16w_lo(xv.w), p2);
                    p3 = fmaf(w7,  bf16w_hi(xv.w), p3);
                    acc[m] += (p0 + p1) + (p2 + p3);
                }
            }
        } else {
            for (int k = lane; k < K; k += 32) {
                const float wv = bf16_to_f32(wr[k]);
#pragma unroll
                for (int m = 0; m < MF; ++m)
                    acc[m] = fmaf(wv, bf16_to_f32(X[(size_t)m * (size_t)K + (size_t)k]), acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MF; ++m) {
            const float sum = r4d_wave_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * (size_t)N + (size_t)n] = f32_to_bf16(sum);
        }
    }
}

template <int MF, bool VEC8, class CH>
__global__ __launch_bounds__(kGemvThr) void nemo_engram_gemv_bf16_kernel(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, uint16_t* __restrict__ Y,
    int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    gemv_bf16_body<MF, VEC8>(X, W, Y, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

template <int MT, bool FAST16>
__device__ __forceinline__ void wmma_small_bf16_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r      = lane & 15;
    const int h      = lane >> 4;
    const int ksteps = K >> 4;
    const int ntiles = (N + 15) >> 4;
    const int t0     = (int)blockIdx.x * (int)kWmmaWaves + wave;
    const int tstep  = (int)gridDim.x * (int)kWmmaWaves;

    for (int nt = t0; nt < ntiles; nt += tstep) {
        const int n0   = nt * 16;
        const int wrow = (n0 + r < N) ? (n0 + r) : (N - 1);

        eg_v8f acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
        }

        if constexpr (FAST16) {
            constexpr int KB = (MT <= 2) ? 2 : 1;
            eg_gu4 pw = (eg_gu4)(const void*)(W + (size_t)wrow * (size_t)K + (size_t)(8 * h));
            eg_gu4 pa[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ar = i * 16 + r;
                if (ar >= M) ar = M - 1;
                pa[i] = (eg_gu4)(const void*)(A + (size_t)ar * (size_t)K + (size_t)(8 * h));
            }

            auto load_blk = [&](int off, eg_u32x4 (&wb)[KB], eg_u32x4 (&ab)[MT][KB])
                __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    wb[u] = pw[2 * (off + u)];
#pragma unroll
                    for (int i = 0; i < MT; ++i) ab[i][u] = pa[i][2 * (off + u)];
                }
            };
            auto mma_blk = [&](const eg_u32x4 (&wb)[KB], const eg_u32x4 (&ab)[MT][KB])
                __attribute__((always_inline)) {
#pragma unroll
                for (int u = 0; u < KB; ++u) {
                    const eg_v8s bf = __builtin_bit_cast(eg_v8s, wb[u]);
#pragma unroll
                    for (int i = 0; i < MT; ++i)
                        acc[i] = wmma_bf16(__builtin_bit_cast(eg_v8s, ab[i][u]), bf, acc[i]);
                }
            };

            int s = 0;
            if (ksteps >= KB) {
                eg_u32x4 cw[KB], nw[KB], ca[MT][KB], na[MT][KB];
                load_blk(0, cw, ca);
                pw += KB * 2;
#pragma unroll
                for (int i = 0; i < MT; ++i) pa[i] += KB * 2;
                s = KB;
                for (; s + 2 * KB <= ksteps; s += 2 * KB) {
                    load_blk(0, nw, na);
                    mma_blk(cw, ca);
                    __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
                    __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
                    load_blk(KB, cw, ca);
                    mma_blk(nw, na);
                    __builtin_amdgcn_sched_group_barrier(0x020, (1 + MT) * KB, 0);
                    __builtin_amdgcn_sched_group_barrier(0x008, MT * KB, 0);
                    pw += 4 * KB;
#pragma unroll
                    for (int i = 0; i < MT; ++i) pa[i] += 4 * KB;
                }
                if (s + KB <= ksteps) {
                    load_blk(0, nw, na);
                    mma_blk(cw, ca);
#pragma unroll
                    for (int u = 0; u < KB; ++u) {
                        cw[u] = nw[u];
#pragma unroll
                        for (int i = 0; i < MT; ++i) ca[i][u] = na[i][u];
                    }
                    pw += 2 * KB;
#pragma unroll
                    for (int i = 0; i < MT; ++i) pa[i] += 2 * KB;
                    s += KB;
                }
                mma_blk(cw, ca);
            }
            for (; s < ksteps; ++s) {
                const eg_v8s bf = __builtin_bit_cast(eg_v8s, pw[0]);
                pw += 2;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = wmma_bf16(__builtin_bit_cast(eg_v8s, pa[i][0]), bf, acc[i]);
                    pa[i] += 2;
                }
            }
        } else {
            const uint16_t* wp = W + (size_t)wrow * (size_t)K + (size_t)(8 * h);
            const uint16_t* ap[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ar = i * 16 + r;
                if (ar >= M) ar = M - 1;
                ap[i] = A + (size_t)ar * (size_t)K + (size_t)(8 * h);
            }
            auto load8 = [](const uint16_t* p) __attribute__((always_inline)) -> eg_v8s {
                eg_v8s v;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = (short)p[e];
                return v;
            };
            for (int s = 0; s < ksteps; ++s) {
                const eg_v8s bf = load8(wp);
                wp += 16;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = wmma_bf16(load8(ap[i]), bf, acc[i]);
                    ap[i] += 16;
                }
            }
        }

        const int n = n0 + r;
        if (n < N) {
            const int mb0 = 8 * h;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int mb = mb0 + i * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + e;
                    if (m < M) C[(size_t)m * (size_t)N + (size_t)n] = f32_to_bf16(acc[i][e]);
                }
            }
        }
    }
}

template <int MT, bool FAST16, class CH>
__global__ __launch_bounds__(kWmmaThr) void nemo_engram_wmma_small_bf16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    wmma_small_bf16_body<MT, FAST16>(A, W, C, M, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void wmma_tiled_bf16_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    __shared__ alignas(16) uint16_t sA[64][40];
    __shared__ alignas(16) uint16_t sB[64][40];

    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = tid >> 5;
    const int wy     = wave >> 1;
    const int wx     = wave & 1;
    const int r      = lane & 15;
    const int h      = lane >> 4;

    const int mtiles = (M + 63) >> 6;
    const int ntiles = (N + 63) >> 6;
    const int total  = mtiles * ntiles;

    for (int tile = (int)blockIdx.x; tile < total; tile += (int)gridDim.x) {
        const int tm = tile / ntiles;
        const int tn = tile - tm * ntiles;
        const int m0 = tm * 64;
        const int n0 = tn * 64;

        eg_v8f acc00 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc01 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc10 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc11 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx  = tid + it * 128;
                const int row  = idx >> 2;
                const int col8 = (idx & 3) * 8;
                const int gk   = k0 + col8;
                const int gm   = m0 + row;
                const int gn   = n0 + row;
                if (gm < M && gk < K) {
                    *reinterpret_cast<uint4*>(&sA[row][col8]) =
                        *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)gk);
                } else {
                    *reinterpret_cast<uint4*>(&sA[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (gn < N && gk < K) {
                    *reinterpret_cast<uint4*>(&sB[row][col8]) =
                        *reinterpret_cast<const uint4*>(W + (size_t)gn * (size_t)K + (size_t)gk);
                } else {
                    *reinterpret_cast<uint4*>(&sB[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lds_barrier();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ksub = ks * 16 + 8 * h;
                const eg_v8s af0 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sA[wy * 32 + r][ksub]));
                const eg_v8s af1 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sA[wy * 32 + 16 + r][ksub]));
                const eg_v8s bf0 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sB[wx * 32 + r][ksub]));
                const eg_v8s bf1 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sB[wx * 32 + 16 + r][ksub]));
                acc00 = wmma_bf16(af0, bf0, acc00);
                acc01 = wmma_bf16(af0, bf1, acc01);
                acc10 = wmma_bf16(af1, bf0, acc10);
                acc11 = wmma_bf16(af1, bf1, acc11);
            }
            lds_barrier();
        }

        auto store_frag = [&](eg_v8f fg, int mb, int gn) __attribute__((always_inline)) {
            if (gn >= N) return;
            if (mb + 0 < M) C[(size_t)(mb + 0) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[0]);
            if (mb + 1 < M) C[(size_t)(mb + 1) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[1]);
            if (mb + 2 < M) C[(size_t)(mb + 2) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[2]);
            if (mb + 3 < M) C[(size_t)(mb + 3) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[3]);
            if (mb + 4 < M) C[(size_t)(mb + 4) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[4]);
            if (mb + 5 < M) C[(size_t)(mb + 5) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[5]);
            if (mb + 6 < M) C[(size_t)(mb + 6) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[6]);
            if (mb + 7 < M) C[(size_t)(mb + 7) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[7]);
        };
        const int gn0 = n0 + wx * 32 + r;
        const int gn1 = gn0 + 16;
        const int mb0 = m0 + wy * 32 + 8 * h;
        const int mb1 = mb0 + 16;
        store_frag(acc00, mb0, gn0);
        store_frag(acc10, mb1, gn0);
        store_frag(acc01, mb0, gn1);
        store_frag(acc11, mb1, gn1);
    }
}

template <class CH>
__global__ __launch_bounds__(kWmmaThr) void nemo_engram_wmma_tiled_bf16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    wmma_tiled_bf16_body(A, W, C, M, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void gemm_generic_bf16_body(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    const int lane  = (int)(threadIdx.x & 31u);
    const int wave  = (int)(threadIdx.x >> 5);
    const int w0    = (int)blockIdx.x * (int)kGemvWaves + wave;
    const int wstep = (int)gridDim.x * (int)kGemvWaves;
    const int total = M * N;
    for (int idx = w0; idx < total; idx += wstep) {
        const int m = idx / N;
        const int n = idx - m * N;
        const uint16_t* const ar = A + (size_t)m * (size_t)K;
        const uint16_t* const wr = W + (size_t)n * (size_t)K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32)
            acc = fmaf(bf16_to_f32(ar[k]), bf16_to_f32(wr[k]), acc);
        const float sum = r4d_wave_sum(acc);
        if (lane == 0) C[(size_t)m * (size_t)N + (size_t)n] = f32_to_bf16(sum);
    }
}

template <class CH>
__global__ __launch_bounds__(kGemvThr) void nemo_engram_gemm_generic_bf16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W, uint16_t* __restrict__ C,
    int M, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    gemm_generic_bf16_body(A, W, C, M, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

/* =================================================== Stage 2/3B: Q8_0 g128 Linear (GEMV / WMMA) */

__device__ __forceinline__ uint4 dequant_i8x8_to_u4(uint2 qw, float sc) {
    const float v0 = (float)(int8_t)(qw.x & 0xFFu) * sc;
    const float v1 = (float)(int8_t)((qw.x >> 8) & 0xFFu) * sc;
    const float v2 = (float)(int8_t)((qw.x >> 16) & 0xFFu) * sc;
    const float v3 = (float)(int8_t)((qw.x >> 24) & 0xFFu) * sc;
    const float v4 = (float)(int8_t)(qw.y & 0xFFu) * sc;
    const float v5 = (float)(int8_t)((qw.y >> 8) & 0xFFu) * sc;
    const float v6 = (float)(int8_t)((qw.y >> 16) & 0xFFu) * sc;
    const float v7 = (float)(int8_t)((qw.y >> 24) & 0xFFu) * sc;
    return make_uint4(bf16x2_rne(v0, v1), bf16x2_rne(v2, v3),
                      bf16x2_rne(v4, v5), bf16x2_rne(v6, v7));
}

template <int MF>
__device__ __forceinline__ void gemv_q8g128_body(
    const uint16_t* __restrict__ X, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ Y, int K, int N) {
    const int lane  = (int)(threadIdx.x & 31u);
    const int wave  = (int)(threadIdx.x >> 5);
    const int n0    = (int)blockIdx.x * (int)kGemvWaves + wave;
    const int nstep = (int)gridDim.x * (int)kGemvWaves;
    const int ng    = K >> 7;

    for (int n = n0; n < N; n += nstep) {
        const uint32_t* const wq4 = reinterpret_cast<const uint32_t*>(Wq + (size_t)n * (size_t)K);
        const uint16_t* const wsr = Ws + (size_t)n * (size_t)ng;
        float acc[MF];
#pragma unroll
        for (int m = 0; m < MF; ++m) acc[m] = 0.0f;

        for (int g = 0; g < ng; ++g) {
            const float sc = bf16_to_f32(wsr[g]);
            const int c4 = g * 32 + lane;
            const uint32_t qw = wq4[c4];
            const float w0 = (float)(int8_t)(qw & 0xFFu);
            const float w1 = (float)(int8_t)((qw >> 8) & 0xFFu);
            const float w2 = (float)(int8_t)((qw >> 16) & 0xFFu);
            const float w3 = (float)(int8_t)((qw >> 24) & 0xFFu);
#pragma unroll
            for (int m = 0; m < MF; ++m) {
                const uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)m * (size_t)K)[c4];
                float p0 = fmaf(w0, bf16w_lo(xv.x), 0.0f);
                float p1 = fmaf(w1, bf16w_hi(xv.x), 0.0f);
                p0 = fmaf(w2, bf16w_lo(xv.y), p0);
                p1 = fmaf(w3, bf16w_hi(xv.y), p1);
                acc[m] = fmaf(p0 + p1, sc, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MF; ++m) {
            const float sum = r4d_wave_sum(acc[m]);
            if (lane == 0) Y[(size_t)m * (size_t)N + (size_t)n] = f32_to_bf16(sum);
        }
    }
}

template <int MF, class CH>
__global__ __launch_bounds__(kGemvThr) void nemo_engram_gemv_q8g128_kernel(
    const uint16_t* __restrict__ X, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ Y, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    gemv_q8g128_body<MF>(X, Wq, Ws, Y, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

template <int MT>
__device__ __forceinline__ void wmma_small_q8g128_body(
    const uint16_t* __restrict__ A, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ C, int M, int K, int N) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r      = lane & 15;
    const int h      = lane >> 4;
    const int ng     = K >> 7;
    const int ntiles = (N + 15) >> 4;
    const int t0     = (int)blockIdx.x * (int)kWmmaWaves + wave;
    const int tstep  = (int)gridDim.x * (int)kWmmaWaves;

    for (int nt = t0; nt < ntiles; nt += tstep) {
        const int n0   = nt * 16;
        const int wrow = (n0 + r < N) ? (n0 + r) : (N - 1);

        eg_v8f acc[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
        }

        const int8_t* const   wqr = Wq + (size_t)wrow * (size_t)K + (size_t)(8 * h);
        const uint16_t* const wsr = Ws + (size_t)wrow * (size_t)ng;
        eg_gu4 pa[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            int ar = i * 16 + r;
            if (ar >= M) ar = M - 1;
            pa[i] = (eg_gu4)(const void*)(A + (size_t)ar * (size_t)K + (size_t)(8 * h));
        }

        for (int g = 0; g < ng; ++g) {
            const float sc = bf16_to_f32(wsr[g]);
            const uint2* const wqg = reinterpret_cast<const uint2*>(wqr + (size_t)g * 128u);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint4 bf4 = dequant_i8x8_to_u4(wqg[ks * 2], sc);
                const eg_v8s bf = __builtin_bit_cast(eg_v8s, bf4);
                const int a_off = (g * 8 + ks) * 2;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    acc[i] = wmma_bf16(__builtin_bit_cast(eg_v8s, pa[i][a_off]), bf, acc[i]);
                }
            }
        }

        const int n = n0 + r;
        if (n < N) {
            const int mb0 = 8 * h;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int mb = mb0 + i * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mb + e;
                    if (m < M) C[(size_t)m * (size_t)N + (size_t)n] = f32_to_bf16(acc[i][e]);
                }
            }
        }
    }
}

template <int MT, class CH>
__global__ __launch_bounds__(kWmmaThr) void nemo_engram_wmma_small_q8g128_kernel(
    const uint16_t* __restrict__ A, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ C, int M, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    wmma_small_q8g128_body<MT>(A, Wq, Ws, C, M, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

__device__ __forceinline__ void wmma_tiled_q8g128_body(
    const uint16_t* __restrict__ A, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ C, int M, int K, int N) {
    __shared__ alignas(16) uint16_t sA[64][40];
    __shared__ alignas(16) uint16_t sB[64][40];

    const int tid    = (int)threadIdx.x;
    const int lane   = tid & 31;
    const int wave   = tid >> 5;
    const int wy     = wave >> 1;
    const int wx     = wave & 1;
    const int r      = lane & 15;
    const int h      = lane >> 4;
    const int ng     = K >> 7;

    const int mtiles = (M + 63) >> 6;
    const int ntiles = (N + 63) >> 6;
    const int total  = mtiles * ntiles;

    for (int tile = (int)blockIdx.x; tile < total; tile += (int)gridDim.x) {
        const int tm = tile / ntiles;
        const int tn = tile - tm * ntiles;
        const int m0 = tm * 64;
        const int n0 = tn * 64;

        eg_v8f acc00 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc01 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc10 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        eg_v8f acc11 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (int k0 = 0; k0 < K; k0 += 32) {
            const int g = k0 >> 7;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx  = tid + it * 128;
                const int row  = idx >> 2;
                const int col8 = (idx & 3) * 8;
                const int gk   = k0 + col8;
                const int gm   = m0 + row;
                const int gn   = n0 + row;
                if (gm < M && gk < K) {
                    *reinterpret_cast<uint4*>(&sA[row][col8]) =
                        *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)gk);
                } else {
                    *reinterpret_cast<uint4*>(&sA[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (gn < N && gk < K) {
                    const uint2 qw = *reinterpret_cast<const uint2*>(
                        Wq + (size_t)gn * (size_t)K + (size_t)gk);
                    const float sc = bf16_to_f32(Ws[(size_t)gn * (size_t)ng + (size_t)g]);
                    *reinterpret_cast<uint4*>(&sB[row][col8]) = dequant_i8x8_to_u4(qw, sc);
                } else {
                    *reinterpret_cast<uint4*>(&sB[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lds_barrier();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ksub = ks * 16 + 8 * h;
                const eg_v8s af0 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sA[wy * 32 + r][ksub]));
                const eg_v8s af1 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sA[wy * 32 + 16 + r][ksub]));
                const eg_v8s bf0 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sB[wx * 32 + r][ksub]));
                const eg_v8s bf1 = __builtin_bit_cast(eg_v8s, *reinterpret_cast<const uint4*>(&sB[wx * 32 + 16 + r][ksub]));
                acc00 = wmma_bf16(af0, bf0, acc00);
                acc01 = wmma_bf16(af0, bf1, acc01);
                acc10 = wmma_bf16(af1, bf0, acc10);
                acc11 = wmma_bf16(af1, bf1, acc11);
            }
            lds_barrier();
        }

        auto store_frag = [&](eg_v8f fg, int mb, int gn) __attribute__((always_inline)) {
            if (gn >= N) return;
            if (mb + 0 < M) C[(size_t)(mb + 0) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[0]);
            if (mb + 1 < M) C[(size_t)(mb + 1) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[1]);
            if (mb + 2 < M) C[(size_t)(mb + 2) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[2]);
            if (mb + 3 < M) C[(size_t)(mb + 3) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[3]);
            if (mb + 4 < M) C[(size_t)(mb + 4) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[4]);
            if (mb + 5 < M) C[(size_t)(mb + 5) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[5]);
            if (mb + 6 < M) C[(size_t)(mb + 6) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[6]);
            if (mb + 7 < M) C[(size_t)(mb + 7) * (size_t)N + (size_t)gn] = f32_to_bf16(fg[7]);
        };
        const int gn0 = n0 + wx * 32 + r;
        const int gn1 = gn0 + 16;
        const int mb0 = m0 + wy * 32 + 8 * h;
        const int mb1 = mb0 + 16;
        store_frag(acc00, mb0, gn0);
        store_frag(acc10, mb1, gn0);
        store_frag(acc01, mb0, gn1);
        store_frag(acc11, mb1, gn1);
    }
}

template <class CH>
__global__ __launch_bounds__(kWmmaThr) void nemo_engram_wmma_tiled_q8g128_kernel(
    const uint16_t* __restrict__ A, const int8_t* __restrict__ Wq,
    const uint16_t* __restrict__ Ws, uint16_t* __restrict__ C, int M, int K, int N) {
    if constexpr (CH::on) r4d_chain_wait();
    wmma_tiled_q8g128_body(A, Wq, Ws, C, M, K, N);
    if constexpr (CH::on) r4d_chain_done();
}

/* ================================ Stage 4: Wide-Residual Read + Fused Sparse Gate + Write */

__device__ __forceinline__ float exact_sigmoid_f32(float z) {
    if (z >= 88.0f) return 1.0f;
    if (z <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t v2, float scale_f) {
    return bf16x2_rne_nan(scale_f * bf16w_lo(v2), scale_f * bf16w_hi(v2));
}

__device__ __forceinline__ uint32_t add_wscaled_bf16x2(uint32_t s2, uint32_t u2, float ww_f) {
    const float d_lo = bf16_to_f32(f32_to_bf16(ww_f * bf16w_lo(u2)));
    const float d_hi = bf16_to_f32(f32_to_bf16(ww_f * bf16w_hi(u2)));
    return bf16x2_rne_nan(bf16w_lo(s2) + d_lo, bf16w_hi(s2) + d_hi);
}

template <bool VEC8>
__device__ __forceinline__ void gate_wres_update_body(
    uint16_t* __restrict__ S, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k,
    const float* __restrict__ norm_h, const float* __restrict__ norm_k,
    const uint8_t* __restrict__ valid,
    uint32_t M, uint32_t D, uint32_t streams, uint32_t s_ld,
    float eps, float inv_sqrt_d, float gate_bias, float tau, float alpha_gamma, WresCoefs wc) {
    __shared__ float s_h[kNormWaves];
    __shared__ float s_k[kNormWaves];
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const float    inv_d = 1.0f / (float)D;

    for (uint32_t m = blockIdx.x; m < M; m += gridDim.x) {
        if (valid[m] == 0u) continue;
        uint16_t* const       sr = S + (size_t)m * (size_t)s_ld;
        const uint16_t* const vr = v + (size_t)m * (size_t)D;
        const uint16_t* const kr = k + (size_t)m * (size_t)D;

        if constexpr (VEC8) {
            const uint32_t n8 = D >> 3;
            const uint4* const  v4  = reinterpret_cast<const uint4*>(vr);
            const uint4* const  k4  = reinterpret_cast<const uint4*>(kr);
            const float4* const nh4 = reinterpret_cast<const float4*>(norm_h);
            const float4* const nk4 = reinterpret_cast<const float4*>(norm_k);

            uint4 rh[kNormMaxRegVec];
            uint4 rk[kNormMaxRegVec];
            float ssh = 0.0f, ssk = 0.0f;
#pragma unroll
            for (uint32_t idx = 0u; idx < kNormMaxRegVec; ++idx) {
                const uint32_t c = tid + idx * kNormThr;
                if (c < n8) {
                    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                    float h4 = 0.0f, h5 = 0.0f, h6 = 0.0f, h7 = 0.0f;
#pragma unroll
                    for (uint32_t st = 0u; st < (uint32_t)kMaxStreams; ++st) {
                        if (st < streams) {
                            const float rw = wc.r_w[st];
                            const uint4 sv = reinterpret_cast<const uint4*>(sr + (size_t)st * (size_t)D)[c];
                            h0 = fmaf(rw, bf16w_lo(sv.x), h0); h1 = fmaf(rw, bf16w_hi(sv.x), h1);
                            h2 = fmaf(rw, bf16w_lo(sv.y), h2); h3 = fmaf(rw, bf16w_hi(sv.y), h3);
                            h4 = fmaf(rw, bf16w_lo(sv.z), h4); h5 = fmaf(rw, bf16w_hi(sv.z), h5);
                            h6 = fmaf(rw, bf16w_lo(sv.w), h6); h7 = fmaf(rw, bf16w_hi(sv.w), h7);
                        }
                    }
                    const uint4 hv = make_uint4(bf16x2_rne_nan(h0, h1), bf16x2_rne_nan(h2, h3),
                                                bf16x2_rne_nan(h4, h5), bf16x2_rne_nan(h6, h7));
                    const uint4 kv = k4[c];
                    rh[idx] = hv;
                    rk[idx] = kv;

                    const float hx0 = bf16w_lo(hv.x), hx1 = bf16w_hi(hv.x);
                    const float hx2 = bf16w_lo(hv.y), hx3 = bf16w_hi(hv.y);
                    const float hx4 = bf16w_lo(hv.z), hx5 = bf16w_hi(hv.z);
                    const float hx6 = bf16w_lo(hv.w), hx7 = bf16w_hi(hv.w);
                    ssh = fmaf(hx0, hx0, ssh); ssh = fmaf(hx1, hx1, ssh);
                    ssh = fmaf(hx2, hx2, ssh); ssh = fmaf(hx3, hx3, ssh);
                    ssh = fmaf(hx4, hx4, ssh); ssh = fmaf(hx5, hx5, ssh);
                    ssh = fmaf(hx6, hx6, ssh); ssh = fmaf(hx7, hx7, ssh);

                    const float kx0 = bf16w_lo(kv.x), kx1 = bf16w_hi(kv.x);
                    const float kx2 = bf16w_lo(kv.y), kx3 = bf16w_hi(kv.y);
                    const float kx4 = bf16w_lo(kv.z), kx5 = bf16w_hi(kv.z);
                    const float kx6 = bf16w_lo(kv.w), kx7 = bf16w_hi(kv.w);
                    ssk = fmaf(kx0, kx0, ssk); ssk = fmaf(kx1, kx1, ssk);
                    ssk = fmaf(kx2, kx2, ssk); ssk = fmaf(kx3, kx3, ssk);
                    ssk = fmaf(kx4, kx4, ssk); ssk = fmaf(kx5, kx5, ssk);
                    ssk = fmaf(kx6, kx6, ssk); ssk = fmaf(kx7, kx7, ssk);
                }
            }
            ssh = r4d_wave_sum(ssh);
            ssk = r4d_wave_sum(ssk);
            if (lane == 0u) {
                s_h[wave] = ssh;
                s_k[wave] = ssk;
            }
            lds_barrier();
            float tot_h = 0.0f, tot_k = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) {
                tot_h += s_h[w];
                tot_k += s_k[w];
            }
            const float inv_h = rsqrtf(tot_h * inv_d + eps);
            const float inv_k = rsqrtf(tot_k * inv_d + eps);

            float dot = 0.0f;
#pragma unroll
            for (uint32_t idx = 0u; idx < kNormMaxRegVec; ++idx) {
                const uint32_t c = tid + idx * kNormThr;
                if (c < n8) {
                    const uint4  hv  = rh[idx];
                    const uint4  kv  = rk[idx];
                    const float4 nh0 = nh4[c * 2u + 0u], nh1 = nh4[c * 2u + 1u];
                    const float4 nk0 = nk4[c * 2u + 0u], nk1 = nk4[c * 2u + 1u];
                    dot = fmaf((bf16w_lo(hv.x) * inv_h) * nh0.x, (bf16w_lo(kv.x) * inv_k) * nk0.x, dot);
                    dot = fmaf((bf16w_hi(hv.x) * inv_h) * nh0.y, (bf16w_hi(kv.x) * inv_k) * nk0.y, dot);
                    dot = fmaf((bf16w_lo(hv.y) * inv_h) * nh0.z, (bf16w_lo(kv.y) * inv_k) * nk0.z, dot);
                    dot = fmaf((bf16w_hi(hv.y) * inv_h) * nh0.w, (bf16w_hi(kv.y) * inv_k) * nk0.w, dot);
                    dot = fmaf((bf16w_lo(hv.z) * inv_h) * nh1.x, (bf16w_lo(kv.z) * inv_k) * nk1.x, dot);
                    dot = fmaf((bf16w_hi(hv.z) * inv_h) * nh1.y, (bf16w_hi(kv.z) * inv_k) * nk1.y, dot);
                    dot = fmaf((bf16w_lo(hv.w) * inv_h) * nh1.z, (bf16w_lo(kv.w) * inv_k) * nk1.z, dot);
                    dot = fmaf((bf16w_hi(hv.w) * inv_h) * nh1.w, (bf16w_hi(kv.w) * inv_k) * nk1.w, dot);
                }
            }
            dot = r4d_wave_sum(dot);
            lds_barrier();
            if (lane == 0u) s_h[wave] = dot;
            lds_barrier();
            float tot_dot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) tot_dot += s_h[w];

            const float z = fmaf(tot_dot, inv_sqrt_d, gate_bias);
            const float g = exact_sigmoid_f32(z) - tau;
            if (g > 0.0f) {
                const float scale_f = bf16_to_f32(f32_to_bf16(alpha_gamma * g));
                for (uint32_t c = tid; c < n8; c += kNormThr) {
                    const uint4 vv = v4[c];
                    const uint4 uv = make_uint4(
                        scale_bf16x2(vv.x, scale_f), scale_bf16x2(vv.y, scale_f),
                        scale_bf16x2(vv.z, scale_f), scale_bf16x2(vv.w, scale_f));
#pragma unroll
                    for (uint32_t st = 0u; st < (uint32_t)kMaxStreams; ++st) {
                        if (st < streams) {
                            const float ww = wc.w_w[st];
                            uint4* const s4 = reinterpret_cast<uint4*>(sr + (size_t)st * (size_t)D);
                            const uint4 sv = s4[c];
                            s4[c] = make_uint4(
                                add_wscaled_bf16x2(sv.x, uv.x, ww), add_wscaled_bf16x2(sv.y, uv.y, ww),
                                add_wscaled_bf16x2(sv.z, uv.z, ww), add_wscaled_bf16x2(sv.w, uv.w, ww));
                        }
                    }
                }
            }
        } else {
            float ssh = 0.0f, ssk = 0.0f;
            for (uint32_t c = tid; c < D; c += kNormThr) {
                float hsum = 0.0f;
                for (uint32_t st = 0u; st < streams; ++st)
                    hsum = fmaf(wc.r_w[st], bf16_to_f32(sr[(size_t)st * (size_t)D + c]), hsum);
                const float hf = bf16_to_f32(f32_to_bf16(hsum));
                const float kf = bf16_to_f32(kr[c]);
                ssh = fmaf(hf, hf, ssh);
                ssk = fmaf(kf, kf, ssk);
            }
            ssh = r4d_wave_sum(ssh);
            ssk = r4d_wave_sum(ssk);
            if (lane == 0u) {
                s_h[wave] = ssh;
                s_k[wave] = ssk;
            }
            lds_barrier();
            float tot_h = 0.0f, tot_k = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) {
                tot_h += s_h[w];
                tot_k += s_k[w];
            }
            const float inv_h = rsqrtf(tot_h * inv_d + eps);
            const float inv_k = rsqrtf(tot_k * inv_d + eps);

            float dot = 0.0f;
            for (uint32_t c = tid; c < D; c += kNormThr) {
                float hsum = 0.0f;
                for (uint32_t st = 0u; st < streams; ++st)
                    hsum = fmaf(wc.r_w[st], bf16_to_f32(sr[(size_t)st * (size_t)D + c]), hsum);
                const float hf = bf16_to_f32(f32_to_bf16(hsum));
                const float hn = (hf * inv_h) * norm_h[c];
                const float kn = (bf16_to_f32(kr[c]) * inv_k) * norm_k[c];
                dot = fmaf(hn, kn, dot);
            }
            dot = r4d_wave_sum(dot);
            lds_barrier();
            if (lane == 0u) s_h[wave] = dot;
            lds_barrier();
            float tot_dot = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < kNormWaves; ++w) tot_dot += s_h[w];

            const float z = fmaf(tot_dot, inv_sqrt_d, gate_bias);
            const float g = exact_sigmoid_f32(z) - tau;
            if (g > 0.0f) {
                const float scale_f = bf16_to_f32(f32_to_bf16(alpha_gamma * g));
                for (uint32_t c = tid; c < D; c += kNormThr) {
                    const float u = bf16_to_f32(f32_to_bf16(scale_f * bf16_to_f32(vr[c])));
                    for (uint32_t st = 0u; st < streams; ++st) {
                        const float du = bf16_to_f32(f32_to_bf16(wc.w_w[st] * u));
                        uint16_t& dst = sr[(size_t)st * (size_t)D + c];
                        dst = f32_to_bf16(bf16_to_f32(dst) + du);
                    }
                }
            }
        }
        if (m + gridDim.x < M) lds_barrier();
    }
}

template <bool VEC8, class CH>
__global__ __launch_bounds__(kNormThr) void nemo_engram_gate_wres_update_kernel(
    uint16_t* __restrict__ S, const uint16_t* __restrict__ v, const uint16_t* __restrict__ k,
    const float* __restrict__ norm_h, const float* __restrict__ norm_k,
    const uint8_t* __restrict__ valid,
    uint32_t M, uint32_t D, uint32_t streams, uint32_t s_ld,
    float eps, float inv_sqrt_d, float gate_bias, float tau, float alpha_gamma, WresCoefs wc) {
    if constexpr (CH::on) r4d_chain_wait();
    gate_wres_update_body<VEC8>(S, v, k, norm_h, norm_k, valid,
                                M, D, streams, s_ld, eps, inv_sqrt_d,
                                gate_bias, tau, alpha_gamma, wc);
    if constexpr (CH::on) r4d_chain_done();
}

/* ======================================================== linear dispatch helpers */

static int emit_linear_bf16(RadStream stream, const uint16_t* X, const uint16_t* W, uint16_t* Y,
                            int M, int K, int N, bool chain) {
    const bool unbounded = chain_unbounded();
    const bool vec8      = ((K & 7) == 0) && rad_ptr_aligned(X, 16) && rad_ptr_aligned(W, 16);
    const bool k16       = ((K & 15) == 0);

    if (M <= 4) {
        const uint32_t nb0 = (uint32_t)((N + (int)kGemvWaves - 1) / (int)kGemvWaves);
        const uint32_t cap = (chain && !unbounded) ? kGemvChainMaxBl : kGemvPlainMaxBl;
        const uint32_t nb  = nb0 < 1u ? 1u : (nb0 > cap ? cap : nb0);
#define EMIT_GV(MF_, V8_, CH_)                                                                 \
        R4D_EMIT(stream, (nemo_engram_gemv_bf16_kernel<MF_, V8_, CH_>),                        \
                 dim3(nb), dim3(kGemvThr), 0, X, W, Y, K, N)
#define DISP_GV(MF_)                                                                           \
        if (vec8) return chain ? EMIT_GV(MF_, true, r4dchain)  : EMIT_GV(MF_, true, R4dUnchained); \
        return           chain ? EMIT_GV(MF_, false, r4dchain) : EMIT_GV(MF_, false, R4dUnchained);
        switch (M) {
            case 1: DISP_GV(1);
            case 2: DISP_GV(2);
            case 3: DISP_GV(3);
            default: DISP_GV(4);
        }
#undef DISP_GV
#undef EMIT_GV
    }

    if (k16 && M <= 64) {
        const bool fast16    = rad_ptr_aligned(X, 16) && rad_ptr_aligned(W, 16);
        const uint32_t ntile = (uint32_t)((N + 15) / 16);
        const uint32_t nb0   = (ntile + kWmmaWaves - 1u) / kWmmaWaves;
        const uint32_t nb    = (chain && !unbounded)
            ? (nb0 < kWmmaChainMaxBl ? nb0 : kWmmaChainMaxBl)
            : r4d_cliff_rows(nb0 < 1u ? 1u : nb0, 1u, kWmmaWaves);
        const int mt = (M + 15) / 16;
#define EMIT_WS(MT_, F16_, CH_)                                                                \
        R4D_EMIT(stream, (nemo_engram_wmma_small_bf16_kernel<MT_, F16_, CH_>),                 \
                 dim3(nb), dim3(kWmmaThr), 0, X, W, Y, M, K, N)
#define DISP_WS(MT_)                                                                           \
        if (fast16) return chain ? EMIT_WS(MT_, true, r4dchain)  : EMIT_WS(MT_, true, R4dUnchained); \
        return             chain ? EMIT_WS(MT_, false, r4dchain) : EMIT_WS(MT_, false, R4dUnchained);
        switch (mt) {
            case 1: DISP_WS(1);
            case 2: DISP_WS(2);
            case 3: DISP_WS(3);
            default: DISP_WS(4);
        }
#undef DISP_WS
#undef EMIT_WS
    }

    if (k16 && rad_ptr_aligned(X, 16) && rad_ptr_aligned(W, 16)) {
        const uint32_t mtiles = (uint32_t)((M + 63) / 64);
        const uint32_t ntiles = (uint32_t)((N + 63) / 64);
        const uint32_t total  = mtiles * ntiles;
        const uint32_t cap    = (chain && !unbounded) ? kWmmaChainMaxBl : kWmmaPlainMaxBl;
        const uint32_t nb     = total < 1u ? 1u : (total > cap ? cap : total);
        return chain
            ? R4D_EMIT(stream, (nemo_engram_wmma_tiled_bf16_kernel<r4dchain>),
                       dim3(nb), dim3(kWmmaThr), 0, X, W, Y, M, K, N)
            : R4D_EMIT(stream, (nemo_engram_wmma_tiled_bf16_kernel<R4dUnchained>),
                       dim3(nb), dim3(kWmmaThr), 0, X, W, Y, M, K, N);
    }

    const uint32_t total_w = (uint32_t)((M * N + (int)kGemvWaves - 1) / (int)kGemvWaves);
    const uint32_t cap     = (chain && !unbounded) ? kGemvChainMaxBl : kGemvPlainMaxBl;
    const uint32_t nb      = total_w < 1u ? 1u : (total_w > cap ? cap : total_w);
    return chain
        ? R4D_EMIT(stream, (nemo_engram_gemm_generic_bf16_kernel<r4dchain>),
                   dim3(nb), dim3(kGemvThr), 0, X, W, Y, M, K, N)
        : R4D_EMIT(stream, (nemo_engram_gemm_generic_bf16_kernel<R4dUnchained>),
                   dim3(nb), dim3(kGemvThr), 0, X, W, Y, M, K, N);
}

static int emit_linear_q8g128(RadStream stream, const uint16_t* X, const int8_t* Wq,
                              const uint16_t* Ws, uint16_t* Y, int M, int K, int N, bool chain) {
    const bool unbounded = chain_unbounded();
    if ((K & 127) != 0 || !rad_ptr_aligned(X, 16) || !rad_ptr_aligned(Wq, 16))
        return R4D_NO(RAD_E_SHAPE);

    if (M <= 4) {
        const uint32_t nb0 = (uint32_t)((N + (int)kGemvWaves - 1) / (int)kGemvWaves);
        const uint32_t cap = (chain && !unbounded) ? kGemvChainMaxBl : kGemvPlainMaxBl;
        const uint32_t nb  = nb0 < 1u ? 1u : (nb0 > cap ? cap : nb0);
#define EMIT_QGV(MF_, CH_)                                                                     \
        R4D_EMIT(stream, (nemo_engram_gemv_q8g128_kernel<MF_, CH_>),                           \
                 dim3(nb), dim3(kGemvThr), 0, X, Wq, Ws, Y, K, N)
#define DISP_QGV(MF_)                                                                          \
        return chain ? EMIT_QGV(MF_, r4dchain) : EMIT_QGV(MF_, R4dUnchained);
        switch (M) {
            case 1: DISP_QGV(1);
            case 2: DISP_QGV(2);
            case 3: DISP_QGV(3);
            default: DISP_QGV(4);
        }
#undef DISP_QGV
#undef EMIT_QGV
    }

    if (M <= 64) {
        const uint32_t ntile = (uint32_t)((N + 15) / 16);
        const uint32_t nb0   = (ntile + kWmmaWaves - 1u) / kWmmaWaves;
        const uint32_t nb    = (chain && !unbounded)
            ? (nb0 < kWmmaChainMaxBl ? nb0 : kWmmaChainMaxBl)
            : r4d_cliff_rows(nb0 < 1u ? 1u : nb0, 1u, kWmmaWaves);
        const int mt = (M + 15) / 16;
#define EMIT_QWS(MT_, CH_)                                                                     \
        R4D_EMIT(stream, (nemo_engram_wmma_small_q8g128_kernel<MT_, CH_>),                     \
                 dim3(nb), dim3(kWmmaThr), 0, X, Wq, Ws, Y, M, K, N)
#define DISP_QWS(MT_)                                                                          \
        return chain ? EMIT_QWS(MT_, r4dchain) : EMIT_QWS(MT_, R4dUnchained);
        switch (mt) {
            case 1: DISP_QWS(1);
            case 2: DISP_QWS(2);
            case 3: DISP_QWS(3);
            default: DISP_QWS(4);
        }
#undef DISP_QWS
#undef EMIT_QWS
    }

    const uint32_t mtiles = (uint32_t)((M + 63) / 64);
    const uint32_t ntiles = (uint32_t)((N + 63) / 64);
    const uint32_t total  = mtiles * ntiles;
    const uint32_t cap    = (chain && !unbounded) ? kWmmaChainMaxBl : kWmmaPlainMaxBl;
    const uint32_t nb     = total < 1u ? 1u : (total > cap ? cap : total);
    return chain
        ? R4D_EMIT(stream, (nemo_engram_wmma_tiled_q8g128_kernel<r4dchain>),
                   dim3(nb), dim3(kWmmaThr), 0, X, Wq, Ws, Y, M, K, N)
        : R4D_EMIT(stream, (nemo_engram_wmma_tiled_q8g128_kernel<R4dUnchained>),
                   dim3(nb), dim3(kWmmaThr), 0, X, Wq, Ws, Y, M, K, N);
}

static inline int64_t scratch_bytes_for(int64_t cm, int64_t d_engram, int64_t d_model) {
    const int64_t b_en = align256(cm * d_engram * 2LL);
    const int64_t b_v  = align256(cm * d_model  * 2LL);
    const int64_t b_k  = align256(cm * d_model  * 2LL);
    return b_en + b_v + b_k;
}

static inline int64_t max_m_from_args(const RadArgs* a) {
    if (!a) return kChunkM;
    for (int i = 0; i < a->n_p; ++i) {
        if (!a->p[i].key || std::strcmp(a->p[i].key, "M") != 0) continue;
        if (a->p[i].kind == RAD_P_RANGE && a->p[i].ihi > 0) return a->p[i].ihi;
        if (a->p[i].kind == RAD_P_INT   && a->p[i].ival > 0) return a->p[i].ival;
    }
    return kChunkM;
}

}  /* namespace nemo_engram_gpu */

/* ================================================================ ABI 52 C entrypoints */

extern "C" int r4d_rad_nemo_engram_init(const RadParam* p, int n_p, int rank, int world_size,
                                        void** out_inst) {
    (void)rank;
    (void)world_size;
    if (!p || !out_inst) return R4D_NO(RAD_E_INVAL);
    *out_inst = nullptr;

    const int64_t d_engram = rad_param_geti(p, n_p, "d_engram", 0);
    const int64_t d_model  = rad_param_geti(p, n_p, "d_model", 0);
    const int64_t streams  = rad_param_geti(p, n_p, "streams", 3);
    const char*   adapter  = r4d_pgets(p, n_p, "adapter");
    if (d_engram < 1 || d_model < 1 || streams < 1 || streams > nemo_engram_gpu::kMaxStreams ||
        !adapter || !*adapter)
        return R4D_NO(RAD_E_INVAL);

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    nemo_engram_gpu::AdapterCacheKey key{ dev, nemo_engram_gpu::canonicalize_path(adapter) };
    std::lock_guard<std::mutex> lk(nemo_engram_gpu::g_cache_mu);
    auto it = nemo_engram_gpu::g_cache.find(key);
    nemo_engram_gpu::AdapterDevEntry* ent = nullptr;
    if (it != nemo_engram_gpu::g_cache.end()) {
        ent = it->second;
        if (ent->d_engram != d_engram || ent->d_model != d_model || ent->streams != streams)
            return R4D_NO(RAD_E_SHAPE);
        ++ent->refs;
    } else {
        const int rc = nemo_engram_gpu::load_adapter_to_device(
            key.path, dev, d_engram, d_model, streams, &ent);
        if (rc != RAD_OK) return rc;
        nemo_engram_gpu::g_cache[key] = ent;
    }

    nemo_engram_gpu::NemoEngramInst* inst = new (std::nothrow) nemo_engram_gpu::NemoEngramInst();
    if (!inst) {
        --ent->refs;
        if (ent->refs == 0) {
            (void)hipFree(ent->dev_blob);
            nemo_engram_gpu::g_cache.erase(key);
            delete ent;
        }
        return R4D_NO(RAD_E_NOMEM);
    }
    inst->key   = std::move(key);
    inst->entry = ent;
    *out_inst   = inst;
    return RAD_OK;
}

extern "C" void r4d_rad_nemo_engram_fini(void* raw_inst) {
    if (!raw_inst) return;
    nemo_engram_gpu::NemoEngramInst* inst = static_cast<nemo_engram_gpu::NemoEngramInst*>(raw_inst);
    {
        std::lock_guard<std::mutex> lk(nemo_engram_gpu::g_cache_mu);
        auto it = nemo_engram_gpu::g_cache.find(inst->key);
        if (it != nemo_engram_gpu::g_cache.end() && it->second == inst->entry) {
            nemo_engram_gpu::AdapterDevEntry* ent = it->second;
            --ent->refs;
            if (ent->refs <= 0) {
                int prev_dev = -1;
                const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
                if (!have_prev || prev_dev != ent->device) (void)hipSetDevice(ent->device);
                if (ent->dev_blob) (void)hipFree(ent->dev_blob);
                if (have_prev && prev_dev != ent->device) (void)hipSetDevice(prev_dev);
                nemo_engram_gpu::g_cache.erase(it);
                delete ent;
            }
        }
    }
    delete inst;
}

extern "C" int64_t r4d_rad_nemo_engram_scratch(const RadArgs* a) {
    const int64_t max_m    = nemo_engram_gpu::max_m_from_args(a);
    const int64_t cm       = std::min<int64_t>(std::max<int64_t>(max_m, 1LL),
                                               nemo_engram_gpu::kChunkM);
    const int64_t d_engram = a ? std::max<int64_t>(r4d_geti_or(a, "d_engram", 6144), 1LL) : 6144LL;
    const int64_t d_model  = a ? std::max<int64_t>(r4d_geti_or(a, "d_model", 3072), 1LL)  : 3072LL;
    return nemo_engram_gpu::scratch_bytes_for(cm, d_engram, d_model);
}

extern "C" int r4d_rad_nemo_engram_l1_graft(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    nemo_engram_gpu::NemoEngramInst* inst =
        static_cast<nemo_engram_gpu::NemoEngramInst*>(a->instance);
    if (!inst || !inst->entry || !inst->entry->dev_blob) return R4D_NO(RAD_E_STATE);
    const nemo_engram_gpu::AdapterDevEntry& ad = *inst->entry;

    const RadTensor* ts = r4d_opt(a, 0);
    const RadTensor* te = r4d_opt(a, 1);
    const RadTensor* tv = r4d_opt(a, 2);
    if (!ts || !te || !tv || !ts->data || !te->data || !tv->data) return R4D_NO(RAD_E_INVAL);
    if (ts->dtype != RAD_BF16 || te->dtype != RAD_BF16 || tv->dtype != RAD_U8)
        return R4D_NO(RAD_E_DTYPE);

    const long long d_engram = r4d_geti_or(a, "d_engram", ad.d_engram);
    const long long d_model  = r4d_geti_or(a, "d_model", ad.d_model);
    const long long streams  = r4d_geti_or(a, "streams", ad.streams);
    if (d_engram != ad.d_engram || d_model != ad.d_model || streams != ad.streams)
        return R4D_NO(RAD_E_SHAPE);

    long long Ms = 0, Me = 0;
    const long long s_ld = r4d_rows_pitch(ts, streams * d_model, &Ms);
    const long long e_ld = r4d_rows_pitch(te, d_engram, &Me);
    if (s_ld < 0 || e_ld < 0 || !r4d_contig(tv)) return R4D_NO(RAD_E_STRIDE);
    if (Ms < 1 || Me != Ms || r4d_numel(tv) < Ms) return R4D_NO(RAD_E_SHAPE);

    const float alpha = (float)r4d_getf(a, "alpha", 1.0);
    const float eps   = (float)r4d_getf(a, "eps", 1e-5);
    if (!std::isfinite(alpha) || alpha < 0.0f || !std::isfinite(eps) || eps <= 0.0f)
        return R4D_NO(RAD_E_INVAL);
    if (alpha == 0.0f) return RAD_OK;

    const int64_t chunk_cap = std::min<int64_t>(Ms, nemo_engram_gpu::kChunkM);
    const int64_t need_scr  = nemo_engram_gpu::scratch_bytes_for(chunk_cap, d_engram, d_model);
    if (!a->scratch || a->scratch_bytes < need_scr || !rad_ptr_aligned(a->scratch, 16))
        return R4D_NO(RAD_E_NOMEM);

    const int64_t b_en = nemo_engram_gpu::align256(chunk_cap * d_engram * 2LL);
    const int64_t b_v  = nemo_engram_gpu::align256(chunk_cap * d_model  * 2LL);
    char* scr = static_cast<char*>(a->scratch);
    uint16_t* const d_en = reinterpret_cast<uint16_t*>(scr);
    uint16_t* const d_v  = reinterpret_cast<uint16_t*>(scr + b_en);
    uint16_t* const d_k  = reinterpret_cast<uint16_t*>(scr + b_en + b_v);

    const bool     chain       = r4d_geti_or(a, "chain", 0) != 0;
    const bool     unbounded   = nemo_engram_gpu::chain_unbounded();
    const uint32_t norm_cap    = (chain && !unbounded)
        ? nemo_engram_gpu::kNormChainMaxBl : nemo_engram_gpu::kNormPlainMaxBl;
    const float    inv_sqrt_d  = 1.0f / std::sqrt((float)d_model);
    const float    alpha_gamma = alpha * ad.gamma;

    const bool e_vec8 = ((d_engram & 7LL) == 0LL) && ((e_ld & 7LL) == 0LL) &&
                        d_engram <= (long long)(nemo_engram_gpu::kNormThr *
                                                nemo_engram_gpu::kNormMaxRegVec * 8u) &&
                        rad_ptr_aligned(te->data, 16) && rad_ptr_aligned(ad.d_norm_e, 16);
    const bool s_vec8 = ((d_model & 7LL) == 0LL) && ((s_ld & 7LL) == 0LL) &&
                        d_model <= (long long)(nemo_engram_gpu::kNormThr *
                                               nemo_engram_gpu::kNormMaxRegVec * 8u) &&
                        rad_ptr_aligned(ts->data, 16) && rad_ptr_aligned(ad.d_norm_h, 16) &&
                        rad_ptr_aligned(ad.d_norm_k, 16);

    uint16_t*       s_base = static_cast<uint16_t*>(ts->data);
    const uint16_t* e_base = static_cast<const uint16_t*>(te->data);
    const uint8_t*  v_base = static_cast<const uint8_t*>(tv->data);

    for (int64_t r0 = 0; r0 < Ms; r0 += chunk_cap) {
        const int64_t  cm   = std::min<int64_t>(chunk_cap, Ms - r0);
        const uint32_t nblk = (uint32_t)std::min<int64_t>(cm, (int64_t)norm_cap);

        uint16_t* const       sc = s_base + (size_t)r0 * (size_t)s_ld;
        const uint16_t* const ec = e_base + (size_t)r0 * (size_t)e_ld;
        const uint8_t* const  vc = v_base + (size_t)r0;

        /* 1. e_n = valid ? RMSNorm(e_in, norm_e_f32, eps) : 0 */
        int rc = RAD_OK;
        if (e_vec8) {
            rc = chain
                ? R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_rms_norm_e_kernel<true, r4dchain>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           ec, ad.d_norm_e, vc, d_en,
                           (uint32_t)cm, (uint32_t)d_engram, (uint32_t)e_ld, eps)
                : R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_rms_norm_e_kernel<true, R4dUnchained>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           ec, ad.d_norm_e, vc, d_en,
                           (uint32_t)cm, (uint32_t)d_engram, (uint32_t)e_ld, eps);
        } else {
            rc = chain
                ? R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_rms_norm_e_kernel<false, r4dchain>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           ec, ad.d_norm_e, vc, d_en,
                           (uint32_t)cm, (uint32_t)d_engram, (uint32_t)e_ld, eps)
                : R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_rms_norm_e_kernel<false, R4dUnchained>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           ec, ad.d_norm_e, vc, d_en,
                           (uint32_t)cm, (uint32_t)d_engram, (uint32_t)e_ld, eps);
        }
        if (rc != RAD_OK) return rc;

        /* 2 & 3. v = e_n @ W_val^T, k = e_n @ W_key^T (BF16 or Q8_0 g128) */
        if (ad.is_q8) {
            rc = nemo_engram_gpu::emit_linear_q8g128(
                stream, d_en, ad.d_wv_q, ad.d_wv_s, d_v, (int)cm, (int)d_engram, (int)d_model, chain);
            if (rc != RAD_OK) return rc;
            rc = nemo_engram_gpu::emit_linear_q8g128(
                stream, d_en, ad.d_wk_q, ad.d_wk_s, d_k, (int)cm, (int)d_engram, (int)d_model, chain);
            if (rc != RAD_OK) return rc;
        } else {
            rc = nemo_engram_gpu::emit_linear_bf16(
                stream, d_en, ad.d_w_val, d_v, (int)cm, (int)d_engram, (int)d_model, chain);
            if (rc != RAD_OK) return rc;
            rc = nemo_engram_gpu::emit_linear_bf16(
                stream, d_en, ad.d_w_key, d_k, (int)cm, (int)d_engram, (int)d_model, chain);
            if (rc != RAD_OK) return rc;
        }

        /* 4. Fused wide-residual read + F32 RMSNorm sparse gate + wide-residual write */
        if (s_vec8) {
            rc = chain
                ? R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_gate_wres_update_kernel<true, r4dchain>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           sc, d_v, d_k, ad.d_norm_h, ad.d_norm_k, vc,
                           (uint32_t)cm, (uint32_t)d_model, (uint32_t)streams, (uint32_t)s_ld,
                           eps, inv_sqrt_d, ad.gate_bias, ad.tau, alpha_gamma, ad.coefs)
                : R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_gate_wres_update_kernel<true, R4dUnchained>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           sc, d_v, d_k, ad.d_norm_h, ad.d_norm_k, vc,
                           (uint32_t)cm, (uint32_t)d_model, (uint32_t)streams, (uint32_t)s_ld,
                           eps, inv_sqrt_d, ad.gate_bias, ad.tau, alpha_gamma, ad.coefs);
        } else {
            rc = chain
                ? R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_gate_wres_update_kernel<false, r4dchain>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           sc, d_v, d_k, ad.d_norm_h, ad.d_norm_k, vc,
                           (uint32_t)cm, (uint32_t)d_model, (uint32_t)streams, (uint32_t)s_ld,
                           eps, inv_sqrt_d, ad.gate_bias, ad.tau, alpha_gamma, ad.coefs)
                : R4D_EMIT(stream, (nemo_engram_gpu::nemo_engram_gate_wres_update_kernel<false, R4dUnchained>),
                           dim3(nblk), dim3(nemo_engram_gpu::kNormThr), 0,
                           sc, d_v, d_k, ad.d_norm_h, ad.d_norm_k, vc,
                           (uint32_t)cm, (uint32_t)d_model, (uint32_t)streams, (uint32_t)s_ld,
                           eps, inv_sqrt_d, ad.gate_bias, ad.tau, alpha_gamma, ad.coefs);
        }
        if (rc != RAD_OK) return rc;
    }

    return RAD_OK;
}
