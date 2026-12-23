// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* rad_engram_l1_common.h -- architecture-agnostic host-side Layer-1 Sparse Engram Graft runtime
 * (clean-room C++20, zero HIP dependency, 100% host-testable).
 *
 * Supports Muse-Glimmer (o200k), NemoChonk Nano-95B / Flash-422B (Tekken v15), and future
 * SentencePiece models (Gemma 4):
 *   - Minimal streaming JSON cursor (RFC 8259 with UTF-16 surrogate pair decoding)
 *   - Safetensors adapter validator for single-stream (layer1.engram_graft) and wide-residual
 *     (block0_post.engram_graft) adapters in BF16 or Q8_0 g128 (I8 weight + BF16/F16/F32 scale)
 *   - Recipient vocab loader for .rad v2, HuggingFace tokenizer.json (ByteLevel or SentencePiece
 *     U+2581 / <0xXX>), and Mistral tekken.json, with configurable min_normal_token_id masking
 *   - RFC 3629 CausalUtf8Bridge with configurable suffix window (default 64 B, 256 B parity)
 *   - Exact DeepSeek-V4.1 ByteLevel BPE donor tokenizer with sharded lock-light piece cache
 *   - Exact 24-head Layer-1 Hasher (Euclidean modulo + opt-in SplitMix64 within-bucket shuffle)
 *   - O(1) pread or zero-syscall RAM-resident mmap + madvise(MADV_WILLNEED) FP8 E4M3/UE8M0 reader
 *   - Sharded thread-safe LRU cache and persistent 8-thread parallel I/O worker pool
 *   - Built-in Goal-5 compressed-table quality simulator (sim_qbits in {0, 2, 3, 4}, g64 symmetric)
 *   - Per-seq_id causal token history with 32-entry snapshot ring for speculative rollback,
 *     tree verify (spec_parent), chunked prefill, and multi-sequence batching
 *   - Persistent single-slot AsyncBatchRunner to overlap CPU lookup with GPU Block 0
 */
#ifndef RAD_ENGRAM_L1_COMMON_H
#define RAD_ENGRAM_L1_COMMON_H

#include "rad_engram_l1_ucd.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engram_l1 {

/* ===================================================================== IEEE RTNE f32 <-> bf16 */

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u | 0x00400000u) >> 16);
    const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        const float v = std::ldexp((float)mant, -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        const uint32_t u = (sign << 31) | 0x7F800000u | (mant << 13);
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof f);
        return f;
    }
    const uint32_t u = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline uint16_t f32_to_f16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t mag  = u & 0x7FFFFFFFu;
    if (mag >= 0x7F800000u) {
        return (uint16_t)(sign | ((mag > 0x7F800000u) ? 0x7E00u : 0x7C00u));
    }
    if (mag >= 0x477FE000u) return (uint16_t)(sign | 0x7BFFu);  /* clamp finite max 65504 */
    if (mag < 0x38800000u) {
        /* Subnormal or zero in binary16. */
        const int shift = 113 - (int)(mag >> 23);
        if (shift > 24) return sign;
        const uint32_t m = (mag & 0x007FFFFFu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = (m & (round_bit - 1u)) != 0u ? 1u : 0u;
        uint32_t mant = m >> shift;
        if ((m & round_bit) && (sticky || (mant & 1u))) ++mant;
        return (uint16_t)(sign | (uint16_t)mant);
    }
    const uint32_t exp = ((mag >> 23) - 112u) << 10;
    const uint32_t rem = mag & 0x00001FFFu;
    uint32_t bits = exp | ((mag >> 13) & 0x03FFu);
    if (rem > 0x1000u || (rem == 0x1000u && (bits & 1u))) ++bits;
    return (uint16_t)(sign | (uint16_t)bits);
}

/* ======================================================================= file / pread helpers */

inline bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t got = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (got <= 0) return false;
        done += (size_t)got;
    }
    return true;
}

inline bool read_file_all(const std::string& path, std::string* out, std::string* err = nullptr) {
    out->clear();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open file: " + path;
        return false;
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        if (err) *err = "fseek failed: " + path;
        return false;
    }
    const long sz = std::ftell(f);
    if (sz < 0) {
        std::fclose(f);
        if (err) *err = "ftell failed: " + path;
        return false;
    }
    std::rewind(f);
    out->resize((size_t)sz);
    if (sz > 0 && std::fread(out->data(), 1, (size_t)sz, f) != (size_t)sz) {
        std::fclose(f);
        out->clear();
        if (err) *err = "short read: " + path;
        return false;
    }
    std::fclose(f);
    return true;
}

inline bool file_exists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

inline std::string path_join(const std::string& dir, const std::string& rel) {
    if (dir.empty()) return rel;
    if (dir.back() == '/') return dir + rel;
    return dir + "/" + rel;
}

inline std::string path_dirname(const std::string& p) {
    const size_t slash = p.find_last_of('/');
    return (slash == std::string::npos) ? std::string(".") : p.substr(0, slash);
}

/* ===================================================================== minimal JSON cursor */

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back((char)cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char)(0xE0u | (cp >> 12)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char)(0xF0u | (cp >> 18)));
        out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

/* Decode one UTF-8 codepoint at s[pos]; advances pos. Returns 0xFFFD on malformed byte. */
inline uint32_t decode_utf8_next(std::string_view s, size_t& pos) {
    const uint8_t b0 = (uint8_t)s[pos++];
    if (b0 <= 0x7Fu) return b0;
    if ((b0 & 0xE0u) == 0xC0u && pos < s.size()) {
        const uint8_t b1 = (uint8_t)s[pos];
        if ((b1 & 0xC0u) == 0x80u) {
            ++pos;
            return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 1 < s.size()) {
        const uint8_t b1 = (uint8_t)s[pos];
        const uint8_t b2 = (uint8_t)s[pos + 1];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            pos += 2;
            return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) |
                   (uint32_t)(b2 & 0x3Fu);
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 2 < s.size()) {
        const uint8_t b1 = (uint8_t)s[pos];
        const uint8_t b2 = (uint8_t)s[pos + 1];
        const uint8_t b3 = (uint8_t)s[pos + 2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            pos += 3;
            return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                   ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        }
    }
    return 0xFFFDu;
}

class JsonCursor {
public:
    explicit JsonCursor(std::string_view src) : s_(src), p_(0) {}

    void skip_ws() {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
            else break;
        }
    }

    char peek() {
        skip_ws();
        return p_ < s_.size() ? s_[p_] : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (p_ + 4 > s_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (!consume('"')) return false;
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                const char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                                p_ += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                return false;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            return false;
                        }
                        append_utf8(out, cp);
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
        skip_ws();
        if (p_ >= s_.size()) return false;
        const size_t start = p_;
        if (s_[p_] == '-') ++p_;
        if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') return false;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        std::string tmp(s_.substr(start, p_ - start));
        char* end = nullptr;
        const long long v = std::strtoll(tmp.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = (int64_t)v;
        return true;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] < '0' || s_[p_] > '9') return false;
        const size_t start = p_;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        std::string tmp(s_.substr(start, p_ - start));
        char* end = nullptr;
        const unsigned long long v = std::strtoull(tmp.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = (uint64_t)v;
        return true;
    }

    bool parse_f64(double& out) {
        skip_ws();
        if (p_ >= s_.size()) return false;
        const size_t start = p_;
        if (s_[p_] == '-') ++p_;
        while (p_ < s_.size() && ((s_[p_] >= '0' && s_[p_] <= '9') || s_[p_] == '.' ||
                                  s_[p_] == 'e' || s_[p_] == 'E' || s_[p_] == '+' || s_[p_] == '-'))
            ++p_;
        if (p_ == start) return false;
        std::string tmp(s_.substr(start, p_ - start));
        char* end = nullptr;
        const double v = std::strtod(tmp.c_str(), &end);
        if (!end || *end != '\0') return false;
        out = v;
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.substr(p_, 4) == "true") {
            p_ += 4;
            out = true;
            return true;
        }
        if (s_.substr(p_, 5) == "false") {
            p_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool parse_null() {
        skip_ws();
        if (s_.substr(p_, 4) == "null") {
            p_ += 4;
            return true;
        }
        return false;
    }

    bool skip_value(int depth = 0) {
        if (depth > 64) return false;
        const char c = peek();
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++p_;
            if (consume('}')) return true;
            std::string key;
            for (;;) {
                if (!parse_string(key) || !consume(':') || !skip_value(depth + 1)) return false;
                if (consume(',')) continue;
                return consume('}');
            }
        }
        if (c == '[') {
            ++p_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1)) return false;
                if (consume(',')) continue;
                return consume(']');
            }
        }
        if (c == 't' || c == 'f') {
            bool b = false;
            return parse_bool(b);
        }
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) {
            double d = 0.0;
            return parse_f64(d);
        }
        return false;
    }

    template <typename Fn>
    bool for_each_object_member(Fn&& fn) {
        if (!consume('{')) return false;
        if (consume('}')) return true;
        std::string key;
        for (;;) {
            if (!parse_string(key) || !consume(':')) return false;
            if (!fn(key)) return false;
            if (consume(',')) continue;
            return consume('}');
        }
    }

    template <typename Fn>
    bool for_each_array_elem(Fn&& fn) {
        if (!consume('[')) return false;
        if (consume(']')) return true;
        for (;;) {
            if (!fn()) return false;
            if (consume(',')) continue;
            return consume(']');
        }
    }

private:
    std::string_view s_;
    size_t           p_;
};

/* ============================================================ safetensors header & validator */

struct StTensorInfo {
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             off_beg = 0;
    uint64_t             off_end = 0;
    bool                 present = false;
};

struct EngramAdapterMeta {
    int64_t  d_engram       = 0;
    int64_t  d_model        = 0;
    int64_t  wide_streams   = 0;
    bool     is_q8          = false;
    float    calibrated_tau = 0.40f;
    float    gate_bias      = 0.0f;
    float    gamma          = 0.0f;
    uint64_t data_base      = 0;
    uint64_t file_bytes     = 0;

    StTensorInfo norm_e;
    StTensorInfo w_val;
    StTensorInfo w_val_scale;
    StTensorInfo w_key;
    StTensorInfo w_key_scale;
    StTensorInfo norm_h;
    StTensorInfo norm_k;
    StTensorInfo wres_read_logit;
    StTensorInfo wres_write_logit;
    StTensorInfo t_gate_bias;
    StTensorInfo t_gamma;
};

inline bool parse_st_tensor_entry(JsonCursor& jc, StTensorInfo& out) {
    out = StTensorInfo{};
    bool has_dt = false, has_sh = false, has_off = false;
    const bool ok = jc.for_each_object_member([&](const std::string& k) -> bool {
        if (k == "dtype") {
            has_dt = jc.parse_string(out.dtype);
            return has_dt;
        }
        if (k == "shape") {
            out.shape.clear();
            has_sh = jc.for_each_array_elem([&]() -> bool {
                int64_t d = 0;
                if (!jc.parse_i64(d) || d < 0) return false;
                out.shape.push_back(d);
                return true;
            });
            return has_sh;
        }
        if (k == "data_offsets") {
            std::vector<uint64_t> offs;
            const bool aok = jc.for_each_array_elem([&]() -> bool {
                uint64_t v = 0;
                if (!jc.parse_u64(v)) return false;
                offs.push_back(v);
                return true;
            });
            if (!aok || offs.size() != 2 || offs[1] < offs[0]) return false;
            out.off_beg = offs[0];
            out.off_end = offs[1];
            has_off = true;
            return true;
        }
        return jc.skip_value();
    });
    if (!ok || !has_dt || !has_sh || !has_off) return false;
    out.present = true;
    return true;
}

inline int64_t st_dtype_bytes(const std::string& dt) {
    if (dt == "F32") return 4;
    if (dt == "BF16" || dt == "F16") return 2;
    if (dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1;
    return -1;
}

inline bool validate_st_bounds(const StTensorInfo& t, uint64_t data_base, uint64_t fsz,
                               const std::string& name, std::string* err) {
    if (!t.present) {
        if (err) *err = "adapter missing required tensor: " + name;
        return false;
    }
    const int64_t eb = st_dtype_bytes(t.dtype);
    if (eb <= 0) {
        if (err) *err = "adapter tensor has unsupported dtype: " + name;
        return false;
    }
    uint64_t numel = 1;
    for (int64_t d : t.shape) numel *= (uint64_t)d;
    const uint64_t want_bytes = numel * (uint64_t)eb;
    if (t.off_end - t.off_beg != want_bytes || data_base + t.off_end > fsz) {
        if (err) *err = "adapter tensor offset/size out of bounds: " + name;
        return false;
    }
    return true;
}

/* Validates either single-stream (expected_streams == 0, prefix "layer1.engram_graft") or
 * wide-residual (expected_streams > 0, prefix "block0_post.engram_graft") adapter safetensors,
 * supporting both BF16/F32 and Q8_0 g128 (I8 weight + BF16/F16/F32 weight_scale).
 * Returns 0 on success, -1 on I/O error, -2 on format/invalid error, -3 on shape mismatch. */
inline int parse_engram_adapter_header(const std::string& path, int64_t expected_d_engram,
                                       int64_t expected_d_model, EngramAdapterMeta* out,
                                       std::string* err = nullptr,
                                       const std::string& tensor_prefix = "layer1.engram_graft",
                                       int64_t expected_streams = 0) {
    if (!out) return -2;
    *out = EngramAdapterMeta{};
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "cannot open adapter safetensors: " + path;
        return -1;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        if (err) *err = "adapter safetensors too small or stat failed: " + path;
        return -1;
    }
    const uint64_t fsz = (uint64_t)st.st_size;
    uint8_t hlen_raw[8] = {};
    if (!pread_exact(fd, hlen_raw, 8, 0)) {
        ::close(fd);
        if (err) *err = "cannot read adapter header length: " + path;
        return -1;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= ((uint64_t)hlen_raw[i]) << (8 * i);
    if (hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > fsz) {
        ::close(fd);
        if (err) *err = "invalid safetensors header length in adapter: " + path;
        return -2;
    }
    std::string hdr((size_t)hlen, '\0');
    if (!pread_exact(fd, hdr.data(), (size_t)hlen, 8)) {
        ::close(fd);
        if (err) *err = "cannot read adapter safetensors header: " + path;
        return -1;
    }

    out->data_base      = 8ull + hlen;
    out->file_bytes     = fsz;
    out->calibrated_tau = 0.40f;

    const std::string pfx = tensor_prefix + ".";
    const std::string k_norm_e  = pfx + "norm_e.weight";
    const std::string k_w_val   = pfx + "w_val.weight";
    const std::string k_w_val_q = pfx + "w_val.qweight";
    const std::string k_w_val_s = pfx + "w_val.weight_scale";
    const std::string k_w_val_s2 = pfx + "w_val.scale";
    const std::string k_w_key   = pfx + "w_key.weight";
    const std::string k_w_key_q = pfx + "w_key.qweight";
    const std::string k_w_key_s = pfx + "w_key.weight_scale";
    const std::string k_w_key_s2 = pfx + "w_key.scale";
    const std::string k_norm_h  = pfx + "norm_h.weight";
    const std::string k_norm_k  = pfx + "norm_k.weight";
    const std::string k_wres_r  = pfx + "wres_read_logit";
    const std::string k_wres_w  = pfx + "wres_write_logit";
    const std::string k_gb      = pfx + "gate_bias";
    const std::string k_gamma   = pfx + "gamma";

    StTensorInfo alt_wv_q, alt_wv_s, alt_wk_q, alt_wk_s;
    JsonCursor jc(hdr);
    const bool parsed = jc.for_each_object_member([&](const std::string& key) -> bool {
        if (key == "__metadata__") {
            return jc.for_each_object_member([&](const std::string& mk) -> bool {
                if (mk == "calibrated_tau") {
                    std::string sv;
                    if (!jc.parse_string(sv)) return false;
                    char* e = nullptr;
                    const double v = std::strtod(sv.c_str(), &e);
                    if (!e || e == sv.c_str() || !std::isfinite(v)) return false;
                    out->calibrated_tau = (float)v;
                    return true;
                }
                return jc.skip_value();
            });
        }
        if (key == k_norm_e)   return parse_st_tensor_entry(jc, out->norm_e);
        if (key == k_w_val)    return parse_st_tensor_entry(jc, out->w_val);
        if (key == k_w_val_q)  return parse_st_tensor_entry(jc, alt_wv_q);
        if (key == k_w_val_s)  return parse_st_tensor_entry(jc, out->w_val_scale);
        if (key == k_w_val_s2) return parse_st_tensor_entry(jc, alt_wv_s);
        if (key == k_w_key)    return parse_st_tensor_entry(jc, out->w_key);
        if (key == k_w_key_q)  return parse_st_tensor_entry(jc, alt_wk_q);
        if (key == k_w_key_s)  return parse_st_tensor_entry(jc, out->w_key_scale);
        if (key == k_w_key_s2) return parse_st_tensor_entry(jc, alt_wk_s);
        if (key == k_norm_h)   return parse_st_tensor_entry(jc, out->norm_h);
        if (key == k_norm_k)   return parse_st_tensor_entry(jc, out->norm_k);
        if (key == k_wres_r)   return parse_st_tensor_entry(jc, out->wres_read_logit);
        if (key == k_wres_w)   return parse_st_tensor_entry(jc, out->wres_write_logit);
        if (key == k_gb)       return parse_st_tensor_entry(jc, out->t_gate_bias);
        if (key == k_gamma)    return parse_st_tensor_entry(jc, out->t_gamma);
        return jc.skip_value();
    });
    if (!parsed) {
        ::close(fd);
        if (err) *err = "malformed JSON header in adapter safetensors: " + path;
        return -2;
    }

    if (!out->w_val.present && alt_wv_q.present) out->w_val = alt_wv_q;
    if (!out->w_val_scale.present && alt_wv_s.present) out->w_val_scale = alt_wv_s;
    if (!out->w_key.present && alt_wk_q.present) out->w_key = alt_wk_q;
    if (!out->w_key_scale.present && alt_wk_s.present) out->w_key_scale = alt_wk_s;

    if (!validate_st_bounds(out->norm_e, out->data_base, fsz, k_norm_e, err) ||
        !validate_st_bounds(out->w_val, out->data_base, fsz, k_w_val, err) ||
        !validate_st_bounds(out->w_key, out->data_base, fsz, k_w_key, err) ||
        !validate_st_bounds(out->norm_h, out->data_base, fsz, k_norm_h, err) ||
        !validate_st_bounds(out->norm_k, out->data_base, fsz, k_norm_k, err) ||
        !validate_st_bounds(out->t_gate_bias, out->data_base, fsz, k_gb, err) ||
        !validate_st_bounds(out->t_gamma, out->data_base, fsz, k_gamma, err)) {
        ::close(fd);
        return -2;
    }

    const bool wv_q8 = (out->w_val.dtype == "I8");
    const bool wk_q8 = (out->w_key.dtype == "I8");
    if (wv_q8 != wk_q8) {
        ::close(fd);
        if (err) *err = "adapter mixes BF16 and I8 dtypes across w_val and w_key";
        return -2;
    }
    out->is_q8 = wv_q8;

    auto is_norm_dt = [](const std::string& dt) { return dt == "F32" || dt == "BF16"; };
    auto is_scale_dt = [](const std::string& dt) {
        return dt == "BF16" || dt == "F16" || dt == "F32";
    };
    if (!is_norm_dt(out->norm_e.dtype) || !is_norm_dt(out->norm_h.dtype) ||
        !is_norm_dt(out->norm_k.dtype) || !is_norm_dt(out->t_gate_bias.dtype) ||
        !is_norm_dt(out->t_gamma.dtype)) {
        ::close(fd);
        if (err) *err = "adapter norm or scalar dtype mismatch";
        return -2;
    }

    if (out->is_q8) {
        if (!validate_st_bounds(out->w_val_scale, out->data_base, fsz, k_w_val_s, err) ||
            !validate_st_bounds(out->w_key_scale, out->data_base, fsz, k_w_key_s, err)) {
            ::close(fd);
            return -2;
        }
        if (!is_scale_dt(out->w_val_scale.dtype) || !is_scale_dt(out->w_key_scale.dtype)) {
            ::close(fd);
            if (err) *err = "adapter Q8_0 weight_scale must be BF16, F16, or F32";
            return -2;
        }
    } else {
        if ((out->w_val.dtype != "BF16" && out->w_val.dtype != "F32") ||
            (out->w_key.dtype != "BF16" && out->w_key.dtype != "F32")) {
            ::close(fd);
            if (err) *err = "adapter w_val/w_key dtype must be BF16, F32, or I8 (Q8_0 g128)";
            return -2;
        }
    }

    if (out->w_val.shape.size() != 2 || out->w_key.shape.size() != 2 ||
        out->norm_e.shape.size() != 1 || out->norm_h.shape.size() != 1 ||
        out->norm_k.shape.size() != 1) {
        ::close(fd);
        if (err) *err = "adapter tensor rank mismatch";
        return -3;
    }

    const int64_t d_model  = out->w_val.shape[0];
    const int64_t d_engram = out->w_val.shape[1];
    auto scalar_numel = [](const StTensorInfo& t) -> int64_t {
        int64_t n = 1;
        for (int64_t d : t.shape) n *= d;
        return n;
    };
    if (d_model <= 0 || d_engram <= 0 ||
        out->w_key.shape[0] != d_model || out->w_key.shape[1] != d_engram ||
        out->norm_e.shape[0] != d_engram || out->norm_h.shape[0] != d_model ||
        out->norm_k.shape[0] != d_model ||
        scalar_numel(out->t_gate_bias) != 1 || scalar_numel(out->t_gamma) != 1) {
        ::close(fd);
        if (err) *err = "adapter internal tensor shape mismatch";
        return -3;
    }

    if (out->is_q8) {
        if ((d_engram % 128) != 0 ||
            out->w_val_scale.shape.size() != 2 || out->w_key_scale.shape.size() != 2 ||
            out->w_val_scale.shape[0] != d_model || out->w_val_scale.shape[1] != d_engram / 128 ||
            out->w_key_scale.shape[0] != d_model || out->w_key_scale.shape[1] != d_engram / 128) {
            ::close(fd);
            if (err) *err = "adapter Q8_0 g128 weight_scale shape mismatch";
            return -3;
        }
    }

    if ((expected_d_engram > 0 && d_engram != expected_d_engram) ||
        (expected_d_model > 0 && d_model != expected_d_model)) {
        ::close(fd);
        if (err) {
            *err = "adapter dims [" + std::to_string(d_model) + ", " + std::to_string(d_engram) +
                   "] do not match expected [" + std::to_string(expected_d_model) + ", " +
                   std::to_string(expected_d_engram) + "]";
        }
        return -3;
    }

    if (expected_streams > 0) {
        if (!validate_st_bounds(out->wres_read_logit, out->data_base, fsz, k_wres_r, err) ||
            !validate_st_bounds(out->wres_write_logit, out->data_base, fsz, k_wres_w, err)) {
            ::close(fd);
            return -2;
        }
        if (!is_norm_dt(out->wres_read_logit.dtype) || !is_norm_dt(out->wres_write_logit.dtype)) {
            ::close(fd);
            if (err) *err = "adapter wres_read_logit/wres_write_logit must be F32 or BF16";
            return -2;
        }
        if (out->wres_read_logit.shape.size() != 1 || out->wres_write_logit.shape.size() != 1 ||
            out->wres_read_logit.shape[0] != expected_streams ||
            out->wres_write_logit.shape[0] != expected_streams) {
            ::close(fd);
            if (err) *err = "adapter wide-residual logit stream count mismatch";
            return -3;
        }
        out->wide_streams = expected_streams;
    }

    if (!std::isfinite(out->calibrated_tau) || out->calibrated_tau < 0.0f ||
        out->calibrated_tau >= 1.0f) {
        ::close(fd);
        if (err) *err = "adapter calibrated_tau out of [0, 1)";
        return -2;
    }

    auto read_scalar = [&](const StTensorInfo& t, float& dst) -> bool {
        if (t.dtype == "F32") {
            return pread_exact(fd, &dst, 4, out->data_base + t.off_beg) && std::isfinite(dst);
        }
        uint16_t h = 0;
        if (!pread_exact(fd, &h, 2, out->data_base + t.off_beg)) return false;
        dst = bf16_to_f32(h);
        return std::isfinite(dst);
    };
    if (!read_scalar(out->t_gate_bias, out->gate_bias) ||
        !read_scalar(out->t_gamma, out->gamma)) {
        ::close(fd);
        if (err) *err = "cannot read finite gate_bias / gamma scalars from adapter";
        return -1;
    }

    if (expected_streams > 0) {
        auto check_finite_1d = [&](const StTensorInfo& t) -> bool {
            if (t.dtype == "F32") {
                std::vector<float> tmp((size_t)expected_streams);
                if (!pread_exact(fd, tmp.data(), tmp.size() * 4u, out->data_base + t.off_beg))
                    return false;
                for (float v : tmp) if (!std::isfinite(v)) return false;
                return true;
            }
            std::vector<uint16_t> tmp((size_t)expected_streams);
            if (!pread_exact(fd, tmp.data(), tmp.size() * 2u, out->data_base + t.off_beg))
                return false;
            for (uint16_t h : tmp) if (!std::isfinite(bf16_to_f32(h))) return false;
            return true;
        };
        if (!check_finite_1d(out->wres_read_logit) || !check_finite_1d(out->wres_write_logit)) {
            ::close(fd);
            if (err) *err = "non-finite wide-residual logits in adapter";
            return -2;
        }
    }

    ::close(fd);
    out->d_engram = d_engram;
    out->d_model  = d_model;
    return 0;
}

/* ================================================================== GPT-2 ByteLevel mapping */

struct ByteLevelTables {
    std::array<std::string, 256> b2u;
    std::array<int16_t, 512>     u2b;

    ByteLevelTables() {
        u2b.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; ++b) direct[(size_t)b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[(size_t)b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[(size_t)b] = true;

        int next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[(size_t)b] ? (uint32_t)b : (uint32_t)(next_cp++);
            u2b[(size_t)cp] = (int16_t)b;
            std::string s;
            append_utf8(s, cp);
            b2u[(size_t)b] = std::move(s);
        }
    }

    bool decode_token(std::string_view tok_str, std::string* raw_out) const {
        raw_out->clear();
        size_t pos = 0;
        while (pos < tok_str.size()) {
            const uint32_t cp = decode_utf8_next(tok_str, pos);
            if (cp >= u2b.size() || u2b[(size_t)cp] < 0) return false;
            raw_out->push_back((char)(uint8_t)u2b[(size_t)cp]);
        }
        return true;
    }

    void encode_bytes(std::string_view raw, std::string* out) const {
        out->clear();
        out->reserve(raw.size() * 2);
        for (unsigned char c : raw) out->append(b2u[(size_t)c]);
    }
};

inline const ByteLevelTables& bytelevel_tables() {
    static const ByteLevelTables kTab;
    return kTab;
}

/* SentencePiece decoder: replaces U+2581 (\xe2\x96\x81) with ASCII space (0x20) and decodes
 * single-byte fallback pieces of the form "<0xHH>". */
inline bool decode_sentencepiece_token(std::string_view tok_str, std::string* raw_out) {
    raw_out->clear();
    if (tok_str.empty()) return false;
    if (tok_str.size() == 6 && tok_str[0] == '<' && tok_str[1] == '0' &&
        (tok_str[2] == 'x' || tok_str[2] == 'X') && tok_str[5] == '>') {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        const int hi = hex(tok_str[3]);
        const int lo = hex(tok_str[4]);
        if (hi >= 0 && lo >= 0) {
            raw_out->push_back((char)(uint8_t)((hi << 4) | lo));
            return true;
        }
    }
    raw_out->reserve(tok_str.size());
    for (size_t i = 0; i < tok_str.size();) {
        if (i + 2 < tok_str.size() &&
            (uint8_t)tok_str[i] == 0xE2u &&
            (uint8_t)tok_str[i + 1] == 0x96u &&
            (uint8_t)tok_str[i + 2] == 0x81u) {
            raw_out->push_back(' ');
            i += 3;
        } else {
            raw_out->push_back(tok_str[i]);
            ++i;
        }
    }
    return !raw_out->empty();
}

inline bool decode_base64(std::string_view src, std::string* out) {
    out->clear();
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : src) {
        if (c == '=') break;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        const int v = val(c);
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back((char)(uint8_t)((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

/* ============================================================== recipient id -> raw bytes */

class RecipientVocab {
public:
    bool load_from_file(const std::string& path, bool sp_space_decode = false,
                        int32_t min_normal_token_id = 0, std::string* err = nullptr) {
        id2b_.clear();
        sp_space_decode_     = sp_space_decode;
        min_normal_token_id_ = min_normal_token_id > 0 ? min_normal_token_id : 0;

        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            if (err) *err = "cannot open recipient tokenizer/rad file: " + path;
            return false;
        }
        uint8_t magic[4] = {};
        const size_t got = std::fread(magic, 1, 4, f);
        std::fclose(f);
        if (got == 4 && magic[0] == 'R' && magic[1] == 'A' && magic[2] == 'D' && magic[3] == '1')
            return load_from_rad(path, err);
        return load_from_json_file(path, err);
    }

    /* Compatibility overload keeping default ByteLevel / min_normal_token_id=0 behavior. */
    bool load_from_file(const std::string& path, std::string* err) {
        return load_from_file(path, false, 0, err);
    }

    void set_min_normal_token_id(int32_t min_id) {
        min_normal_token_id_ = min_id > 0 ? min_id : 0;
    }
    void set_sp_space_decode(bool sp) { sp_space_decode_ = sp; }

    void set_entry(int32_t id, std::string raw) {
        if (id < 0) return;
        if ((size_t)id >= id2b_.size()) id2b_.resize((size_t)id + 1);
        id2b_[(size_t)id] = std::move(raw);
    }

    std::string_view lookup(int32_t id) const {
        if (id < min_normal_token_id_ || id < 0 || (size_t)id >= id2b_.size()) return {};
        return id2b_[(size_t)id];
    }

    int32_t min_normal_token_id() const { return min_normal_token_id_; }
    bool    sp_space_decode() const { return sp_space_decode_; }
    size_t  size() const { return id2b_.size(); }

    size_t count_non_empty() const {
        size_t n = 0;
        for (size_t i = (size_t)min_normal_token_id_; i < id2b_.size(); ++i)
            if (!id2b_[i].empty()) ++n;
        return n;
    }

private:
    bool decode_piece(std::string_view tok, std::string* raw) const {
        if (sp_space_decode_) return decode_sentencepiece_token(tok, raw);
        return bytelevel_tables().decode_token(tok, raw);
    }

    /* Loads either HuggingFace tokenizer.json (model.vocab object or Unigram array)
     * or Mistral tekken.json (top-level vocab array of {rank, token_bytes}). */
    bool load_from_json_file(const std::string& path, std::string* err) {
        std::string txt;
        if (!read_file_all(path, &txt, err)) return false;

        bool found_hf_vocab = false;
        bool found_tekken   = false;
        int64_t tekken_specials = 1000;
        std::vector<std::pair<int64_t, std::string>> tekken_entries;
        std::vector<int64_t> special_ids;

        JsonCursor jc(txt);
        const bool ok = jc.for_each_object_member([&](const std::string& k) -> bool {
            if (k == "added_tokens") {
                return jc.for_each_array_elem([&]() -> bool {
                    int64_t tid = -1;
                    bool is_special = false;
                    const bool eok = jc.for_each_object_member([&](const std::string& ak) -> bool {
                        if (ak == "id") return jc.parse_i64(tid);
                        if (ak == "special") return jc.parse_bool(is_special);
                        return jc.skip_value();
                    });
                    if (!eok) return false;
                    if (is_special && tid >= 0) special_ids.push_back(tid);
                    return true;
                });
            }
            if (k == "config") {
                return jc.for_each_object_member([&](const std::string& ck) -> bool {
                    if (ck == "default_num_special_tokens") return jc.parse_i64(tekken_specials);
                    return jc.skip_value();
                });
            }
            if (k == "vocab") {
                if (jc.peek() == '[') {
                    found_tekken = true;
                    return jc.for_each_array_elem([&]() -> bool {
                        int64_t rank = -1;
                        std::string b64;
                        const bool eok = jc.for_each_object_member([&](const std::string& vk) -> bool {
                            if (vk == "rank") return jc.parse_i64(rank);
                            if (vk == "token_bytes") return jc.parse_string(b64);
                            return jc.skip_value();
                        });
                        if (!eok) return false;
                        if (rank >= 0 && !b64.empty()) {
                            std::string raw;
                            if (decode_base64(b64, &raw) && !raw.empty())
                                tekken_entries.emplace_back(rank, std::move(raw));
                        }
                        return true;
                    });
                }
                return jc.skip_value();
            }
            if (k == "model") {
                return jc.for_each_object_member([&](const std::string& mk) -> bool {
                    if (mk == "vocab") {
                        found_hf_vocab = true;
                        std::string raw;
                        if (jc.peek() == '{') {
                            return jc.for_each_object_member([&](const std::string& tok) -> bool {
                                int64_t tid = -1;
                                if (!jc.parse_i64(tid) || tid < 0 || tid > 16000000) return false;
                                if (tid >= min_normal_token_id_ && decode_piece(tok, &raw) &&
                                    !raw.empty()) {
                                    if ((size_t)tid >= id2b_.size())
                                        id2b_.resize((size_t)tid + 1);
                                    id2b_[(size_t)tid] = raw;
                                }
                                return true;
                            });
                        }
                        if (jc.peek() == '[') {
                            int64_t tid = 0;
                            return jc.for_each_array_elem([&]() -> bool {
                                std::string tok;
                                int idx = 0;
                                const bool pok = jc.for_each_array_elem([&]() -> bool {
                                    if (idx++ == 0) return jc.parse_string(tok);
                                    return jc.skip_value();
                                });
                                if (!pok) return false;
                                if (tid >= min_normal_token_id_ && decode_piece(tok, &raw) &&
                                    !raw.empty()) {
                                    if ((size_t)tid >= id2b_.size())
                                        id2b_.resize((size_t)tid + 1);
                                    id2b_[(size_t)tid] = raw;
                                }
                                ++tid;
                                return true;
                            });
                        }
                        return false;
                    }
                    return jc.skip_value();
                });
            }
            return jc.skip_value();
        });

        if (ok && found_tekken && !found_hf_vocab && !tekken_entries.empty()) {
            const int64_t off = tekken_specials > 0 ? tekken_specials : 0;
            for (auto& kv : tekken_entries) {
                const int64_t tid = kv.first + off;
                if (tid >= min_normal_token_id_ && tid <= 16000000) {
                    if ((size_t)tid >= id2b_.size()) id2b_.resize((size_t)tid + 1);
                    id2b_[(size_t)tid] = std::move(kv.second);
                }
            }
        }
        for (int64_t sid : special_ids) {
            if (sid >= 0 && (size_t)sid < id2b_.size()) id2b_[(size_t)sid].clear();
        }

        if (!ok || (!found_hf_vocab && !found_tekken) || count_non_empty() == 0) {
            if (err) *err = "failed to load recipient vocab from: " + path;
            id2b_.clear();
            return false;
        }
        return true;
    }

    /* Reads Radiance v2 .rad binary RadFileHeader + RadVocabHeader (RAD_TT_NORMAL == 1). */
    bool load_from_rad(const std::string& path, std::string* err) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "cannot open .rad container: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 184) {
            ::close(fd);
            if (err) *err = ".rad container too small: " + path;
            return false;
        }
        const uint64_t fsz = (uint64_t)st.st_size;
        uint8_t hdr[184] = {};
        if (!pread_exact(fd, hdr, sizeof hdr, 0)) {
            ::close(fd);
            if (err) *err = "cannot read .rad header: " + path;
            return false;
        }
        auto rd32 = [](const uint8_t* p) -> uint32_t {
            uint32_t v = 0;
            std::memcpy(&v, p, 4);
            return v;
        };
        auto rd64 = [](const uint8_t* p) -> uint64_t {
            uint64_t v = 0;
            std::memcpy(&v, p, 8);
            return v;
        };
        const uint32_t magic = rd32(hdr + 0);
        const uint32_t ver   = rd32(hdr + 4);
        if (magic != 0x31444152u || ver != 2u) {
            ::close(fd);
            if (err) *err = "unsupported .rad magic/version: " + path;
            return false;
        }
        const uint64_t str_off     = rd64(hdr + 56);
        const uint64_t str_bytes   = rd64(hdr + 64);
        const uint64_t vocab_off   = rd64(hdr + 136);
        const uint64_t vocab_bytes = rd64(hdr + 144);
        if (str_bytes == 0 || vocab_bytes < 128 || str_off + str_bytes > fsz ||
            vocab_off + vocab_bytes > fsz) {
            ::close(fd);
            if (err) *err = ".rad container missing string blob or vocab section: " + path;
            return false;
        }

        uint8_t vhdr[128] = {};
        if (!pread_exact(fd, vhdr, sizeof vhdr, vocab_off)) {
            ::close(fd);
            if (err) *err = "cannot read RadVocabHeader: " + path;
            return false;
        }
        const uint32_t vocab_kind   = rd32(vhdr + 0);
        const uint32_t n_tokens     = rd32(vhdr + 4);
        const uint64_t tok_text_off = rd64(vhdr + 16);
        const uint64_t tok_type_off = rd64(vhdr + 32);
        if (vocab_kind == 2u) sp_space_decode_ = true;  /* SentencePiece U+2581 + <0xXX> */
        if (n_tokens == 0 || n_tokens > 16000000u ||
            tok_text_off + (uint64_t)n_tokens * 8ull > fsz ||
            tok_type_off + (uint64_t)n_tokens > fsz) {
            ::close(fd);
            if (err) *err = "invalid RadVocabHeader bounds: " + path;
            return false;
        }

        std::string sblob((size_t)str_bytes, '\0');
        std::vector<uint64_t> offs((size_t)n_tokens);
        std::vector<uint8_t>  types((size_t)n_tokens);
        const bool ok_io = pread_exact(fd, sblob.data(), (size_t)str_bytes, str_off) &&
                           pread_exact(fd, offs.data(), (size_t)n_tokens * 8u, tok_text_off) &&
                           pread_exact(fd, types.data(), (size_t)n_tokens, tok_type_off);
        ::close(fd);
        if (!ok_io) {
            if (err) *err = "failed to read vocab payload from .rad: " + path;
            return false;
        }

        id2b_.assign((size_t)n_tokens, std::string{});
        std::string raw;
        for (uint32_t tid = 0; tid < n_tokens; ++tid) {
            if ((int64_t)tid < (int64_t)min_normal_token_id_) continue;
            const bool is_norm = (types[tid] == 1u); /* RAD_TT_NORMAL */
            const bool is_byte = (sp_space_decode_ && types[tid] == 6u); /* RAD_TT_BYTE */
            if (!is_norm && !is_byte) continue;
            const uint64_t so = offs[tid];
            if (so == 0 || so >= str_bytes) continue;
            const char* p = sblob.data() + so;
            const void* z = std::memchr(p, '\0', (size_t)(str_bytes - so));
            const size_t slen = z ? (size_t)((const char*)z - p) : (size_t)(str_bytes - so);
            if (decode_piece(std::string_view(p, slen), &raw) && !raw.empty())
                id2b_[tid] = raw;
        }
        if (count_non_empty() == 0) {
            if (err) *err = "no normal tokens found in .rad vocab: " + path;
            id2b_.clear();
            return false;
        }
        return true;
    }

    std::vector<std::string> id2b_;
    bool                     sp_space_decode_     = false;
    int32_t                  min_normal_token_id_ = 0;
};

/* =================================================== RFC 3629 Causal UTF-8 Suffix Bridge */

class CausalUtf8Bridge {
public:
    CausalUtf8Bridge() = default;
    explicit CausalUtf8Bridge(size_t max_bytes)
        : max_bytes_(max_bytes > 0 ? max_bytes : 64u) {}

    void set_max_bytes(size_t max_bytes) {
        max_bytes_ = max_bytes > 0 ? max_bytes : 64u;
        trim_window();
    }

    void reset() {
        win_.clear();
        pend_len_ = 0;
    }

    static int exp_len(uint8_t lead) {
        if (lead <= 0x7Fu) return 1;
        if (lead >= 0xC2u && lead <= 0xDFu) return 2;
        if (lead >= 0xE0u && lead <= 0xEFu) return 3;
        if (lead >= 0xF0u && lead <= 0xF4u) return 4;
        return 0;
    }

    static bool valid_cont(const uint8_t* buf, size_t len, uint8_t b) {
        if (b < 0x80u || b > 0xBFu) return false;
        if (len == 1) {
            const uint8_t lead = buf[0];
            if ((lead == 0xE0u && b < 0xA0u) || (lead == 0xEDu && b > 0x9Fu)) return false;
            if ((lead == 0xF0u && b < 0x90u) || (lead == 0xF4u && b > 0x8Fu)) return false;
        }
        return true;
    }

    /* Advances the bridge by token_bytes. Returns true and populates *out with valid UTF-8
     * suffix window when no incomplete codepoint is pending and window is non-empty. */
    bool step(std::string_view token_bytes, std::string* out) {
        for (unsigned char uc : token_bytes) {
            const uint8_t b = (uint8_t)uc;
            if (pend_len_ == 0) {
                const int n = exp_len(b);
                if (n == 1) {
                    win_.push_back((char)b);
                } else if (n > 1) {
                    pend_[0] = b;
                    pend_len_ = 1;
                } else {
                    win_.clear();
                }
            } else {
                if (valid_cont(pend_, pend_len_, b)) {
                    pend_[pend_len_++] = b;
                    if ((int)pend_len_ == exp_len(pend_[0])) {
                        win_.append(reinterpret_cast<const char*>(pend_), pend_len_);
                        pend_len_ = 0;
                    }
                } else {
                    pend_len_ = 0;
                    win_.clear();
                    const int n = exp_len(b);
                    if (n == 1) {
                        win_.push_back((char)b);
                    } else if (n > 1) {
                        pend_[0] = b;
                        pend_len_ = 1;
                    }
                }
            }
        }
        trim_window();
        if (pend_len_ != 0 || win_.empty()) return false;
        if (out) *out = win_;
        return true;
    }

    size_t max_bytes() const { return max_bytes_; }
    const std::string& window() const { return win_; }
    size_t pending_len() const { return pend_len_; }

private:
    void trim_window() {
        if (win_.size() > max_bytes_) {
            size_t cut = win_.size() - max_bytes_;
            while (cut < win_.size() && (((uint8_t)win_[cut]) & 0xC0u) == 0x80u) ++cut;
            win_.erase(0, cut);
        }
    }

    size_t      max_bytes_ = 64;
    std::string win_;
    uint8_t     pend_[4]   = {};
    size_t      pend_len_  = 0;
};

/* ================================================ DeepSeek-V4.1 ByteLevel BPE Tokenizer */

class DeepSeekDonorTokenizer {
public:
    bool load_from_file(const std::string& path, std::string* err = nullptr) {
        std::string txt;
        if (!read_file_all(path, &txt, err)) return false;
        return load_from_json(txt, err);
    }

    bool load_from_json(std::string_view json_txt, std::string* err = nullptr) {
        vocab_.clear();
        merges_.clear();
        added_trie_.clear();
        added_trie_.push_back(TrieNode{});
        byte_tok_id_.fill(-1);
        for (auto& sh : bpe_shards_) {
            std::lock_guard<std::mutex> lk(sh.mu);
            sh.map.clear();
        }

        std::vector<std::pair<std::string, int32_t>> added_list;
        std::vector<std::pair<std::string, std::string>> raw_merges;
        bool has_vocab = false;

        JsonCursor jc(json_txt);
        const bool ok = jc.for_each_object_member([&](const std::string& k) -> bool {
            if (k == "added_tokens") {
                return jc.for_each_array_elem([&]() -> bool {
                    int64_t tid = -1;
                    std::string content;
                    const bool eok = jc.for_each_object_member([&](const std::string& ak) -> bool {
                        if (ak == "id") return jc.parse_i64(tid);
                        if (ak == "content") return jc.parse_string(content);
                        return jc.skip_value();
                    });
                    if (!eok) return false;
                    if (tid >= 0 && !content.empty())
                        added_list.emplace_back(std::move(content), (int32_t)tid);
                    return true;
                });
            }
            if (k == "model") {
                return jc.for_each_object_member([&](const std::string& mk) -> bool {
                    if (mk == "vocab") {
                        has_vocab = true;
                        return jc.for_each_object_member([&](const std::string& tok) -> bool {
                            int64_t tid = -1;
                            if (!jc.parse_i64(tid) || tid < 0) return false;
                            vocab_.emplace(tok, (int32_t)tid);
                            return true;
                        });
                    }
                    if (mk == "merges") {
                        return jc.for_each_array_elem([&]() -> bool {
                            const char c = jc.peek();
                            if (c == '"') {
                                std::string s;
                                if (!jc.parse_string(s)) return false;
                                const size_t sp = s.find(' ');
                                if (sp == std::string::npos || sp == 0 || sp + 1 >= s.size())
                                    return false;
                                raw_merges.emplace_back(s.substr(0, sp), s.substr(sp + 1));
                                return true;
                            }
                            if (c == '[') {
                                std::vector<std::string> pair;
                                const bool pok = jc.for_each_array_elem([&]() -> bool {
                                    std::string s;
                                    if (!jc.parse_string(s)) return false;
                                    pair.push_back(std::move(s));
                                    return true;
                                });
                                if (!pok || pair.size() != 2) return false;
                                raw_merges.emplace_back(std::move(pair[0]), std::move(pair[1]));
                                return true;
                            }
                            return false;
                        });
                    }
                    return jc.skip_value();
                });
            }
            return jc.skip_value();
        });

        if (!ok || !has_vocab || vocab_.empty()) {
            if (err) *err = "failed to parse DeepSeek donor tokenizer.json";
            return false;
        }

        const ByteLevelTables& bl = bytelevel_tables();
        for (int b = 0; b < 256; ++b) {
            auto it = vocab_.find(bl.b2u[(size_t)b]);
            if (it != vocab_.end()) byte_tok_id_[(size_t)b] = it->second;
        }

        merges_.reserve(raw_merges.size() * 2 + 16);
        int32_t rank = 0;
        for (const auto& [a, b] : raw_merges) {
            auto ia = vocab_.find(a);
            auto ib = vocab_.find(b);
            if (ia != vocab_.end() && ib != vocab_.end()) {
                auto im = vocab_.find(a + b);
                if (im != vocab_.end()) {
                    const uint64_t key = pair_key(ia->second, ib->second);
                    merges_.emplace(key, MergeVal{ rank, im->second });
                }
            }
            ++rank;
        }

        for (const auto& [content, tid] : added_list) insert_added_trie(content, tid);
        return true;
    }

    /* Encodes UTF-8 text (matching tokenizers.Tokenizer.encode(text, add_special_tokens=False)). */
    void encode(std::string_view text, std::vector<int32_t>& out_ids) const {
        out_ids.clear();
        if (text.empty()) return;

        size_t pos = 0;
        size_t seg_start = 0;
        while (pos < text.size()) {
            size_t match_len = 0;
            int32_t match_id = -1;
            if (match_added_at(text, pos, &match_len, &match_id)) {
                if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out_ids);
                out_ids.push_back(match_id);
                pos += match_len;
                seg_start = pos;
            } else {
                ++pos;
            }
        }
        if (pos > seg_start) encode_segment(text.substr(seg_start, pos - seg_start), out_ids);
    }

private:
    struct MergeVal {
        int32_t rank      = 0;
        int32_t merged_id = -1;
    };

    struct TrieNode {
        int32_t id = -1;
        std::vector<std::pair<uint8_t, int32_t>> next;
    };

    struct BpeCacheShard {
        mutable std::mutex mu;
        mutable std::unordered_map<std::string, std::vector<int32_t>> map;
    };

    static constexpr size_t kBpeShards      = 16;
    static constexpr size_t kBpeShardCap    = 2048;

    static uint64_t pair_key(int32_t a, int32_t b) {
        return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    }

    static size_t fnv1a_shard(std::string_view s) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned char c : s) {
            h ^= (uint64_t)c;
            h *= 1099511628211ull;
        }
        return (size_t)(h & (kBpeShards - 1u));
    }

    static bool is_ascii_punct(uint32_t c) {
        return (c >= 0x21u && c <= 0x2Fu) || (c >= 0x3Au && c <= 0x40u) ||
               (c >= 0x5Bu && c <= 0x60u) || (c >= 0x7Bu && c <= 0x7Eu);
    }

    static bool is_ascii_alpha(uint32_t c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }

    static bool is_cjk_kana(uint32_t c) {
        return (c >= 0x4E00u && c <= 0x9FA5u) || (c >= 0x3040u && c <= 0x309Fu) ||
               (c >= 0x30A0u && c <= 0x30FFu);
    }

    static bool is_cr_lf(uint32_t c) { return c == '\r' || c == '\n'; }

    void insert_added_trie(const std::string& content, int32_t tid) {
        int32_t cur = 0;
        for (unsigned char uc : content) {
            const uint8_t b = (uint8_t)uc;
            int32_t nxt = -1;
            for (const auto& kv : added_trie_[(size_t)cur].next) {
                if (kv.first == b) { nxt = kv.second; break; }
            }
            if (nxt < 0) {
                nxt = (int32_t)added_trie_.size();
                added_trie_[(size_t)cur].next.emplace_back(b, nxt);
                added_trie_.push_back(TrieNode{});
            }
            cur = nxt;
        }
        if (added_trie_[(size_t)cur].id < 0) added_trie_[(size_t)cur].id = tid;
    }

    bool match_added_at(std::string_view text, size_t pos, size_t* out_len, int32_t* out_id) const {
        if (added_trie_.size() <= 1) return false;
        int32_t cur = 0;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (size_t i = pos; i < text.size(); ++i) {
            const uint8_t b = (uint8_t)text[i];
            int32_t nxt = -1;
            for (const auto& kv : added_trie_[(size_t)cur].next) {
                if (kv.first == b) { nxt = kv.second; break; }
            }
            if (nxt < 0) break;
            cur = nxt;
            if (added_trie_[(size_t)cur].id >= 0) {
                best_len = i - pos + 1;
                best_id  = added_trie_[(size_t)cur].id;
            }
        }
        if (best_len > 0) {
            *out_len = best_len;
            *out_id  = best_id;
            return true;
        }
        return false;
    }

    struct CpSpan {
        uint32_t cp   = 0;
        uint32_t off  = 0;
        uint32_t end  = 0;
    };

    static void decode_all_cps(std::string_view s, std::vector<CpSpan>& cps) {
        cps.clear();
        size_t pos = 0;
        while (pos < s.size()) {
            const uint32_t b0 = (uint32_t)pos;
            const uint32_t cp = decode_utf8_next(s, pos);
            cps.push_back(CpSpan{ cp, b0, (uint32_t)pos });
        }
    }

    void stage3_and_bpe(std::string_view piece, std::vector<int32_t>& out_ids) const {
        if (piece.empty()) return;
        std::vector<CpSpan> cps;
        decode_all_cps(piece, cps);
        const size_t n = cps.size();
        size_t i = 0;
        size_t gap_beg = 0;

        auto flush_gap = [&](size_t end_idx) {
            if (end_idx > gap_beg) {
                const uint32_t b0 = cps[gap_beg].off;
                const uint32_t b1 = cps[end_idx - 1].end;
                bpe_piece(piece.substr(b0, b1 - b0), out_ids);
            }
        };

        while (i < n) {
            const uint32_t c0 = cps[i].cp;
            size_t m_end = i;

            if (is_ascii_punct(c0) && i + 1 < n && is_ascii_alpha(cps[i + 1].cp)) {
                m_end = i + 2;
                while (m_end < n && is_ascii_alpha(cps[m_end].cp)) ++m_end;
            }
            if (m_end == i) {
                const uint8_t mc0 = ucd::major_class(c0);
                const bool not_excl = !is_cr_lf(c0) && mc0 != ucd::kL && mc0 != ucd::kP &&
                                      mc0 != ucd::kS;
                if (not_excl && i + 1 < n) {
                    const uint8_t mc1 = ucd::major_class(cps[i + 1].cp);
                    if (mc1 == ucd::kL || mc1 == ucd::kM) {
                        m_end = i + 2;
                        while (m_end < n) {
                            const uint8_t mc = ucd::major_class(cps[m_end].cp);
                            if (mc != ucd::kL && mc != ucd::kM) break;
                            ++m_end;
                        }
                    }
                }
                if (m_end == i && (mc0 == ucd::kL || mc0 == ucd::kM)) {
                    m_end = i + 1;
                    while (m_end < n) {
                        const uint8_t mc = ucd::major_class(cps[m_end].cp);
                        if (mc != ucd::kL && mc != ucd::kM) break;
                        ++m_end;
                    }
                }
            }
            if (m_end == i) {
                size_t k = i;
                if (c0 == ' ' && i + 1 < n) {
                    const uint8_t mc1 = ucd::major_class(cps[i + 1].cp);
                    if (mc1 == ucd::kP || mc1 == ucd::kS) k = i + 1;
                }
                if (k < n) {
                    const uint8_t mck = ucd::major_class(cps[k].cp);
                    if ((k > i || mck == ucd::kP || mck == ucd::kS) &&
                        (mck == ucd::kP || mck == ucd::kS)) {
                        m_end = k + 1;
                        while (m_end < n) {
                            const uint8_t mc = ucd::major_class(cps[m_end].cp);
                            if (mc != ucd::kP && mc != ucd::kS) break;
                            ++m_end;
                        }
                        while (m_end < n && is_cr_lf(cps[m_end].cp)) ++m_end;
                    }
                }
            }
            if (m_end == i && ucd::is_ws(c0)) {
                size_t k = i;
                size_t last_nl = n;
                while (k < n && ucd::is_ws(cps[k].cp)) {
                    if (is_cr_lf(cps[k].cp)) last_nl = k;
                    ++k;
                }
                if (last_nl < n) m_end = last_nl + 1;
            }
            if (m_end == i && ucd::is_ws(c0)) {
                size_t k = i;
                while (k < n && ucd::is_ws(cps[k].cp)) ++k;
                if (k == n) m_end = k;
                else if (k - i >= 2) m_end = k - 1;
            }
            if (m_end == i && ucd::is_ws(c0)) {
                m_end = i + 1;
                while (m_end < n && ucd::is_ws(cps[m_end].cp)) ++m_end;
            }

            if (m_end > i) {
                flush_gap(i);
                const uint32_t b0 = cps[i].off;
                const uint32_t b1 = cps[m_end - 1].end;
                bpe_piece(piece.substr(b0, b1 - b0), out_ids);
                i = m_end;
                gap_beg = i;
            } else {
                ++i;
            }
        }
        flush_gap(n);
    }

    void stage2_split(std::string_view piece, std::vector<int32_t>& out_ids) const {
        if (piece.empty()) return;
        std::vector<CpSpan> cps;
        decode_all_cps(piece, cps);
        const size_t n = cps.size();
        size_t i = 0;
        size_t gap_beg = 0;
        while (i < n) {
            if (is_cjk_kana(cps[i].cp)) {
                if (i > gap_beg) {
                    const uint32_t b0 = cps[gap_beg].off;
                    const uint32_t b1 = cps[i - 1].end;
                    stage3_and_bpe(piece.substr(b0, b1 - b0), out_ids);
                }
                size_t j = i + 1;
                while (j < n && is_cjk_kana(cps[j].cp)) ++j;
                const uint32_t b0 = cps[i].off;
                const uint32_t b1 = cps[j - 1].end;
                stage3_and_bpe(piece.substr(b0, b1 - b0), out_ids);
                i = j;
                gap_beg = j;
            } else {
                ++i;
            }
        }
        if (n > gap_beg) {
            const uint32_t b0 = cps[gap_beg].off;
            const uint32_t b1 = cps[n - 1].end;
            stage3_and_bpe(piece.substr(b0, b1 - b0), out_ids);
        }
    }

    void encode_segment(std::string_view seg, std::vector<int32_t>& out_ids) const {
        if (seg.empty()) return;
        std::vector<CpSpan> cps;
        decode_all_cps(seg, cps);
        const size_t n = cps.size();
        size_t i = 0;
        size_t gap_beg = 0;
        while (i < n) {
            if (ucd::is_N(cps[i].cp)) {
                if (i > gap_beg) {
                    const uint32_t b0 = cps[gap_beg].off;
                    const uint32_t b1 = cps[i - 1].end;
                    stage2_split(seg.substr(b0, b1 - b0), out_ids);
                }
                size_t j = i + 1;
                while (j < n && (j - i) < 3 && ucd::is_N(cps[j].cp)) ++j;
                const uint32_t b0 = cps[i].off;
                const uint32_t b1 = cps[j - 1].end;
                stage2_split(seg.substr(b0, b1 - b0), out_ids);
                i = j;
                gap_beg = j;
            } else {
                ++i;
            }
        }
        if (n > gap_beg) {
            const uint32_t b0 = cps[gap_beg].off;
            const uint32_t b1 = cps[n - 1].end;
            stage2_split(seg.substr(b0, b1 - b0), out_ids);
        }
    }

    void bpe_piece(std::string_view raw_piece, std::vector<int32_t>& out_ids) const {
        if (raw_piece.empty()) return;
        if (raw_piece.size() <= 64) {
            std::string key(raw_piece);
            BpeCacheShard& sh = bpe_shards_[fnv1a_shard(raw_piece)];
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                auto it = sh.map.find(key);
                if (it != sh.map.end()) {
                    out_ids.insert(out_ids.end(), it->second.begin(), it->second.end());
                    return;
                }
            }
            std::vector<int32_t> local;
            bpe_compute(raw_piece, local);
            out_ids.insert(out_ids.end(), local.begin(), local.end());
            {
                std::lock_guard<std::mutex> lk(sh.mu);
                if (sh.map.size() >= kBpeShardCap) sh.map.clear();
                sh.map.emplace(std::move(key), std::move(local));
            }
            return;
        }
        bpe_compute(raw_piece, out_ids);
    }

    void bpe_compute(std::string_view raw_piece, std::vector<int32_t>& out_ids) const {
        std::vector<int32_t> sym;
        sym.reserve(raw_piece.size());
        for (unsigned char uc : raw_piece) {
            const int32_t id = byte_tok_id_[(size_t)uc];
            if (id >= 0) sym.push_back(id);
        }
        if (sym.size() <= 1) {
            out_ids.insert(out_ids.end(), sym.begin(), sym.end());
            return;
        }
        for (;;) {
            int32_t best_rank = INT32_MAX;
            int32_t best_a = -1, best_b = -1, best_m = -1;
            for (size_t j = 0; j + 1 < sym.size(); ++j) {
                auto it = merges_.find(pair_key(sym[j], sym[j + 1]));
                if (it != merges_.end() && it->second.rank < best_rank) {
                    best_rank = it->second.rank;
                    best_a = sym[j];
                    best_b = sym[j + 1];
                    best_m = it->second.merged_id;
                }
            }
            if (best_rank == INT32_MAX) break;
            size_t w = 0;
            for (size_t j = 0; j < sym.size();) {
                if (j + 1 < sym.size() && sym[j] == best_a && sym[j + 1] == best_b) {
                    sym[w++] = best_m;
                    j += 2;
                } else {
                    sym[w++] = sym[j++];
                }
            }
            sym.resize(w);
            if (sym.size() <= 1) break;
        }
        out_ids.insert(out_ids.end(), sym.begin(), sym.end());
    }

    std::unordered_map<std::string, int32_t>  vocab_;
    std::unordered_map<uint64_t, MergeVal>    merges_;
    std::vector<TrieNode>                     added_trie_;
    std::array<int32_t, 256>                  byte_tok_id_{};

    mutable std::array<BpeCacheShard, kBpeShards> bpe_shards_;
};

/* =================================================== Persistent Parallel I/O Worker Pool */

class IoWorkerPool {
public:
    IoWorkerPool() = default;
    ~IoWorkerPool() { shutdown(); }

    IoWorkerPool(const IoWorkerPool&) = delete;
    IoWorkerPool& operator=(const IoWorkerPool&) = delete;

    void start(size_t n_threads) {
        shutdown();
        if (n_threads <= 1) return;
        const size_t n_workers = n_threads - 1u;  /* calling thread also executes tasks */
        stop_ = false;
        gen_ = 0;
        workers_.reserve(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

    bool active() const { return !workers_.empty(); }
    size_t total_threads() const { return workers_.size() + 1u; }

    /* Runs fn(idx) for every idx in [0, count) across calling thread + worker pool. */
    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        if (count == 0) return;
        if (workers_.empty() || count == 1) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        task_fn_ = [&](size_t idx) { fn(idx); };
        count_   = count;
        next_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_ = workers_.size();
            ++gen_;
        }
        cv_start_.notify_all();

        for (;;) {
            const size_t idx = next_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= count) break;
            fn(idx);
        }

        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return pending_ == 0; });
        task_fn_ = nullptr;
    }

private:
    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stop_) return;
            }
            const size_t n = count_;
            for (;;) {
                const size_t idx = next_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                task_fn_(idx);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) cv_done_.notify_one();
            }
        }
    }

    std::mutex                    run_mu_;
    std::mutex                    mu_;
    std::condition_variable       cv_start_;
    std::condition_variable       cv_done_;
    std::vector<std::thread>      workers_;
    bool                          stop_    = false;
    uint64_t                      gen_     = 0;
    size_t                        pending_ = 0;
    size_t                        count_   = 0;
    std::atomic<size_t>           next_{0};
    std::function<void(size_t)>   task_fn_;
};

/* ====================================== 24-Head Hasher + pread/mmap FP8 Reader + LRU */

class Layer1EngramReader {
public:
    static constexpr int kHeads   = 24;
    static constexpr int kHeadDim = 256;
    static constexpr int kDim     = kHeads * kHeadDim;  /* 6144 */
    static constexpr int kQ4Groups = 4;                 /* 4 x 64-element groups per 256-dim head */
    static constexpr int kQ4CodesBytes = kHeadDim / 2;  /* 128 bytes packed nibbles */

    enum class TableFormat {
        None = 0,
        Fp8Ue8m0 = 1,          /* DeepSeek-V4.1 FP8 E4M3 [N,256] + UE8M0 [N,8] (2 preads/row) */
        Q4G64RowInterleaved = 2, /* Packed Q4 g64 [N, 136|144] U8 (1 pread/row) */
    };

    enum class Q4ScaleDtype {
        F16 = 0,   /* 2B IEEE binary16 scale -> 136 B/row (~48.71 GiB for 384.6M rows) */
        BF16 = 1,  /* 2B bfloat16 scale      -> 136 B/row (~48.71 GiB) */
        F32 = 2,   /* 4B float32 scale       -> 144 B/row (~51.58 GiB, bit-exact to sim_qbits=4) */
    };

    enum class Q4RowLayout {
        ScalesThenCodes = 0,     /* [4 scales][128B nibbles] (naturally aligned, canonical default) */
        InterleavedScaleFirst = 1, /* 4 x [1 scale][32B nibbles] */
    };

    Layer1EngramReader() { init_luts(); }

    ~Layer1EngramReader() { close(); }

    Layer1EngramReader(const Layer1EngramReader&) = delete;
    Layer1EngramReader& operator=(const Layer1EngramReader&) = delete;

    void wait_preload_done() {
        for (auto& th : prefault_threads_) {
            if (th.joinable()) th.join();
        }
        prefault_threads_.clear();
    }

    void close() {
        stop_prefault_.store(true, std::memory_order_relaxed);
        wait_preload_done();
        if (mmap_ptr_ && mmap_bytes_ > 0) {
            ::munmap(const_cast<uint8_t*>(mmap_ptr_), mmap_bytes_);
        }
        mmap_ptr_   = nullptr;
        mmap_bytes_ = 0;
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        table_format_  = TableFormat::None;
        q4_row_bytes_  = 0;
    }

    /* Loads engram-L1.json (or engram.json), donor tokenizer.json, and opens Layer-1 table
     * safetensors file (O_RDONLY, optional mmap + MADV_WILLNEED background pre-fault).
     * sim_qbits: 0 exact FP8, 4 Q4 g64, 3 Q3 g64, 2 Q2 g64. */
    bool open(const std::string& tables_dir, size_t cache_rows = 65536,
              const std::string& explicit_donor_tok = "", bool require_table_file = true,
              std::string* err = nullptr, bool preload = false, int sim_qbits = 0,
              size_t prefault_threads = 8) {
        close();
        if (sim_qbits != 0 && sim_qbits != 2 && sim_qbits != 3 && sim_qbits != 4) {
            if (err) *err = "engram-sim-qbits must be 0, 2, 3, or 4";
            return false;
        }
        sim_qbits_ = sim_qbits;
        reset_cache(cache_rows);
        pread_calls_.store(0, std::memory_order_relaxed);
        mmap_reads_.store(0, std::memory_order_relaxed);

        std::string cfg_path = path_join(tables_dir, "engram-L1.json");
        if (!file_exists(cfg_path)) cfg_path = path_join(tables_dir, "engram.json");
        if (!file_exists(cfg_path)) {
            if (err) *err = "engram-L1.json (or engram.json) not found under: " + tables_dir;
            return false;
        }

        std::string cfg_txt;
        if (!read_file_all(cfg_path, &cfg_txt, err)) return false;

        std::vector<int64_t> primes_v, mult_v;
        int64_t pad_v = -1;
        token_map_.clear();
        std::string tip_path;

        JsonCursor jc(cfg_txt);
        const bool ok_cfg = jc.for_each_object_member([&](const std::string& k) -> bool {
            if (k == "primes") {
                return jc.for_each_array_elem([&]() -> bool {
                    int64_t v = 0;
                    if (!jc.parse_i64(v)) return false;
                    primes_v.push_back(v);
                    return true;
                });
            }
            if (k == "multipliers") {
                return jc.for_each_array_elem([&]() -> bool {
                    int64_t v = 0;
                    if (!jc.parse_i64(v)) return false;
                    mult_v.push_back(v);
                    return true;
                });
            }
            if (k == "pad_id") return jc.parse_i64(pad_v);
            if (k == "token_map") {
                return jc.for_each_array_elem([&]() -> bool {
                    int64_t v = 0;
                    if (!jc.parse_i64(v)) return false;
                    token_map_.push_back((int32_t)v);
                    return true;
                });
            }
            if (k == "tables_in_place") {
                if (jc.peek() == 'n') return jc.parse_null();
                return jc.for_each_object_member([&](const std::string& lk) -> bool {
                    if (lk == "1") {
                        return jc.for_each_object_member([&](const std::string& pk) -> bool {
                            if (pk == "path") return jc.parse_string(tip_path);
                            return jc.skip_value();
                        });
                    }
                    return jc.skip_value();
                });
            }
            return jc.skip_value();
        });

        if (!ok_cfg || primes_v.size() < kHeads || mult_v.size() < 4 || pad_v < 0 ||
            token_map_.empty()) {
            if (err) *err = "invalid engram-L1.json config: " + cfg_path;
            return false;
        }
        int64_t run = 0;
        for (int i = 0; i < kHeads; ++i) {
            if (primes_v[(size_t)i] <= 0) {
                if (err) *err = "non-positive prime in engram-L1.json";
                return false;
            }
            primes_[(size_t)i]  = primes_v[(size_t)i];
            offsets_[(size_t)i] = run;
            run += primes_v[(size_t)i];
        }
        total_rows_ = run;
        for (int i = 0; i < 4; ++i) mult_[(size_t)i] = (uint64_t)mult_v[(size_t)i];
        pad_id_ = pad_v;

        const std::string tok_path = explicit_donor_tok.empty()
            ? path_join(tables_dir, "tokenizer.json")
            : explicit_donor_tok;
        if (!donor_tok_.load_from_file(tok_path, err)) return false;

        std::string st_path = path_join(path_join(tables_dir, "engram-tables"), "engram-L1-q4-g64.safetensors");
        if (!file_exists(st_path)) {
            if (file_exists(path_join(tables_dir, "engram-L1-q4-g64.safetensors")))
                st_path = path_join(tables_dir, "engram-L1-q4-g64.safetensors");
            else if (file_exists(path_join(path_join(tables_dir, "engram-tables"), "engram-L1.safetensors")))
                st_path = path_join(path_join(tables_dir, "engram-tables"), "engram-L1.safetensors");
            else if (!tip_path.empty() && file_exists(tip_path))
                st_path = tip_path;
            else if (file_exists(path_join(tables_dir, "model-00047-of-00048.safetensors")))
                st_path = path_join(tables_dir, "model-00047-of-00048.safetensors");
            else if (file_exists(path_join(tables_dir, "engram-L1.safetensors")))
                st_path = path_join(tables_dir, "engram-L1.safetensors");
        }

        if (!file_exists(st_path)) {
            if (!require_table_file) return true;
            if (err) *err = "Layer-1 Engram safetensors table not found under: " + tables_dir;
            return false;
        }
        return open_table_safetensors(st_path, err, preload, prefault_threads);
    }

    bool open_table_safetensors(const std::string& st_path, std::string* err = nullptr,
                                bool preload = false, size_t prefault_threads = 8) {
        close();
        const int fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "cannot open Layer-1 Engram table: " + st_path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            if (err) *err = "Layer-1 Engram table too small: " + st_path;
            return false;
        }
        const uint64_t fsz = (uint64_t)st.st_size;
        uint8_t hlen_raw[8] = {};
        if (!pread_exact(fd, hlen_raw, 8, 0)) {
            ::close(fd);
            if (err) *err = "cannot read Layer-1 table header len: " + st_path;
            return false;
        }
        uint64_t hlen = 0;
        for (int i = 0; i < 8; ++i) hlen |= ((uint64_t)hlen_raw[i]) << (8 * i);
        if (hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > fsz) {
            ::close(fd);
            if (err) *err = "invalid Layer-1 table header len: " + st_path;
            return false;
        }
        std::string hdr((size_t)hlen, '\0');
        if (!pread_exact(fd, hdr.data(), (size_t)hlen, 8)) {
            ::close(fd);
            if (err) *err = "cannot read Layer-1 table header: " + st_path;
            return false;
        }

        StTensorInfo tw, ts, tq4;
        std::string meta_scale_dtype;
        std::string meta_row_layout;
        std::string meta_nibble_enc;
        JsonCursor jc(hdr);
        const bool parsed = jc.for_each_object_member([&](const std::string& key) -> bool {
            if (key == "__metadata__") {
                return jc.for_each_object_member([&](const std::string& mk) -> bool {
                    std::string mv;
                    if (!jc.parse_string(mv)) return jc.skip_value();
                    if (mk == "scale_dtype") meta_scale_dtype = mv;
                    else if (mk == "row_layout" || mk == "group_layout") meta_row_layout = mv;
                    else if (mk == "nibble_encoding" || mk == "nibble_order") meta_nibble_enc = mv;
                    return true;
                });
            }
            if (key == "layers.1.engram.embed.weight") return parse_st_tensor_entry(jc, tw);
            if (key == "layers.1.engram.embed.scale")  return parse_st_tensor_entry(jc, ts);
            if (key == "layers.1.engram.embed.q4g64" ||
                key == "layers.1.engram.embed.q4_g64_rows")
                return parse_st_tensor_entry(jc, tq4);
            return jc.skip_value();
        });
        if (!parsed) {
            ::close(fd);
            if (err) *err = "failed to parse Layer-1 table safetensors header: " + st_path;
            return false;
        }
        const uint64_t base = 8ull + hlen;
        if (tq4.present) {
            if (sim_qbits_ != 0) {
                ::close(fd);
                if (err) *err = "engram-sim-qbits must be 0 when reading a native Q4 g64 table: " + st_path;
                return false;
            }
            if (tq4.dtype != "U8" || tq4.shape.size() != 2 || base + tq4.off_end > fsz) {
                ::close(fd);
                if (err) *err = "invalid Q4 g64 table tensor dtype/shape/bounds: " + st_path;
                return false;
            }
            const int64_t q_rows = tq4.shape[0];
            const int64_t q_rbytes = tq4.shape[1];
            const uint64_t q_bytes = tq4.off_end - tq4.off_beg;
            if (q_rows < total_rows_ || (q_rbytes != 136 && q_rbytes != 144) ||
                q_bytes != (uint64_t)q_rows * (uint64_t)q_rbytes) {
                ::close(fd);
                if (err) *err = "invalid Q4 g64 table row count or row_bytes (expected 136 or 144): " + st_path;
                return false;
            }
            Q4ScaleDtype sdt = (q_rbytes == 144) ? Q4ScaleDtype::F32 : Q4ScaleDtype::F16;
            if (!meta_scale_dtype.empty()) {
                if (meta_scale_dtype == "F16" || meta_scale_dtype == "f16") sdt = Q4ScaleDtype::F16;
                else if (meta_scale_dtype == "BF16" || meta_scale_dtype == "bf16") sdt = Q4ScaleDtype::BF16;
                else if (meta_scale_dtype == "F32" || meta_scale_dtype == "f32") sdt = Q4ScaleDtype::F32;
                else {
                    ::close(fd);
                    if (err) *err = "unsupported Q4 g64 scale_dtype: " + meta_scale_dtype;
                    return false;
                }
            }
            const int64_t want_rbytes = (sdt == Q4ScaleDtype::F32) ? 144 : 136;
            if (q_rbytes != want_rbytes) {
                ::close(fd);
                if (err) *err = "Q4 g64 scale_dtype disagrees with row_bytes in: " + st_path;
                return false;
            }
            Q4RowLayout rlay = Q4RowLayout::ScalesThenCodes;
            if (!meta_row_layout.empty()) {
                if (meta_row_layout == "scales_then_codes") rlay = Q4RowLayout::ScalesThenCodes;
                else if (meta_row_layout == "interleaved_scale_first") rlay = Q4RowLayout::InterleavedScaleFirst;
                else {
                    ::close(fd);
                    if (err) *err = "unsupported Q4 g64 row_layout: " + meta_row_layout;
                    return false;
                }
            }
            bool signed_twos = false;
            if (!meta_nibble_enc.empty()) {
                if (meta_nibble_enc == "offset8" || meta_nibble_enc == "lo_even_hi_odd_bias8")
                    signed_twos = false;
                else if (meta_nibble_enc == "signed_twos") signed_twos = true;
                else {
                    ::close(fd);
                    if (err) *err = "unsupported Q4 g64 nibble_encoding: " + meta_nibble_enc;
                    return false;
                }
            }
            fd_            = fd;
            w_off_         = base + tq4.off_beg;
            s_off_         = 0;
            table_rows_    = q_rows;
            file_bytes_    = fsz;
            table_format_  = TableFormat::Q4G64RowInterleaved;
            q4_row_bytes_  = (size_t)q_rbytes;
            q4_scale_dt_   = sdt;
            q4_row_layout_ = rlay;
            q4_signed_twos_ = signed_twos;
        } else {
            if (!tw.present || !ts.present) {
                ::close(fd);
                if (err) {
                    *err = "Layer-1 table missing layers.1.engram.embed.{weight,scale} or q4_g64_rows: " +
                           st_path;
                }
                return false;
            }
            const uint64_t w_bytes = tw.off_end - tw.off_beg;
            const uint64_t s_bytes = ts.off_end - ts.off_beg;
            if (base + tw.off_end > fsz || base + ts.off_end > fsz ||
                (w_bytes % kHeadDim) != 0 || (s_bytes % 8u) != 0) {
                ::close(fd);
                if (err) *err = "Layer-1 table weight/scale tensor bounds invalid: " + st_path;
                return false;
            }
            const int64_t w_rows = (int64_t)(w_bytes / kHeadDim);
            const int64_t s_rows = (int64_t)(s_bytes / 8u);
            if (w_rows != s_rows || w_rows < total_rows_) {
                ::close(fd);
                if (err) {
                    *err = "Layer-1 table row count (" + std::to_string(w_rows) + "/" +
                           std::to_string(s_rows) + ") smaller than sum(primes) (" +
                           std::to_string(total_rows_) + ")";
                }
                return false;
            }

            fd_            = fd;
            w_off_         = base + tw.off_beg;
            s_off_         = base + ts.off_beg;
            table_rows_    = w_rows;
            file_bytes_    = fsz;
            table_format_  = TableFormat::Fp8Ue8m0;
            q4_row_bytes_  = 0;
        }

        if (preload) {
            void* mp = ::mmap(nullptr, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd_, 0);
            if (mp == MAP_FAILED) {
                close();
                if (err) *err = "mmap failed for engram-preload on: " + st_path;
                return false;
            }
            mmap_ptr_   = static_cast<const uint8_t*>(mp);
            mmap_bytes_ = (size_t)fsz;
            (void)::madvise(mp, mmap_bytes_, MADV_WILLNEED);

            const size_t n_pf = std::max<size_t>(1u, std::min<size_t>(prefault_threads, 8u));
            stop_prefault_.store(false, std::memory_order_relaxed);
            const size_t chunk = (mmap_bytes_ + n_pf - 1u) / n_pf;
            prefault_threads_.reserve(n_pf);
            for (size_t t = 0; t < n_pf; ++t) {
                const size_t beg = t * chunk;
                const size_t end = std::min(mmap_bytes_, beg + chunk);
                if (beg >= end) continue;
                prefault_threads_.emplace_back([this, beg, end]() {
                    uint64_t acc = 0;
                    size_t pages = 0;
                    for (size_t p = beg; p < end; p += 4096u) {
                        acc += mmap_ptr_[p];
                        if ((++pages & 255u) == 0u &&
                            stop_prefault_.load(std::memory_order_relaxed)) {
                            break;
                        }
                    }
                    prefault_sink_.fetch_xor(acc, std::memory_order_relaxed);
                });
            }
        }
        return true;
    }

    void set_sim_qbits(int qbits) {
        if (qbits == 0 || qbits == 2 || qbits == 3 || qbits == 4) {
            sim_qbits_ = qbits;
            reset_cache(cache_cap_);
        }
    }

    static int64_t splitmix64_within_bucket(int64_t rem, int64_t prime, int head_idx) {
        uint64_t z = (uint64_t)rem + 0x9E3779B97F4A7C15ull * (uint64_t)(head_idx + 1);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        return (int64_t)(z % (uint64_t)prime);
    }

    bool hash_window(std::string_view text, int64_t out_ids[kHeads],
                     bool shuffled = false) const {
        std::vector<int32_t> ids;
        donor_tok_.encode(text, ids);
        if (ids.empty()) return false;
        return hash_donor_ids(ids.data(), ids.size(), out_ids, shuffled);
    }

    bool hash_donor_ids(const int32_t* ids, size_t n_ids, int64_t out_ids[kHeads],
                        bool shuffled = false) const {
        if (!ids || n_ids == 0) return false;
        const size_t pos = n_ids - 1;
        int64_t tok[4] = { 0, 0, 0, 0 };
        bool blocked = false;
        for (size_t s = 0; s < 4; ++s) {
            const int32_t tid = (pos >= s) ? ids[pos - s] : ids[0];
            const int32_t src = (tid >= 0 && (size_t)tid < token_map_.size())
                                    ? token_map_[(size_t)tid]
                                    : -1;
            blocked = blocked || (pos < s) || (src == -1);
            tok[s] = blocked ? pad_id_ : (int64_t)src;
        }
        uint64_t rolling = (uint64_t)tok[0] * mult_[0];
        for (int i = 1; i < 4; ++i) {
            rolling ^= (uint64_t)tok[i] * mult_[(size_t)i];
            const int64_t sr = (int64_t)rolling;
            const int b0 = (i - 1) * 8;
            for (int h = 0; h < 8; ++h) {
                const int idx = b0 + h;
                const int64_t p = primes_[(size_t)idx];
                int64_t rem = sr % p;
                if (rem < 0) rem += p;
                if (shuffled) rem = splitmix64_within_bucket(rem, p, idx);
                out_ids[idx] = rem + offsets_[(size_t)idx];
            }
        }
        return true;
    }

    /* Decodes one 256-dim FP8 E4M3 + UE8M0 head row into BF16.
     * When sim_qbits_ == 0 (default), zero extra simulator code runs.
     * When sim_qbits_ in {2, 3, 4}, applies symmetric per-64-element Q{2,3,4} g64 simulation. */
    void dequant_head_row(const uint8_t w[kHeadDim], const uint8_t s[8],
                          uint16_t dst_256[kHeadDim]) const {
        if (sim_qbits_ == 0) {
            for (int g = 0; g < 8; ++g) {
                const float sc = e8_lut_[s[g]];
                const int base = g * 32;
                for (int j = 0; j < 32; ++j)
                    dst_256[base + j] = f32_to_bf16_rne(e4_lut_[w[base + j]] * sc);
            }
            return;
        }
        const float qmax = (float)((1 << (sim_qbits_ - 1)) - 1);
        float vals[64];
        for (int g64 = 0; g64 < 4; ++g64) {
            const int base = g64 * 64;
            const float sc0 = e8_lut_[s[g64 * 2 + 0]];
            const float sc1 = e8_lut_[s[g64 * 2 + 1]];
            float max_abs = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = e4_lut_[w[base + j]] * sc0;
                vals[j] = v;
                const float a = std::fabs(v);
                if (a > max_abs) max_abs = a;
            }
            for (int j = 0; j < 32; ++j) {
                const float v = e4_lut_[w[base + 32 + j]] * sc1;
                vals[32 + j] = v;
                const float a = std::fabs(v);
                if (a > max_abs) max_abs = a;
            }
            if (max_abs == 0.0f) {
                std::memset(dst_256 + base, 0, 64u * sizeof(uint16_t));
                continue;
            }
            const float scale = max_abs / qmax;
            const float inv_scale = 1.0f / scale;
            for (int j = 0; j < 64; ++j) {
                float q = std::roundf(vals[j] * inv_scale);
                if (q > qmax) q = qmax;
                else if (q < -qmax) q = -qmax;
                if (q == 0.0f) q = 0.0f;  /* canonical +0.0 matching integer Q4/Q3/Q2 decode */
                dst_256[base + j] = f32_to_bf16_rne(q * scale);
            }
        }
    }

    /* Packs 256 FP32 values (4 groups of 64) into one native Q4 g64 row (136 B for F16/BF16,
     * 144 B for F32). Symmetric qmax=7 matches Goal-5 sim_qbits=4 exactly. */
    static size_t pack_head_row_q4_g64(const float vals[kHeadDim], uint8_t* dst,
                                       Q4ScaleDtype sdt = Q4ScaleDtype::F16,
                                       Q4RowLayout layout = Q4RowLayout::ScalesThenCodes,
                                       bool signed_twos = false) {
        const size_t sb = (sdt == Q4ScaleDtype::F32) ? 4u : 2u;
        const size_t row_bytes = (size_t)kQ4Groups * sb + (size_t)kQ4CodesBytes;
        auto write_scale = [&](uint8_t* p, float sc) {
            if (sdt == Q4ScaleDtype::F32) {
                std::memcpy(p, &sc, 4u);
            } else if (sdt == Q4ScaleDtype::BF16) {
                const uint16_t b = f32_to_bf16_rne(sc);
                std::memcpy(p, &b, 2u);
            } else {
                const uint16_t h = f32_to_f16_rne(sc);
                std::memcpy(p, &h, 2u);
            }
        };
        auto enc_nib = [&](int q) -> uint8_t {
            if (signed_twos) return (uint8_t)(q & 0x0F);
            return (uint8_t)(q + 8);
        };
        for (int g = 0; g < kQ4Groups; ++g) {
            const float* vg = vals + g * 64;
            float max_abs = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float a = std::fabs(vg[j]);
                if (a > max_abs) max_abs = a;
            }
            const float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            uint8_t* sp = (layout == Q4RowLayout::ScalesThenCodes)
                              ? (dst + (size_t)g * sb)
                              : (dst + (size_t)g * (sb + 32u));
            uint8_t* cp = (layout == Q4RowLayout::ScalesThenCodes)
                              ? (dst + (size_t)kQ4Groups * sb + (size_t)g * 32u)
                              : (sp + sb);
            write_scale(sp, scale);
            for (int b = 0; b < 32; ++b) {
                int q0 = 0, q1 = 0;
                if (scale > 0.0f) {
                    q0 = (int)std::roundf(vg[2 * b + 0] * inv_scale);
                    q1 = (int)std::roundf(vg[2 * b + 1] * inv_scale);
                    if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
                    if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
                }
                cp[b] = (uint8_t)(enc_nib(q0) | (uint8_t)(enc_nib(q1) << 4));
            }
        }
        return row_bytes;
    }

    /* Decodes one native Q4 g64 row-interleaved head row (136 or 144 B) into 256 BF16 values. */
    void dequant_head_row_q4_g64(const uint8_t* row_buf, uint16_t dst_256[kHeadDim]) const {
        const size_t sb = (q4_scale_dt_ == Q4ScaleDtype::F32) ? 4u : 2u;
        auto read_scale = [&](const uint8_t* p) -> float {
            if (q4_scale_dt_ == Q4ScaleDtype::F32) {
                float f = 0.0f;
                std::memcpy(&f, p, 4u);
                return f;
            }
            uint16_t u = 0;
            std::memcpy(&u, p, 2u);
            return (q4_scale_dt_ == Q4ScaleDtype::BF16) ? bf16_to_f32(u) : f16_to_f32(u);
        };
        for (int g = 0; g < kQ4Groups; ++g) {
            const uint8_t* sp = (q4_row_layout_ == Q4RowLayout::ScalesThenCodes)
                                    ? (row_buf + (size_t)g * sb)
                                    : (row_buf + (size_t)g * (sb + 32u));
            const uint8_t* cp = (q4_row_layout_ == Q4RowLayout::ScalesThenCodes)
                                    ? (row_buf + (size_t)kQ4Groups * sb + (size_t)g * 32u)
                                    : (sp + sb);
            const float sc = read_scale(sp);
            const int base = g * 64;
            if (sc == 0.0f) {
                std::memset(dst_256 + base, 0, 64u * sizeof(uint16_t));
                continue;
            }
            for (int b = 0; b < 32; ++b) {
                const uint8_t byte = cp[b];
                const int lo = (int)(byte & 0x0Fu);
                const int hi = (int)(byte >> 4);
                const int q0 = q4_signed_twos_ ? ((lo >= 8) ? (lo - 16) : lo) : (lo - 8);
                const int q1 = q4_signed_twos_ ? ((hi >= 8) ? (hi - 16) : hi) : (hi - 8);
                dst_256[base + 2 * b + 0] = f32_to_bf16_rne((float)q0 * sc);
                dst_256[base + 2 * b + 1] = f32_to_bf16_rne((float)q1 * sc);
            }
        }
    }

    bool lookup_cached_bf16(int64_t row_id, uint16_t dst_256[kHeadDim]) const {
        CacheShard& sh = shard_for(row_id);
        std::lock_guard<std::mutex> lk(sh.mu);
        auto it = sh.map.find(row_id);
        if (it == sh.map.end()) return false;
        sh.lru.splice(sh.lru.begin(), sh.lru, it->second);
        std::memcpy(dst_256, it->second->vals.data(), kHeadDim * sizeof(uint16_t));
        cache_hits_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool read_row_bf16(int64_t row_id, uint16_t dst_256[kHeadDim]) const {
        if (fd_ < 0 || row_id < 0 || row_id >= table_rows_) return false;
        if (mmap_ptr_ != nullptr) {
            if (table_format_ == TableFormat::Q4G64RowInterleaved) {
                const uint8_t* rowp = mmap_ptr_ + w_off_ + (uint64_t)row_id * (uint64_t)q4_row_bytes_;
                dequant_head_row_q4_g64(rowp, dst_256);
            } else {
                const uint8_t* w = mmap_ptr_ + w_off_ + (uint64_t)row_id * (uint64_t)kHeadDim;
                const uint8_t* s = mmap_ptr_ + s_off_ + (uint64_t)row_id * 8ull;
                dequant_head_row(w, s, dst_256);
            }
            mmap_reads_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        if (lookup_cached_bf16(row_id, dst_256)) return true;
        return fetch_miss_and_cache(row_id, dst_256);
    }

    bool gather_6144_bf16(const int64_t hids[kHeads], uint16_t* dst_6144,
                          IoWorkerPool* pool = nullptr) const {
        if (mmap_ptr_ != nullptr) {
            for (int h = 0; h < kHeads; ++h) {
                if (!read_row_bf16(hids[h], dst_6144 + (size_t)h * kHeadDim)) return false;
            }
            return true;
        }
        int miss_h[kHeads];
        int n_miss = 0;
        for (int h = 0; h < kHeads; ++h) {
            if (hids[h] < 0 || hids[h] >= table_rows_) return false;
            if (!lookup_cached_bf16(hids[h], dst_6144 + (size_t)h * kHeadDim))
                miss_h[n_miss++] = h;
        }
        if (n_miss == 0) return true;
        if (n_miss >= 2 && pool && pool->active()) {
            std::atomic<bool> ok{true};
            pool->parallel_for((size_t)n_miss, [&](size_t idx) {
                const int h = miss_h[idx];
                if (!fetch_miss_and_cache(hids[h], dst_6144 + (size_t)h * kHeadDim))
                    ok.store(false, std::memory_order_relaxed);
            });
            return ok.load(std::memory_order_relaxed);
        }
        for (int i = 0; i < n_miss; ++i) {
            const int h = miss_h[i];
            if (!fetch_miss_and_cache(hids[h], dst_6144 + (size_t)h * kHeadDim)) return false;
        }
        return true;
    }

    const DeepSeekDonorTokenizer& donor_tokenizer() const { return donor_tok_; }
    bool        table_open() const { return fd_ >= 0; }
    bool        is_mmap() const { return mmap_ptr_ != nullptr; }
    bool        is_q4_g64() const { return table_format_ == TableFormat::Q4G64RowInterleaved; }
    TableFormat table_format() const { return table_format_; }
    size_t      q4_row_bytes() const { return q4_row_bytes_; }
    int         sim_qbits() const { return sim_qbits_; }
    int64_t  total_rows() const { return total_rows_; }
    uint64_t pread_calls() const { return pread_calls_.load(std::memory_order_relaxed); }
    uint64_t mmap_reads() const { return mmap_reads_.load(std::memory_order_relaxed); }
    uint64_t cache_hits() const { return cache_hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return cache_misses_.load(std::memory_order_relaxed); }

    size_t cache_size() const {
        size_t total = 0;
        for (size_t i = 0; i < n_shards_; ++i) {
            std::lock_guard<std::mutex> lk(shards_[i].mu);
            total += shards_[i].lru.size();
        }
        return total;
    }

private:
    static constexpr size_t kMaxShards = 16;

    struct CacheEntry {
        int64_t                        row_id = -1;
        std::array<uint16_t, kHeadDim> vals{};
    };

    struct CacheShard {
        size_t cap = 1;
        mutable std::mutex mu;
        mutable std::list<CacheEntry> lru;
        mutable std::unordered_map<int64_t, std::list<CacheEntry>::iterator> map;
    };

    void reset_cache(size_t cache_rows) {
        cache_cap_ = cache_rows > 0 ? cache_rows : 1u;
        n_shards_  = (cache_cap_ >= 64u) ? kMaxShards : 1u;
        const size_t base_cap = cache_cap_ / n_shards_;
        const size_t rem_cap  = cache_cap_ % n_shards_;
        for (size_t i = 0; i < kMaxShards; ++i) {
            std::lock_guard<std::mutex> lk(shards_[i].mu);
            shards_[i].lru.clear();
            shards_[i].map.clear();
            shards_[i].cap = (i < n_shards_) ? (base_cap + (i < rem_cap ? 1u : 0u)) : 0u;
        }
        cache_hits_.store(0, std::memory_order_relaxed);
        cache_misses_.store(0, std::memory_order_relaxed);
    }

    CacheShard& shard_for(int64_t row_id) const {
        if (n_shards_ <= 1u) return shards_[0];
        return shards_[(size_t)((uint64_t)row_id & (kMaxShards - 1u))];
    }

    bool fetch_miss_and_cache(int64_t row_id, uint16_t dst_256[kHeadDim]) const {
        if (fd_ < 0 || row_id < 0 || row_id >= table_rows_) return false;
        std::array<uint16_t, kHeadDim> row{};
        if (table_format_ == TableFormat::Q4G64RowInterleaved) {
            uint8_t row_buf[144];
            if (!pread_exact(fd_, row_buf, q4_row_bytes_,
                             w_off_ + (uint64_t)row_id * (uint64_t)q4_row_bytes_))
                return false;
            pread_calls_.fetch_add(1, std::memory_order_relaxed);
            dequant_head_row_q4_g64(row_buf, row.data());
        } else {
            uint8_t w[kHeadDim];
            uint8_t s[8];
            if (!pread_exact(fd_, w, kHeadDim, w_off_ + (uint64_t)row_id * (uint64_t)kHeadDim) ||
                !pread_exact(fd_, s, 8, s_off_ + (uint64_t)row_id * 8ull))
                return false;
            pread_calls_.fetch_add(2, std::memory_order_relaxed);
            dequant_head_row(w, s, row.data());
        }
        std::memcpy(dst_256, row.data(), kHeadDim * sizeof(uint16_t));

        CacheShard& sh = shard_for(row_id);
        std::lock_guard<std::mutex> lk(sh.mu);
        cache_misses_.fetch_add(1, std::memory_order_relaxed);
        auto it = sh.map.find(row_id);
        if (it != sh.map.end()) {
            sh.lru.splice(sh.lru.begin(), sh.lru, it->second);
        } else if (sh.cap > 0) {
            sh.lru.push_front(CacheEntry{ row_id, row });
            sh.map[row_id] = sh.lru.begin();
            while (sh.lru.size() > sh.cap) {
                sh.map.erase(sh.lru.back().row_id);
                sh.lru.pop_back();
            }
        }
        return true;
    }

    void init_luts() {
        for (int i = 0; i < 256; ++i) {
            const int s = (i >> 7) & 1;
            const int e = (i >> 3) & 0xF;
            const int m = i & 7;
            float d = 0.0f;
            if (e == 15 && m == 7) {
                d = 0.0f;
            } else if (e == 0) {
                d = (float)m * std::ldexp(1.0f, -9);
            } else {
                d = (1.0f + (float)m / 8.0f) * std::ldexp(1.0f, e - 7);
            }
            e4_lut_[(size_t)i] = s ? -d : d;
            e8_lut_[(size_t)i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
        }
    }

    std::array<int64_t, kHeads>  primes_{};
    std::array<int64_t, kHeads>  offsets_{};
    std::array<uint64_t, 4>      mult_{};
    int64_t                      pad_id_     = 2;
    int64_t                      total_rows_ = 0;
    std::vector<int32_t>         token_map_;
    DeepSeekDonorTokenizer       donor_tok_;

    int            fd_            = -1;
    uint64_t       w_off_         = 0;
    uint64_t       s_off_         = 0;
    int64_t        table_rows_    = 0;
    uint64_t       file_bytes_    = 0;
    const uint8_t* mmap_ptr_      = nullptr;
    size_t         mmap_bytes_    = 0;
    int            sim_qbits_     = 0;
    TableFormat    table_format_  = TableFormat::None;
    size_t         q4_row_bytes_  = 0;
    Q4ScaleDtype   q4_scale_dt_   = Q4ScaleDtype::F16;
    Q4RowLayout    q4_row_layout_ = Q4RowLayout::ScalesThenCodes;
    bool           q4_signed_twos_ = false;

    std::atomic<bool>        stop_prefault_{false};
    std::atomic<uint64_t>    prefault_sink_{0};
    std::vector<std::thread> prefault_threads_;

    std::array<float, 256> e4_lut_{};
    std::array<float, 256> e8_lut_{};

    size_t                             cache_cap_ = 65536;
    size_t                             n_shards_  = kMaxShards;
    mutable std::array<CacheShard, kMaxShards> shards_;
    mutable std::atomic<uint64_t>      cache_hits_{0};
    mutable std::atomic<uint64_t>      cache_misses_{0};
    mutable std::atomic<uint64_t>      pread_calls_{0};
    mutable std::atomic<uint64_t>      mmap_reads_{0};
};

/* ============================================ Persistent Async Overlap Dispatcher */

class AsyncBatchRunner {
public:
    AsyncBatchRunner() {
        worker_ = std::thread([this]() { loop(); });
    }
    ~AsyncBatchRunner() { stop(); }

    AsyncBatchRunner(const AsyncBatchRunner&) = delete;
    AsyncBatchRunner& operator=(const AsyncBatchRunner&) = delete;

    void submit(std::function<bool()> job) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !in_flight_; });
        job_       = std::move(job);
        result_    = false;
        in_flight_ = true;
        has_job_   = true;
        cv_.notify_all();
    }

    bool wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !in_flight_; });
        return result_;
    }

    bool in_flight() const {
        std::lock_guard<std::mutex> lk(mu_);
        return in_flight_;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopped_) return;
            stopped_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

private:
    void loop() {
        for (;;) {
            std::function<bool()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return has_job_ || stopped_; });
                if (stopped_ && !has_job_) return;
                fn = std::move(job_);
                has_job_ = false;
            }
            const bool r = fn ? fn() : false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                result_    = r;
                in_flight_ = false;
            }
            cv_.notify_all();
        }
    }

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             worker_;
    std::function<bool()>   job_;
    bool                    has_job_   = false;
    bool                    in_flight_ = false;
    bool                    result_    = false;
    bool                    stopped_   = false;
};

/* ================================================== per-seq_id causal state & batch driver */

class EngramL1Host {
public:
    static constexpr size_t kSnapRingSize = 32;

    struct Config {
        std::string adapter_path;
        std::string tables_dir;
        std::string recipient_tok_path;
        std::string tensor_prefix       = "layer1.engram_graft";
        int64_t     expected_d_model    = 0;
        int64_t     expected_streams    = 0;
        int32_t     bos_id              = 0;
        int32_t     min_normal_token_id = 0;
        bool        sp_space_decode     = false;
        double      alpha               = 1.0;
        size_t      cache_rows          = 65536;
        size_t      max_seqs            = 64;
        size_t      suffix_bytes        = 64;
        size_t      io_threads          = 8;
        int         sim_qbits           = 0;
        bool        preload             = false;
        bool        shuffled            = false;
        bool        shape_probe_only    = false;
    };

    bool init(const Config& cfg, std::string* err = nullptr) {
        active_ = false;
        io_pool_.shutdown();
        reader_.close();

        bos_id_              = cfg.bos_id;
        min_normal_token_id_ = cfg.min_normal_token_id > 0 ? cfg.min_normal_token_id : 0;
        alpha_               = cfg.alpha;
        shuffled_            = cfg.shuffled;
        suffix_bytes_        = cfg.suffix_bytes > 0 ? cfg.suffix_bytes : 64u;
        io_threads_          = cfg.io_threads > 0 ? cfg.io_threads : 1u;
        max_tracked_seqs_    = std::max<size_t>(cfg.max_seqs * 8u, 256u);
        seqs_.clear();
        seq_lru_.clear();

        if (parse_engram_adapter_header(cfg.adapter_path, Layer1EngramReader::kDim,
                                        cfg.expected_d_model, &adapter_, err,
                                        cfg.tensor_prefix, cfg.expected_streams) != 0)
            return false;

        if (!cfg.shape_probe_only) {
            if (!recipient_.load_from_file(cfg.recipient_tok_path, cfg.sp_space_decode,
                                           min_normal_token_id_, err))
                return false;
            if (!reader_.open(cfg.tables_dir, cfg.cache_rows, "", true, err,
                              cfg.preload, cfg.sim_qbits, io_threads_))
                return false;
            if (io_threads_ > 1u) io_pool_.start(io_threads_);
        }

        active_ = true;
        return true;
    }

    RecipientVocab& recipient_mut() { return recipient_; }
    Layer1EngramReader& reader_mut() { return reader_; }
    EngramAdapterMeta& adapter_mut() { return adapter_; }

    void configure_for_test(int32_t bos_id, double alpha, bool shuffled, size_t max_seqs = 8,
                            int32_t min_normal_token_id = 0, size_t suffix_bytes = 64,
                            size_t io_threads = 1) {
        io_pool_.shutdown();
        bos_id_              = bos_id;
        min_normal_token_id_ = min_normal_token_id > 0 ? min_normal_token_id : 0;
        alpha_               = alpha;
        shuffled_            = shuffled;
        suffix_bytes_        = suffix_bytes > 0 ? suffix_bytes : 64u;
        io_threads_          = io_threads > 0 ? io_threads : 1u;
        max_tracked_seqs_    = std::max<size_t>(max_seqs * 8u, 256u);
        recipient_.set_min_normal_token_id(min_normal_token_id_);
        seqs_.clear();
        seq_lru_.clear();
        if (io_threads_ > 1u) io_pool_.start(io_threads_);
        active_ = true;
    }

    bool active() const { return active_; }
    const EngramAdapterMeta& adapter() const { return adapter_; }
    const Layer1EngramReader& reader() const { return reader_; }
    Layer1EngramReader& reader() { return reader_; }
    double alpha() const { return alpha_; }
    bool   shuffled() const { return shuffled_; }
    size_t suffix_bytes() const { return suffix_bytes_; }
    size_t io_threads() const { return io_threads_; }
    int32_t min_normal_token_id() const { return min_normal_token_id_; }

    /* Prepares [T, 6144] BF16 engram rows and [T] U8 validity mask on host.
     * Supports chunked prefill, decode, MTP / DFlash-2 linear verify + rollback, tree verify
     * (spec_parent), multi-sequence batches, BOS skip, control ID masking (< min_normal_token_id),
     * media row skip, and multi-threaded BPE + pread/mmap gather.
     * Returns true if at least one row in [0, T) is valid. */
    bool prepare_batch(int64_t T, int64_t n_seq, const int32_t* token_ids,
                       const int32_t* positions, const int32_t* cu_seqlens,
                       const int32_t* seq_ids, const int32_t* spec_parent,
                       int64_t n_mm_rows, const int32_t* mm_rows,
                       uint16_t* out_rows_bf16, uint8_t* out_valid_u8) {
        if (!active_ || T <= 0 || !token_ids || !out_rows_bf16 || !out_valid_u8) return false;
        std::memset(out_valid_u8, 0, (size_t)T);

        std::vector<uint8_t> is_mm((size_t)T, 0u);
        if (n_mm_rows > 0 && mm_rows) {
            for (int64_t i = 0; i < n_mm_rows; ++i) {
                const int32_t r = mm_rows[i];
                if (r >= 0 && r < T) is_mm[(size_t)r] = 1u;
            }
        }

        const int64_t S = (n_seq > 0) ? n_seq : 1;
        std::vector<std::string> windows((size_t)T);
        std::vector<uint8_t>     has_win((size_t)T, 0u);

        for (int64_t s = 0; s < S; ++s) {
            const int64_t c0 = cu_seqlens ? (int64_t)cu_seqlens[s] : 0;
            const int64_t c1 = cu_seqlens ? (int64_t)cu_seqlens[s + 1] : T;
            if (c0 < 0 || c1 <= c0 || c1 > T) continue;
            const int32_t sid = seq_ids ? seq_ids[s] : (int32_t)s;
            SeqState& st = get_or_create_seq(sid);

            bool has_tree = false;
            if (spec_parent) {
                for (int64_t t = c0; t < c1; ++t) {
                    if (spec_parent[t] != -2) { has_tree = true; break; }
                }
            }

            if (!has_tree) {
                const int32_t p0 = positions ? positions[c0] : st.bridge_next_pos;
                restore_to_pos(st, p0);
                for (int64_t t = c0; t < c1; ++t) {
                    const int32_t pos = positions ? positions[t] : st.bridge_next_pos;
                    if (pos != st.bridge_next_pos) restore_to_pos(st, pos);
                    const int32_t tid = token_ids[t];
                    const bool skip = is_mm[(size_t)t] != 0 || tid == bos_id_ ||
                                      tid < min_normal_token_id_;
                    const std::string_view raw = skip ? std::string_view{} : recipient_.lookup(tid);

                    if (pos >= 0) {
                        if ((size_t)pos >= st.tokens.size()) st.tokens.resize((size_t)pos + 1, -1);
                        st.tokens[(size_t)pos] = (skip || raw.empty()) ? -1 : tid;
                    }
                    if (!raw.empty()) {
                        if (st.bridge.step(raw, &windows[(size_t)t]))
                            has_win[(size_t)t] = 1u;
                    }
                    st.bridge_next_pos = pos + 1;
                    save_snapshot(st, st.bridge_next_pos, st.bridge);
                }
            } else {
                const size_t n_loc = (size_t)(c1 - c0);
                std::vector<CausalUtf8Bridge> node_b(n_loc, CausalUtf8Bridge(suffix_bytes_));
                for (size_t j = 0; j < n_loc; ++j) {
                    const int64_t t = c0 + (int64_t)j;
                    const int32_t p = spec_parent[t];
                    const int32_t pos = positions ? positions[t] : st.bridge_next_pos;
                    const int32_t tid = token_ids[t];
                    const bool skip = is_mm[(size_t)t] != 0 || tid == bos_id_ ||
                                      tid < min_normal_token_id_;
                    const std::string_view raw = skip ? std::string_view{} : recipient_.lookup(tid);

                    if (p == -2) {
                        if (pos != st.bridge_next_pos) restore_to_pos(st, pos);
                        if (pos >= 0) {
                            if ((size_t)pos >= st.tokens.size())
                                st.tokens.resize((size_t)pos + 1, -1);
                            st.tokens[(size_t)pos] = (skip || raw.empty()) ? -1 : tid;
                        }
                        if (!raw.empty()) {
                            if (st.bridge.step(raw, &windows[(size_t)t]))
                                has_win[(size_t)t] = 1u;
                        }
                        st.bridge_next_pos = pos + 1;
                        save_snapshot(st, st.bridge_next_pos, st.bridge);
                        node_b[j] = st.bridge;
                    } else {
                        if (p == -1) {
                            restore_to_pos(st, pos);
                            node_b[j] = st.bridge;
                        } else if (p >= 0 && (size_t)p < j) {
                            node_b[j] = node_b[(size_t)p];
                        } else {
                            node_b[j].reset();
                        }
                        if (!raw.empty()) {
                            if (node_b[j].step(raw, &windows[(size_t)t]))
                                has_win[(size_t)t] = 1u;
                        }
                        if (p == -1) {
                            if (pos >= 0) {
                                if ((size_t)pos >= st.tokens.size())
                                    st.tokens.resize((size_t)pos + 1, -1);
                                st.tokens[(size_t)pos] = (skip || raw.empty()) ? -1 : tid;
                            }
                            st.bridge = node_b[j];
                            st.bridge_next_pos = pos + 1;
                            save_snapshot(st, st.bridge_next_pos, st.bridge);
                        }
                    }
                }
            }
        }

        /* Fast T == 1 decode path: zero heap vectors for hids, zero thread wakeup when warm/mmap. */
        if (T == 1) {
            if (!has_win[0]) {
                std::memset(out_rows_bf16, 0, (size_t)Layer1EngramReader::kDim * sizeof(uint16_t));
                return false;
            }
            int64_t hids[Layer1EngramReader::kHeads];
            if (reader_.hash_window(windows[0], hids, shuffled_) &&
                reader_.gather_6144_bf16(hids, out_rows_bf16, io_pool_.active() ? &io_pool_ : nullptr)) {
                out_valid_u8[0] = 1u;
                return true;
            }
            std::memset(out_rows_bf16, 0, (size_t)Layer1EngramReader::kDim * sizeof(uint16_t));
            return false;
        }

        /* T > 1 (MTP / DFlash verify and chunked prefill): parallelize BPE hashing and 24-head
         * pread/mmap gather across io_pool_ (default 8 threads). */
        std::vector<int64_t> all_hids((size_t)T * (size_t)Layer1EngramReader::kHeads, -1);
        std::vector<uint8_t> hashed((size_t)T, 0u);
        std::vector<int64_t> valid_tokens;
        valid_tokens.reserve((size_t)T);
        for (int64_t t = 0; t < T; ++t) {
            if (has_win[(size_t)t]) {
                valid_tokens.push_back(t);
            } else {
                std::memset(out_rows_bf16 + (size_t)t * (size_t)Layer1EngramReader::kDim, 0,
                            (size_t)Layer1EngramReader::kDim * sizeof(uint16_t));
            }
        }
        if (valid_tokens.empty()) return false;

        io_pool_.parallel_for(valid_tokens.size(), [&](size_t vi) {
            const int64_t t = valid_tokens[vi];
            int64_t* dst_h = all_hids.data() + (size_t)t * (size_t)Layer1EngramReader::kHeads;
            if (reader_.hash_window(windows[(size_t)t], dst_h, shuffled_)) {
                hashed[(size_t)t] = 1u;
            }
        });

        std::vector<int64_t> active_tokens;
        active_tokens.reserve(valid_tokens.size());
        for (int64_t t : valid_tokens) {
            if (hashed[(size_t)t]) {
                active_tokens.push_back(t);
            } else {
                std::memset(out_rows_bf16 + (size_t)t * (size_t)Layer1EngramReader::kDim, 0,
                            (size_t)Layer1EngramReader::kDim * sizeof(uint16_t));
            }
        }
        if (active_tokens.empty()) return false;

        /* Flatten (token, head) when active_tokens.size() < io_threads * 2 so MTP/DFlash verify
         * (e.g. T = 4..16) saturates all 8 I/O threads with concurrent pread/mmap decodes. */
        std::vector<uint8_t> row_ok(active_tokens.size(), 1u);
        if (active_tokens.size() < io_pool_.total_threads() * 2u && io_pool_.active()) {
            const size_t total_items = active_tokens.size() * (size_t)Layer1EngramReader::kHeads;
            std::vector<std::atomic<uint8_t>> tok_fail(active_tokens.size());
            for (auto& f : tok_fail) f.store(0u, std::memory_order_relaxed);
            io_pool_.parallel_for(total_items, [&](size_t flat) {
                const size_t ai = flat / (size_t)Layer1EngramReader::kHeads;
                const int    h  = (int)(flat % (size_t)Layer1EngramReader::kHeads);
                const int64_t t = active_tokens[ai];
                const int64_t rid = all_hids[(size_t)t * (size_t)Layer1EngramReader::kHeads + (size_t)h];
                uint16_t* dst = out_rows_bf16 + (size_t)t * (size_t)Layer1EngramReader::kDim +
                                (size_t)h * (size_t)Layer1EngramReader::kHeadDim;
                if (!reader_.read_row_bf16(rid, dst)) {
                    tok_fail[ai].store(1u, std::memory_order_relaxed);
                }
            });
            for (size_t ai = 0; ai < active_tokens.size(); ++ai) {
                if (tok_fail[ai].load(std::memory_order_relaxed) != 0u) row_ok[ai] = 0u;
            }
        } else {
            io_pool_.parallel_for(active_tokens.size(), [&](size_t ai) {
                const int64_t t = active_tokens[ai];
                const int64_t* hids = all_hids.data() + (size_t)t * (size_t)Layer1EngramReader::kHeads;
                uint16_t* dst = out_rows_bf16 + (size_t)t * (size_t)Layer1EngramReader::kDim;
                if (!reader_.gather_6144_bf16(hids, dst, nullptr)) row_ok[ai] = 0u;
            });
        }

        bool any_valid = false;
        for (size_t ai = 0; ai < active_tokens.size(); ++ai) {
            const int64_t t = active_tokens[ai];
            if (row_ok[ai]) {
                out_valid_u8[t] = 1u;
                any_valid = true;
            } else {
                std::memset(out_rows_bf16 + (size_t)t * (size_t)Layer1EngramReader::kDim, 0,
                            (size_t)Layer1EngramReader::kDim * sizeof(uint16_t));
            }
        }
        return any_valid;
    }

    size_t tracked_seq_count() const { return seqs_.size(); }

private:
    struct Snap {
        int32_t          next_pos = -1;
        CausalUtf8Bridge bridge;
    };

    struct SeqState {
        std::vector<int32_t>            tokens;
        CausalUtf8Bridge                bridge;
        int32_t                         bridge_next_pos = 0;
        std::array<Snap, kSnapRingSize> snaps{};
        size_t                          snap_head = 0;
        std::list<int32_t>::iterator    lru_it;
    };

    static void save_snapshot(SeqState& st, int32_t next_pos, const CausalUtf8Bridge& b) {
        st.snaps[st.snap_head] = Snap{ next_pos, b };
        st.snap_head = (st.snap_head + 1) % kSnapRingSize;
    }

    void restore_to_pos(SeqState& st, int32_t target_pos) {
        if (target_pos <= 0) {
            st.tokens.clear();
            st.bridge.reset();
            st.bridge_next_pos = 0;
            for (auto& sn : st.snaps) sn.next_pos = -1;
            save_snapshot(st, 0, st.bridge);
            return;
        }
        if (target_pos == st.bridge_next_pos) return;

        for (size_t k = 0; k < kSnapRingSize; ++k) {
            const size_t idx = (st.snap_head + kSnapRingSize - 1u - k) % kSnapRingSize;
            if (st.snaps[idx].next_pos == target_pos) {
                if ((size_t)target_pos < st.tokens.size()) st.tokens.resize((size_t)target_pos);
                st.bridge = st.snaps[idx].bridge;
                st.bridge_next_pos = target_pos;
                for (auto& sn : st.snaps) {
                    if (sn.next_pos > target_pos) sn.next_pos = -1;
                }
                return;
            }
        }
        for (auto& sn : st.snaps) {
            if (sn.next_pos > target_pos) sn.next_pos = -1;
        }

        st.bridge.reset();
        if ((size_t)target_pos < st.tokens.size()) st.tokens.resize((size_t)target_pos);
        if ((size_t)target_pos <= st.tokens.size()) {
            const size_t scan_budget = std::max<size_t>(suffix_bytes_ * 2u, 256u);
            size_t start = (size_t)target_pos;
            size_t bytes = 0;
            while (start > 0 && bytes < scan_budget) {
                --start;
                const int32_t tid = st.tokens[start];
                if (tid >= min_normal_token_id_) bytes += recipient_.lookup(tid).size();
            }
            for (size_t p = start; p < (size_t)target_pos; ++p) {
                const int32_t tid = st.tokens[p];
                if (tid >= min_normal_token_id_) {
                    const std::string_view raw = recipient_.lookup(tid);
                    if (!raw.empty()) st.bridge.step(raw, nullptr);
                }
            }
        }
        st.bridge_next_pos = target_pos;
        save_snapshot(st, target_pos, st.bridge);
    }

    SeqState& get_or_create_seq(int32_t sid) {
        auto it = seqs_.find(sid);
        if (it != seqs_.end()) {
            seq_lru_.splice(seq_lru_.begin(), seq_lru_, it->second.lru_it);
            return it->second;
        }
        while (seqs_.size() >= max_tracked_seqs_ && !seq_lru_.empty()) {
            const int32_t old = seq_lru_.back();
            seq_lru_.pop_back();
            seqs_.erase(old);
        }
        seq_lru_.push_front(sid);
        SeqState& st = seqs_[sid];
        st.lru_it = seq_lru_.begin();
        st.bridge.set_max_bytes(suffix_bytes_);
        st.bridge.reset();
        st.bridge_next_pos = 0;
        for (auto& sn : st.snaps) sn.next_pos = -1;
        save_snapshot(st, 0, st.bridge);
        return st;
    }

    bool               active_              = false;
    int32_t            bos_id_              = 0;
    int32_t            min_normal_token_id_ = 0;
    double             alpha_               = 1.0;
    bool               shuffled_            = false;
    size_t             suffix_bytes_        = 64;
    size_t             io_threads_          = 8;
    size_t             max_tracked_seqs_    = 256;

    EngramAdapterMeta  adapter_{};
    RecipientVocab     recipient_;
    Layer1EngramReader reader_;
    IoWorkerPool       io_pool_;

    std::list<int32_t>                    seq_lru_;
    std::unordered_map<int32_t, SeqState> seqs_;
};

}  /* namespace engram_l1 */

#endif  /* RAD_ENGRAM_L1_COMMON_H */
