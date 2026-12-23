// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* engram_l1_common_test.cpp -- host unit tests for rad_engram_l1_common.h (no GPU required):
 *   - CausalUtf8Bridge RFC 3629 1/2/3/4B, split holdback, invalid bytes, 64B default & 256B parity
 *   - DeepSeek ByteLevel BPE + 3-stage split + added_tokens + 24-head Euclidean modulo hash + shuffle
 *   - FP8 E4M3 + UE8M0 dequant, NaN sentinels, LRU eviction, 8-thread parallel pread vs 1-thread
 *   - Optional RAM-resident mmap preload (0 pread syscalls, bit-exact parity, clean munmap)
 *   - Goal-5 compressed-table simulator (sim_qbits in {0, 4, 3, 2}, g64 symmetric quant math)
 *   - RecipientVocab: HF tokenizer.json, Tekken v15 (tekken.json + tid<1000 masking),
 *     SentencePiece (U+2581 space decode + <0xXX> byte fallback), and .rad v2 RadVocabHeader
 *   - Adapter safetensors validator: single-stream BF16 + wide-residual BF16 + Q8_0 g128
 *   - EngramL1Host: chunked prefill, decode, rollback, tree verify, multi-seq, AsyncBatchRunner */
#undef NDEBUG

#include "rad_engram_l1_common.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace engram_l1;

struct TempDir {
    std::string path;
    std::vector<std::string> files;
    std::vector<std::string> subdirs;

    TempDir() {
        char tmpl[] = "/tmp/engram_l1_common_XXXXXX";
        char* d = ::mkdtemp(tmpl);
        assert(d != nullptr);
        path = d;
    }

    ~TempDir() {
        for (auto it = files.rbegin(); it != files.rend(); ++it) std::remove(it->c_str());
        for (auto it = subdirs.rbegin(); it != subdirs.rend(); ++it) ::rmdir(it->c_str());
        ::rmdir(path.c_str());
    }

    std::string make_subdir(const std::string& rel) {
        const std::string p = path_join(path, rel);
        assert(::mkdir(p.c_str(), 0755) == 0);
        subdirs.push_back(p);
        return p;
    }

    std::string write_text(const std::string& rel, const std::string& content) {
        const std::string p = path_join(path, rel);
        FILE* f = std::fopen(p.c_str(), "wb");
        assert(f != nullptr);
        if (!content.empty()) assert(std::fwrite(content.data(), 1, content.size(), f) == content.size());
        std::fclose(f);
        files.push_back(p);
        return p;
    }

    std::string write_bin(const std::string& rel, const std::vector<uint8_t>& bytes) {
        const std::string p = path_join(path, rel);
        FILE* f = std::fopen(p.c_str(), "wb");
        assert(f != nullptr);
        if (!bytes.empty()) assert(std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
        std::fclose(f);
        files.push_back(p);
        return p;
    }
};

void append_le64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t)((x >> (8 * i)) & 0xFFu));
}

std::vector<uint8_t> make_safetensors(const std::string& header_json,
                                      const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    out.reserve(8 + header_json.size() + payload.size());
    append_le64(out, (uint64_t)header_json.size());
    out.insert(out.end(), header_json.begin(), header_json.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

/* Builds a synthetic single-stream or wide-residual adapter in BF16 or Q8_0 g128 format. */
std::string build_synthetic_adapter(TempDir& td, const std::string& rel,
                                    const std::string& prefix,
                                    int64_t d_engram, int64_t d_model,
                                    int64_t streams = 0,
                                    bool is_q8 = false,
                                    const std::string& scale_dtype = "BF16",
                                    const std::string& tau_str = "0.4",
                                    bool omit_gamma = false,
                                    bool use_alt_q8_names = false) {
    const uint64_t b_ne = (uint64_t)d_engram * 4ull;
    const uint64_t b_nh = (uint64_t)d_model * 4ull;
    const uint64_t b_nk = (uint64_t)d_model * 4ull;
    const uint64_t b_wv = (uint64_t)d_model * (uint64_t)d_engram * (is_q8 ? 1ull : 2ull);
    const uint64_t b_wk = (uint64_t)d_model * (uint64_t)d_engram * (is_q8 ? 1ull : 2ull);
    const uint64_t sc_elem = (scale_dtype == "F32") ? 4ull : 2ull;
    const uint64_t b_sc = is_q8 ? (uint64_t)d_model * (uint64_t)(d_engram / 128) * sc_elem : 0ull;
    const uint64_t b_wr = streams > 0 ? (uint64_t)streams * 4ull : 0ull;

    uint64_t off = 0;
    auto rng = [&](uint64_t sz) -> std::string {
        const uint64_t a = off;
        off += sz;
        return "[" + std::to_string(a) + "," + std::to_string(off) + "]";
    };

    const std::string p = prefix + ".";
    std::string h = "{";
    h += "\"__metadata__\":{\"calibrated_tau\":\"" + tau_str + "\",\"weight_quant\":\"" +
         (is_q8 ? "q8_0_g128" : "bf16") + "\"},";
    h += "\"" + p + "norm_e.weight\":{\"dtype\":\"F32\",\"shape\":[" +
         std::to_string(d_engram) + "],\"data_offsets\":" + rng(b_ne) + "},";
    h += "\"" + p + "norm_h.weight\":{\"dtype\":\"F32\",\"shape\":[" +
         std::to_string(d_model) + "],\"data_offsets\":" + rng(b_nh) + "},";
    h += "\"" + p + "norm_k.weight\":{\"dtype\":\"F32\",\"shape\":[" +
         std::to_string(d_model) + "],\"data_offsets\":" + rng(b_nk) + "},";
    const std::string wv_name = is_q8 && use_alt_q8_names ? (p + "w_val.qweight") : (p + "w_val.weight");
    const std::string wk_name = is_q8 && use_alt_q8_names ? (p + "w_key.qweight") : (p + "w_key.weight");
    const std::string vs_name = is_q8 && use_alt_q8_names ? (p + "w_val.scale")   : (p + "w_val.weight_scale");
    const std::string ks_name = is_q8 && use_alt_q8_names ? (p + "w_key.scale")   : (p + "w_key.weight_scale");
    h += "\"" + wv_name + "\":{\"dtype\":\"" + (is_q8 ? "I8" : "BF16") + "\",\"shape\":[" +
         std::to_string(d_model) + "," + std::to_string(d_engram) +
         "],\"data_offsets\":" + rng(b_wv) + "},";
    h += "\"" + wk_name + "\":{\"dtype\":\"" + (is_q8 ? "I8" : "BF16") + "\",\"shape\":[" +
         std::to_string(d_model) + "," + std::to_string(d_engram) +
         "],\"data_offsets\":" + rng(b_wk) + "},";
    if (is_q8) {
        h += "\"" + vs_name + "\":{\"dtype\":\"" + scale_dtype + "\",\"shape\":[" +
             std::to_string(d_model) + "," + std::to_string(d_engram / 128) +
             "],\"data_offsets\":" + rng(b_sc) + "},";
        h += "\"" + ks_name + "\":{\"dtype\":\"" + scale_dtype + "\",\"shape\":[" +
             std::to_string(d_model) + "," + std::to_string(d_engram / 128) +
             "],\"data_offsets\":" + rng(b_sc) + "},";
    }
    if (streams > 0) {
        h += "\"" + p + "wres_read_logit\":{\"dtype\":\"F32\",\"shape\":[" +
             std::to_string(streams) + "],\"data_offsets\":" + rng(b_wr) + "},";
        h += "\"" + p + "wres_write_logit\":{\"dtype\":\"F32\",\"shape\":[" +
             std::to_string(streams) + "],\"data_offsets\":" + rng(b_wr) + "},";
    }
    const uint64_t gb_pos = off;
    h += "\"" + p + "gate_bias\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":" + rng(4) + "}";
    const uint64_t gm_pos = off;
    if (!omit_gamma) {
        h += ",\"" + p + "gamma\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":" + rng(4) + "}";
    }
    h += "}";

    std::vector<uint8_t> payload((size_t)off, 0u);
    const float gb = 0.0364f;
    std::memcpy(payload.data() + gb_pos, &gb, 4);
    if (!omit_gamma) {
        const float gm = 0.4061f;
        std::memcpy(payload.data() + gm_pos, &gm, 4);
    }
    return td.write_bin(rel, make_safetensors(h, payload));
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

std::string build_synthetic_donor_tok(TempDir& td, const std::string& rel) {
    const auto& b2u = bytelevel_tables().b2u;
    std::string j = "{\"added_tokens\":[{\"id\":260,\"content\":\"<|special|>\",\"special\":true}],"
                    "\"model\":{\"vocab\":{";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) j += ",";
        j += "\"" + json_escape(b2u[(size_t)b]) + "\":" + std::to_string(b);
    }
    j += ",\"he\":256,\"ll\":257,\"llo\":258,\"hello\":259";
    j += "},\"merges\":[\"h e\",\"l l\",\"ll o\",\"he llo\"]}}";
    return td.write_text(rel, j);
}

std::string build_synthetic_recipient_tok(TempDir& td, const std::string& rel) {
    const auto& b2u = bytelevel_tables().b2u;
    auto enc_bytes = [&](std::string_view raw) {
        std::string s;
        for (unsigned char c : raw) s += b2u[(size_t)c];
        return s;
    };
    std::vector<std::pair<int, std::string>> entries = {
        { 0, enc_bytes("hello") },
        { 1, enc_bytes(" world") },
        { 2, enc_bytes(" 12345") },
        { 3, enc_bytes("\xc3") },
        { 4, enc_bytes("\xa4") },
        { 5, enc_bytes("\xe4\xb8\xad") },
        { 6, enc_bytes(" test") },
        { 7, enc_bytes(" alt") },
        { 8, enc_bytes(" end") },
        { 9, enc_bytes(" alpha beta gamma delta epsilon zeta") },
    };
    std::string j = "{\"added_tokens\":[{\"id\":200000,\"content\":\"<|begin_of_text|>\",\"special\":true}],"
                    "\"model\":{\"vocab\":{";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) j += ",";
        j += "\"" + json_escape(entries[i].second) + "\":" + std::to_string(entries[i].first);
    }
    j += "}}}";
    return td.write_text(rel, j);
}

void build_synthetic_tables(TempDir& td, const std::string& dir_rel) {
    td.make_subdir(dir_rel);
    build_synthetic_donor_tok(td, dir_rel + "/tokenizer.json");

    const int primes[24] = {
        3, 5, 7, 11, 13, 17, 19, 23,
        5, 7, 11, 13, 17, 19, 23, 29,
        7, 11, 13, 17, 19, 23, 29, 31
    };
    int64_t total_rows = 0;
    for (int p : primes) total_rows += p;

    std::string cfg = "{\"primes\":[";
    for (int i = 0; i < 24; ++i) cfg += (i ? "," : "") + std::to_string(primes[i]);
    cfg += "],\"multipliers\":[1000003,2000003,3000017,4000037],\"pad_id\":2,\"token_map\":[";
    for (int i = 0; i < 261; ++i) cfg += (i ? "," : "") + std::to_string(i == 260 ? -1 : (i + 10));
    cfg += "]}";
    td.write_text(dir_rel + "/engram-L1.json", cfg);

    const uint64_t w_bytes = (uint64_t)total_rows * 256ull;
    const uint64_t s_bytes = (uint64_t)total_rows * 8ull;
    std::vector<uint8_t> payload((size_t)(w_bytes + s_bytes), 0u);

    /* Row 0: exact FP8/UE8M0 edge values + non-trivial 64-elem block for Q4/Q3/Q2 sim tests. */
    payload[0]  = 0x38u; /* +1.0 */
    payload[1]  = 0xB8u; /* -1.0 */
    payload[2]  = 0x01u; /* subnormal 2^-9 */
    payload[3]  = 0x7Fu; /* +NaN -> 0.0 */
    payload[4]  = 0xFFu; /* -NaN -> 0.0 */
    payload[32] = 0x38u; /* group 1: +1.0 * scale 2.0 */
    payload[64] = 0x38u; /* group 2: +1.0 * scale NaN(255) -> 0.0 */
    payload[96] = 0x38u; /* group 3: +1.0 * scale 0.5 */
    for (int64_t r = 1; r < total_rows; ++r) {
        for (int c = 0; c < 256; ++c) {
            const uint8_t sign = ((r + c) & 1) ? 0x80u : 0x00u;
            const uint8_t mag  = (uint8_t)(((r * 13 + c * 7) % 100) + 16);
            payload[(size_t)r * 256u + (size_t)c] = (uint8_t)(sign | mag);
        }
    }
    uint8_t* sp = payload.data() + w_bytes;
    sp[0] = 127u; /* 1.0 */
    sp[1] = 128u; /* 2.0 */
    sp[2] = 255u; /* NaN -> 0.0 */
    sp[3] = 126u; /* 0.5 */
    for (int g = 4; g < 8; ++g) sp[g] = 127u;
    for (int64_t r = 1; r < total_rows; ++r) {
        for (int g = 0; g < 8; ++g) sp[(size_t)r * 8u + (size_t)g] = (uint8_t)(125u + ((r + g) % 5));
    }

    const std::string hdr =
        "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" +
        std::to_string(total_rows) + ",256],\"data_offsets\":[0," + std::to_string(w_bytes) +
        "]},\"layers.1.engram.embed.scale\":{\"dtype\":\"U8\",\"shape\":[" +
        std::to_string(total_rows) + ",8],\"data_offsets\":[" + std::to_string(w_bytes) + "," +
        std::to_string(w_bytes + s_bytes) + "]}}";
    td.write_bin(dir_rel + "/engram-L1.safetensors", make_safetensors(hdr, payload));
}

void test_causal_utf8_bridge_64_and_256() {
    std::printf("[TEST] CausalUtf8Bridge (RFC 3629, holdback, invalid bytes, 64B default vs 256B)...\n");
    CausalUtf8Bridge b;
    assert(b.max_bytes() == 64u);
    std::string w;

    assert(b.step("hi ", &w) && w == "hi ");
    assert(!b.step("\xc3", &w));
    assert(b.step("\xa4", &w) && w == "hi \xc3\xa4");
    assert(!b.step("\xe4", &w));
    assert(!b.step("\xb8", &w));
    assert(b.step("\xad", &w) && w == "hi \xc3\xa4\xe4\xb8\xad");
    assert(!b.step("\xf0\x9f", &w));
    assert(b.step("\x9a\x80", &w) && w == "hi \xc3\xa4\xe4\xb8\xad\xf0\x9f\x9a\x80");

    /* Invalid byte sequences dropped without leaking garbage. */
    b.reset();
    assert(!b.step("\x80", &w));
    assert(!b.step("\xc0\xaf", &w));
    assert(!b.step("\xe0\x80\xaf", &w));
    assert(!b.step("\xed\xa0\x80", &w));
    assert(!b.step("\xf4\x90\x80\x80", &w));
    assert(!b.step("\xff", &w));
    assert(b.step("ok", &w) && w == "ok");

    /* Default 64-byte suffix trim on 3-byte CJK codepoint boundary: 25 * 3 = 75B -> 21 * 3 = 63B. */
    b.reset();
    std::string cjk25;
    for (int i = 0; i < 25; ++i) cjk25 += "\xe4\xb8\xad";
    assert(b.step(cjk25, &w));
    assert(w.size() == 63u);
    assert((unsigned char)w[0] == 0xE4u && (unsigned char)w[1] == 0xB8u && (unsigned char)w[2] == 0xADu);

    /* ASCII 100 bytes with 64B suffix vs 256B suffix. */
    std::string asc(300, 'a');
    asc[44]  = 'P';
    asc[236] = 'Q';
    asc[299] = 'Z';
    b.reset();
    assert(b.step(asc, &w));
    assert(w.size() == 64u && w.front() == 'Q' && w.back() == 'Z');

    CausalUtf8Bridge b256(256u);
    assert(b256.max_bytes() == 256u);
    assert(b256.step(asc, &w));
    assert(w.size() == 256u && w.front() == 'P' && w.back() == 'Z');

    b256.reset();
    std::string cjk90;
    for (int i = 0; i < 90; ++i) cjk90 += "\xe4\xb8\xad";
    assert(b256.step(cjk90, &w));
    assert(w.size() == 255u);

    std::printf("  -> OK\n");
}

void test_donor_bpe_pread_mmap_and_sim_qbits(TempDir& td) {
    std::printf("[TEST] Donor BPE, FP8 dequant, LRU, 8-thread pread, mmap preload, Q4/Q3/Q2 simulator...\n");
    build_synthetic_tables(td, "tables");
    const std::string tdir = path_join(td.path, "tables");

    /* 1. Standard pread reader (sim_qbits=0, cap=4 for exact LRU eviction). */
    Layer1EngramReader r;
    std::string err;
    assert(r.open(tdir, 4, "", true, &err, false, 0));
    assert(r.table_open() && !r.is_mmap() && r.sim_qbits() == 0);

    std::vector<int32_t> ids;
    r.donor_tokenizer().encode("hello<|special|>hello", ids);
    assert(ids.size() == 3 && ids[0] == 259 && ids[1] == 260 && ids[2] == 259);

    int64_t h_norm[24], h_shuf[24];
    assert(r.hash_window("hello world 12345", h_norm, false));
    assert(r.hash_window("hello world 12345", h_shuf, true));
    int n_diff = 0;
    for (int h = 0; h < 24; ++h) {
        assert(h_norm[h] >= 0 && h_norm[h] < r.total_rows());
        assert(h_shuf[h] >= 0 && h_shuf[h] < r.total_rows());
        if (h_norm[h] != h_shuf[h]) ++n_diff;
    }
    assert(n_diff > 0);

    /* FP8 E4M3 + UE8M0 exact checks on row 0. */
    uint16_t row0[256] = {};
    assert(r.read_row_bf16(0, row0));
    assert(std::fabs(bf16_to_f32(row0[0])  - 1.0f) < 1e-6f);
    assert(std::fabs(bf16_to_f32(row0[1])  + 1.0f) < 1e-6f);
    assert(std::fabs(bf16_to_f32(row0[2])  - std::ldexp(1.0f, -9)) < 1e-6f);
    assert(bf16_to_f32(row0[3])  == 0.0f);
    assert(bf16_to_f32(row0[4])  == 0.0f);
    assert(std::fabs(bf16_to_f32(row0[32]) - 2.0f) < 1e-6f);
    assert(bf16_to_f32(row0[64]) == 0.0f);
    assert(std::fabs(bf16_to_f32(row0[96]) - 0.5f) < 1e-6f);
    assert(r.pread_calls() == 2 && r.mmap_reads() == 0);

    /* LRU eviction check. */
    uint16_t tmp[256] = {};
    assert(r.read_row_bf16(0, tmp));
    assert(r.cache_hits() == 1 && r.cache_misses() == 1);
    for (int64_t k = 1; k <= 5; ++k) assert(r.read_row_bf16(k, tmp));
    assert(r.cache_size() == 4 && r.cache_misses() == 6);
    assert(r.read_row_bf16(0, tmp));
    assert(r.cache_misses() == 7);

    /* 2. Parallel 8-thread gather_6144_bf16 matches single-thread bit-for-bit. */
    IoWorkerPool pool8;
    pool8.start(8);
    Layer1EngramReader r_p1, r_p8;
    assert(r_p1.open(tdir, 64, "", true, &err, false, 0));
    assert(r_p8.open(tdir, 64, "", true, &err, false, 0));
    std::vector<uint16_t> g1(6144, 0u), g8(6144, 0u);
    assert(r_p1.gather_6144_bf16(h_norm, g1.data(), nullptr));
    assert(r_p8.gather_6144_bf16(h_norm, g8.data(), &pool8));
    assert(g1 == g8);
    assert(r_p8.pread_calls() > 0 && r_p8.mmap_reads() == 0);

    /* 3. RAM-resident mmap preload mode: 0 pread syscalls, mmap_reads > 0, bit-exact match. */
    Layer1EngramReader r_mm;
    assert(r_mm.open(tdir, 64, "", true, &err, true, 0, 8));
    r_mm.wait_preload_done();
    assert(r_mm.table_open() && r_mm.is_mmap());
    std::vector<uint16_t> g_mm(6144, 0u);
    assert(r_mm.gather_6144_bf16(h_norm, g_mm.data(), &pool8));
    assert(g_mm == g1);
    assert(r_mm.pread_calls() == 0);
    assert(r_mm.mmap_reads() > 0);
    r_mm.close();
    assert(!r_mm.table_open() && !r_mm.is_mmap());

    /* 4. Goal-5 compressed-table quality simulator (sim_qbits in {0, 4, 3, 2}):
     *    - Exact g64 symmetric quant math check against direct formula on row 7.
     *    - Zero block stays strictly zero.
     *    - Monotone RMS error: err(Q4) < err(Q3) < err(Q2).
     *    - Invalid sim_qbits=5 fails closed. */
    Layer1EngramReader r_bad;
    assert(!r_bad.open(tdir, 64, "", true, &err, false, 5));

    Layer1EngramReader r_fp8, r_q4, r_q3, r_q2;
    assert(r_fp8.open(tdir, 64, "", true, &err, false, 0));
    assert(r_q4.open(tdir,  64, "", true, &err, false, 4));
    assert(r_q3.open(tdir,  64, "", true, &err, false, 3));
    assert(r_q2.open(tdir,  64, "", true, &err, false, 2));

    auto rms_err = [&](Layer1EngramReader& rq) -> double {
        double sse = 0.0;
        size_t cnt = 0;
        for (int64_t row = 1; row <= 32; ++row) {
            uint16_t a[256], b[256];
            assert(r_fp8.read_row_bf16(row, a));
            assert(rq.read_row_bf16(row, b));
            for (int c = 0; c < 256; ++c) {
                const double d = (double)bf16_to_f32(a[c]) - (double)bf16_to_f32(b[c]);
                sse += d * d;
                ++cnt;
            }
        }
        return std::sqrt(sse / (double)cnt);
    };
    const double e4 = rms_err(r_q4);
    const double e3 = rms_err(r_q3);
    const double e2 = rms_err(r_q2);
    assert(e4 > 0.0 && e4 < e3 && e3 < e2);

    /* Verify exact g64 formula on synthetic row and zero-block preservation. */
    uint8_t zero_w[256] = {}, zero_s[8] = { 127, 127, 127, 127, 127, 127, 127, 127 };
    uint16_t z_out[256] = {};
    r_q2.dequant_head_row(zero_w, zero_s, z_out);
    for (int c = 0; c < 256; ++c) assert(z_out[c] == 0u);

    /* Direct check of Q3 (qmax=3) on a single 64-element block with max_abs=3.0 and element=1.0. */
    uint8_t test_w[256] = {};
    test_w[0] = 0x44u; /* +3.0 in E4M3 (exp=8 -> 2^1, mant=4 -> 1.5 => 3.0) */
    test_w[1] = 0x38u; /* +1.0 */
    test_w[2] = 0xB8u; /* -1.0 */
    uint16_t t_out[256] = {};
    r_q3.dequant_head_row(test_w, zero_s, t_out);
    assert(std::fabs(bf16_to_f32(t_out[0]) - 3.0f) < 1e-4f);
    assert(std::fabs(bf16_to_f32(t_out[1]) - 1.0f) < 1e-4f);
    assert(std::fabs(bf16_to_f32(t_out[2]) + 1.0f) < 1e-4f);

    pool8.shutdown();
    std::printf("  -> OK (RMS err: Q4=%.4f < Q3=%.4f < Q2=%.4f)\n", e4, e3, e2);
}

void test_recipient_vocab_tekken_sentencepiece_and_rad(TempDir& td) {
    std::printf("[TEST] RecipientVocab (HF JSON, Tekken v15 tid<1000 mask, SentencePiece U+2581, .rad v2)...\n");
    std::string err;

    /* 1. Tekken v15 (tekken.json format with base64 token_bytes + min_normal_token_id=1000). */
    const std::string tekken_j =
        "{\"config\":{\"default_num_special_tokens\":1000},"
        "\"vocab\":["
        "{\"rank\":0,\"token_bytes\":\"aGVsbG8=\"},"        /* "hello" -> tid 1000 */
        "{\"rank\":1,\"token_bytes\":\"IHdvcmxk\"},"       /* " world" -> tid 1001 */
        "{\"rank\":2,\"token_bytes\":\"w6Q=\"},"           /* U+00E4 -> tid 1002 */
        "{\"rank\":3,\"token_bytes\":\"w4==\"}"            /* invalid/short test ignored or decoded */
        "]}";
    const std::string tekken_path = td.write_text("tekken.json", tekken_j);
    RecipientVocab rv_tk;
    assert(rv_tk.load_from_file(tekken_path, false, 1000, &err));
    assert(rv_tk.lookup(0).empty());     /* <unk> control */
    assert(rv_tk.lookup(1).empty());     /* <s> BOS control */
    assert(rv_tk.lookup(10).empty());    /* [IMG] control */
    assert(rv_tk.lookup(999).empty());   /* last control ID */
    assert(rv_tk.lookup(1000) == "hello");
    assert(rv_tk.lookup(1001) == " world");
    assert(rv_tk.lookup(1002) == "\xc3\xa4");

    /* HF tokenizer.json with Tekken IDs 0..999 present in vocab: min_normal_token_id=1000 masks them! */
    const std::string hf_tk_j =
        "{\"added_tokens\":[],"
        "\"model\":{\"vocab\":{\"<unk>\":0,\"[IMG]\":10,\"hello\":1000,\"world\":1001}}}";
    const std::string hf_tk_path = td.write_text("hf_tekken_tokenizer.json", hf_tk_j);
    RecipientVocab rv_hftk;
    assert(rv_hftk.load_from_file(hf_tk_path, false, 1000, &err));
    assert(rv_hftk.lookup(0).empty());
    assert(rv_hftk.lookup(10).empty());
    assert(rv_hftk.lookup(1000) == "hello");
    assert(rv_hftk.lookup(1001) == "world");

    /* 2. SentencePiece mode (U+2581 \xe2\x96\x81 -> ' ', <0x0A> -> '\n'), Unigram array format. */
    const std::string sp_j =
        "{\"added_tokens\":[{\"id\":0,\"content\":\"<pad>\",\"special\":true}],"
        "\"model\":{\"vocab\":["
        "[\"<pad>\",0.0],"
        "[\"\xe2\x96\x81hello\",-1.0],"
        "[\"\xe2\x96\x81world\",-1.2],"
        "[\"<0x0A>\",-2.0],"
        "[\"<0xC3>\",-3.0],"
        "[\"<0xA4>\",-3.0]"
        "]}}";
    const std::string sp_path = td.write_text("sp_tokenizer.json", sp_j);
    RecipientVocab rv_sp;
    assert(rv_sp.load_from_file(sp_path, true, 0, &err));
    assert(rv_sp.lookup(0).empty());
    assert(rv_sp.lookup(1) == " hello");
    assert(rv_sp.lookup(2) == " world");
    assert(rv_sp.lookup(3) == "\n");
    assert(rv_sp.lookup(4) == "\xc3");
    assert(rv_sp.lookup(5) == "\xa4");

    /* 3. Synthetic .rad v2 binary container (both BPE and SentencePiece kind=2). */
    std::string sblob;
    sblob.push_back('\0');
    const uint64_t off0 = sblob.size(); sblob += "\xe2\x96\x81hello"; sblob.push_back('\0');
    const uint64_t off1 = sblob.size(); sblob += "<bos>";             sblob.push_back('\0');
    const uint64_t off2 = sblob.size(); sblob += "<0x21>";            sblob.push_back('\0');

    const uint64_t str_off      = 184ull;
    const uint64_t str_bytes    = (uint64_t)sblob.size();
    const uint64_t vocab_off    = str_off + str_bytes;
    const uint64_t tok_text_off = vocab_off + 128ull;
    const uint64_t tok_type_off = tok_text_off + 3ull * 8ull;
    const uint64_t file_bytes   = tok_type_off + 3ull;
    const uint64_t vocab_bytes  = file_bytes - vocab_off;

    std::vector<uint8_t> rad((size_t)file_bytes, 0u);
    auto wr32 = [&](size_t at, uint32_t v) { std::memcpy(rad.data() + at, &v, 4); };
    auto wr64 = [&](size_t at, uint64_t v) { std::memcpy(rad.data() + at, &v, 8); };
    wr32(0, 0x31444152u);
    wr32(4, 2u);
    wr64(8, file_bytes);
    wr64(56, str_off);
    wr64(64, str_bytes);
    wr64(136, vocab_off);
    wr64(144, vocab_bytes);
    std::memcpy(rad.data() + str_off, sblob.data(), sblob.size());
    wr32((size_t)vocab_off + 0u, 2u); /* SentencePiece */
    wr32((size_t)vocab_off + 4u, 3u);
    wr64((size_t)vocab_off + 16u, tok_text_off);
    wr64((size_t)vocab_off + 32u, tok_type_off);
    wr64((size_t)tok_text_off + 0u,  off0);
    wr64((size_t)tok_text_off + 8u,  off1);
    wr64((size_t)tok_text_off + 16u, off2);
    rad[(size_t)tok_type_off + 0u] = 1u; /* NORMAL */
    rad[(size_t)tok_type_off + 1u] = 3u; /* CONTROL */
    rad[(size_t)tok_type_off + 2u] = 6u; /* BYTE */

    const std::string rad_path = td.write_bin("synth_sp.rad", rad);
    RecipientVocab rv_rad;
    assert(rv_rad.load_from_file(rad_path, false, 0, &err)); /* auto-detects SentencePiece from kind==2 */
    assert(rv_rad.lookup(0) == " hello");
    assert(rv_rad.lookup(1).empty());
    assert(rv_rad.lookup(2) == "!");

    std::printf("  -> OK\n");
}

void test_adapter_validator_bf16_and_q8_wres(TempDir& td) {
    std::printf("[TEST] Adapter safetensors validator (single-stream BF16 + wide-res BF16 & Q8_0 g128)...\n");
    std::string err;
    EngramAdapterMeta meta{};

    /* 1. Single-stream Muse Glimmer BF16 adapter. */
    const std::string ad_muse = build_synthetic_adapter(
        td, "muse_ok.safetensors", "layer1.engram_graft", 6144, 512, 0, false);
    assert(parse_engram_adapter_header(ad_muse, 6144, 512, &meta, &err, "layer1.engram_graft", 0) == 0);
    assert(!meta.is_q8 && meta.wide_streams == 0 && meta.d_engram == 6144 && meta.d_model == 512);
    assert(std::fabs(meta.calibrated_tau - 0.4f) < 1e-6f);
    assert(std::fabs(meta.gamma - 0.4061f) < 1e-4f);
    assert(std::fabs(meta.gate_bias - 0.0364f) < 1e-4f);

    /* 2. NemoChonk Nano-95B wide-residual BF16 adapter. */
    const std::string ad_nano_bf16 = build_synthetic_adapter(
        td, "nano_bf16.safetensors", "block0_post.engram_graft", 6144, 3072, 3, false);
    assert(parse_engram_adapter_header(
        ad_nano_bf16, 6144, 3072, &meta, &err, "block0_post.engram_graft", 3) == 0);
    assert(!meta.is_q8 && meta.wide_streams == 3 && meta.d_model == 3072);

    /* 3. NemoChonk Nano-95B canonical Q8_0 g128 (w_val.weight I8 + w_val.weight_scale BF16). */
    const std::string ad_nano_q8 = build_synthetic_adapter(
        td, "nano_q8.safetensors", "block0_post.engram_graft", 6144, 3072, 3, true, "BF16");
    assert(parse_engram_adapter_header(
        ad_nano_q8, 6144, 3072, &meta, &err, "block0_post.engram_graft", 3) == 0);
    assert(meta.is_q8 && meta.wide_streams == 3 && meta.d_model == 3072);

    /* 4. NemoChonk Flash-422B Q8_0 g128 with alt qweight/scale names & F16 scale. */
    const std::string ad_flash_q8 = build_synthetic_adapter(
        td, "flash_q8.safetensors", "block0_post.engram_graft", 6144, 5632, 3, true, "F16", "0.35", false, true);
    assert(parse_engram_adapter_header(
        ad_flash_q8, 6144, 5632, &meta, &err, "block0_post.engram_graft", 3) == 0);
    assert(meta.is_q8 && meta.wide_streams == 3 && meta.d_model == 5632);
    assert(std::fabs(meta.calibrated_tau - 0.35f) < 1e-6f);

    /* 5. Fail-closed checks: wrong d_model, wrong streams, missing gamma, bad tau, missing file. */
    assert(parse_engram_adapter_header(ad_nano_q8, 6144, 5632, &meta, &err, "block0_post.engram_graft", 3) != 0);
    assert(parse_engram_adapter_header(ad_nano_q8, 6144, 3072, &meta, &err, "block0_post.engram_graft", 4) != 0);
    assert(parse_engram_adapter_header(ad_muse, 6144, 512, &meta, &err, "block0_post.engram_graft", 3) != 0);
    const std::string bad_nog = build_synthetic_adapter(
        td, "bad_nog.safetensors", "layer1.engram_graft", 6144, 512, 0, false, "BF16", "0.4", true);
    assert(parse_engram_adapter_header(bad_nog, 6144, 512, &meta, &err, "layer1.engram_graft", 0) != 0);
    const std::string bad_tau = build_synthetic_adapter(
        td, "bad_tau.safetensors", "layer1.engram_graft", 6144, 512, 0, false, "BF16", "NaN_val");
    assert(parse_engram_adapter_header(bad_tau, 6144, 512, &meta, &err, "layer1.engram_graft", 0) != 0);
    assert(parse_engram_adapter_header(path_join(td.path, "missing.safetensors"),
                                       6144, 512, &meta, &err, "layer1.engram_graft", 0) != 0);

    std::printf("  -> OK\n");
}

void test_host_parallel_async_rollback_and_tekken_masking(TempDir& td) {
    std::printf("[TEST] EngramL1Host (8-thread parallel, AsyncBatchRunner, mmap, rollback, tree, Tekken)...\n");
    const std::string ad   = path_join(td.path, "muse_ok.safetensors");
    const std::string tdir = path_join(td.path, "tables");
    const std::string rtok = build_synthetic_recipient_tok(td, "recipient_tokenizer.json");

    auto make_cfg = [&](size_t io_thr, bool preload, size_t suffix_b) {
        EngramL1Host::Config c;
        c.adapter_path       = ad;
        c.tables_dir         = tdir;
        c.recipient_tok_path = rtok;
        c.tensor_prefix      = "layer1.engram_graft";
        c.expected_d_model   = 512;
        c.expected_streams   = 0;
        c.bos_id             = 200000;
        c.alpha              = 1.0;
        c.cache_rows         = 256;
        c.max_seqs           = 8;
        c.suffix_bytes       = suffix_b;
        c.io_threads         = io_thr;
        c.preload            = preload;
        return c;
    };

    EngramL1Host h_t1, h_t8, h_mm;
    std::string err;
    assert(h_t1.init(make_cfg(1, false, 64), &err));
    assert(h_t8.init(make_cfg(8, false, 64), &err));
    assert(h_mm.init(make_cfg(8, true,  64), &err));
    h_mm.reader().wait_preload_done();

    /* 1. Multi-token batch (T=64) across 1-thread pread, 8-thread pread, 8-thread mmap + AsyncBatchRunner. */
    const int64_t T = 64;
    std::vector<int32_t> toks(T), pos(T);
    for (int64_t i = 0; i < T; ++i) {
        toks[(size_t)i] = (i == 0) ? 200000 : (int32_t)(i % 9);
        pos[(size_t)i]  = (int32_t)i;
    }
    const int32_t cu64[2] = { 0, 64 };
    const int32_t sid1[1] = { 7 };

    std::vector<uint16_t> r1(T * 6144u), r8(T * 6144u), rmm(T * 6144u), r_async(T * 6144u);
    std::vector<uint8_t>  v1(T), v8(T), vmm(T), v_async(T);

    assert(h_t1.prepare_batch(T, 1, toks.data(), pos.data(), cu64, sid1, nullptr, 0, nullptr,
                              r1.data(), v1.data()));
    assert(h_t8.prepare_batch(T, 1, toks.data(), pos.data(), cu64, sid1, nullptr, 0, nullptr,
                              r8.data(), v8.data()));
    assert(h_mm.prepare_batch(T, 1, toks.data(), pos.data(), cu64, sid1, nullptr, 0, nullptr,
                              rmm.data(), vmm.data()));
    assert(v1 == v8 && r1 == r8);
    assert(v1 == vmm && r1 == rmm);
    assert(h_mm.reader().pread_calls() == 0 && h_mm.reader().mmap_reads() > 0);

    /* AsyncBatchRunner executes prepare_batch on a dedicated background worker bit-identically. */
    AsyncBatchRunner runner;
    EngramL1Host h_as;
    assert(h_as.init(make_cfg(8, false, 64), &err));
    runner.submit([&]() {
        return h_as.prepare_batch(T, 1, toks.data(), pos.data(), cu64, sid1, nullptr, 0, nullptr,
                                  r_async.data(), v_async.data());
    });
    assert(runner.wait());
    assert(v_async == v1 && r_async == r1);
    runner.stop();

    /* 2. Chunked prefill + DFlash/MTP speculative rollback + tree verify + deep rollback > 32. */
    EngramL1Host h_ref, h_ch;
    assert(h_ref.init(make_cfg(8, false, 256), &err));
    assert(h_ch.init(make_cfg(8, false, 256), &err));

    const int32_t seq_toks[7] = { 200000, 0, 1, 3, 4, 2, 6 };
    const int32_t seq_pos[7]  = { 0, 1, 2, 3, 4, 5, 6 };
    const int32_t cu7[2]      = { 0, 7 };
    const int32_t sid42[1]    = { 42 };
    std::vector<uint16_t> ref_r(7u * 6144u), ch_r(7u * 6144u);
    std::vector<uint8_t>  ref_v(7u), ch_v(7u);
    assert(h_ref.prepare_batch(7, 1, seq_toks, seq_pos, cu7, sid42, nullptr, 0, nullptr,
                               ref_r.data(), ref_v.data()));
    assert(ref_v[0] == 0u && ref_v[1] == 1u && ref_v[3] == 0u && ref_v[4] == 1u && ref_v[6] == 1u);

    const int32_t cu4[2] = { 0, 4 }, cu3[2] = { 0, 3 };
    assert(h_ch.prepare_batch(4, 1, seq_toks, seq_pos, cu4, sid42, nullptr, 0, nullptr,
                              ch_r.data(), ch_v.data()));
    assert(h_ch.prepare_batch(3, 1, seq_toks + 4, seq_pos + 4, cu3, sid42, nullptr, 0, nullptr,
                              ch_r.data() + 4u * 6144u, ch_v.data() + 4u));
    assert(ch_v == ref_v && ch_r == ref_r);

    /* Speculative reject at pos 6 (" alt"=7) then rollback to pos 6 (" test"=6) -> exact match! */
    const int32_t dr_t[2] = { 2, 7 }, dr_p[2] = { 5, 6 }, cu2[2] = { 0, 2 };
    std::vector<uint16_t> dr_r(2u * 6144u);
    std::vector<uint8_t>  dr_v(2u);
    assert(h_ch.prepare_batch(2, 1, dr_t, dr_p, cu2, sid42, nullptr, 0, nullptr, dr_r.data(), dr_v.data()));
    const int32_t fx_t[2] = { 6, 8 }, fx_p[2] = { 6, 7 };
    assert(h_ch.prepare_batch(2, 1, fx_t, fx_p, cu2, sid42, nullptr, 0, nullptr, dr_r.data(), dr_v.data()));
    assert(dr_v[0] == 1u && std::memcmp(dr_r.data(), ref_r.data() + 6u * 6144u, 6144u * 2u) == 0);

    /* Tree verify (spec_parent). */
    const int32_t tr_t[3] = { 0, 1, 6 }, tr_p[3] = { 0, 1, 1 }, tr_par[3] = { -1, 0, 0 };
    const int32_t sid_tr[1] = { 200 };
    std::vector<uint16_t> tr_r(3u * 6144u);
    std::vector<uint8_t>  tr_v(3u);
    assert(h_ch.prepare_batch(3, 1, tr_t, tr_p, cu3, sid_tr, tr_par, 0, nullptr, tr_r.data(), tr_v.data()));
    assert(tr_v[0] == 1u && tr_v[1] == 1u && tr_v[2] == 1u);
    assert(std::memcmp(tr_r.data() + 1u * 6144u, tr_r.data() + 2u * 6144u, 6144u * 2u) != 0);

    /* 3. Tekken v15 host integration: control IDs < 1000 (BOS=1, [IMG]=10, 999) produce valid=0. */
    EngramL1Host h_tk;
    EngramL1Host::Config ctk;
    ctk.adapter_path        = path_join(td.path, "nano_q8.safetensors");
    ctk.tables_dir          = tdir;
    ctk.recipient_tok_path  = path_join(td.path, "tekken.json");
    ctk.tensor_prefix       = "block0_post.engram_graft";
    ctk.expected_d_model    = 3072;
    ctk.expected_streams    = 3;
    ctk.bos_id              = 1;
    ctk.min_normal_token_id = 1000;
    ctk.alpha               = 1.0;
    ctk.cache_rows          = 128;
    ctk.io_threads          = 4;
    assert(h_tk.init(ctk, &err));

    const int32_t tk_toks[5] = { 1, 10, 1000, 999, 1001 };
    const int32_t tk_pos[5]  = { 0, 1, 2, 3, 4 };
    const int32_t cu5[2]     = { 0, 5 };
    const int32_t sid_tk[1]  = { 1 };
    std::vector<uint16_t> tk_r(5u * 6144u);
    std::vector<uint8_t>  tk_v(5u);
    assert(h_tk.prepare_batch(5, 1, tk_toks, tk_pos, cu5, sid_tk, nullptr, 0, nullptr,
                              tk_r.data(), tk_v.data()));
    assert(tk_v[0] == 0u && tk_v[1] == 0u && tk_v[2] == 1u && tk_v[3] == 0u && tk_v[4] == 1u);

    /* All-control batch returns false (any_valid == false -> zero GPU work). */
    const int32_t ctrl_t[3] = { 0, 1, 10 }, ctrl_p[3] = { 0, 1, 2 };
    const int32_t sid_c[1]  = { 2 };
    assert(!h_tk.prepare_batch(3, 1, ctrl_t, ctrl_p, cu3, sid_c, nullptr, 0, nullptr,
                               tk_r.data(), tk_v.data()));
    assert(tk_v[0] == 0u && tk_v[1] == 0u && tk_v[2] == 0u);

    std::printf("  -> OK\n");
}

void test_native_q4_g64_row_interleaved_reader(TempDir& td) {
    std::printf("  [6] Native Q4 g64 row-interleaved reader (F32 bit-exact, F16/BF16, 1 pread/row, mmap, fail-closed)\n");

    const std::string tdir_fp8 = td.make_subdir("q4_cmp_fp8");
    const std::string tdir_f32 = td.make_subdir("q4_cmp_f32");
    const std::string tdir_f16 = td.make_subdir("q4_cmp_f16");
    const std::string tdir_bf16 = td.make_subdir("q4_cmp_bf16");
    const std::string tdir_bad = td.make_subdir("q4_cmp_bad");

    const auto& b2u = bytelevel_tables().b2u;
    auto esc = [](const std::string& s) {
        std::string o;
        for (unsigned char c : s) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else o.push_back((char)c);
        }
        return o;
    };
    std::string dj = "{\"added_tokens\":[],\"model\":{\"vocab\":{";
    for (int i = 0; i < 256; ++i) {
        if (i > 0) dj += ",";
        dj += "\"" + esc(b2u[(size_t)i]) + "\":" + std::to_string(i);
    }
    dj += "},\"merges\":[]}}";

    const int primes[24] = {
        3, 5, 7, 11, 13, 17, 19, 23,
        3, 5, 7, 11, 13, 17, 19, 23,
        3, 5, 7, 11, 13, 17, 19, 23
    };
    int64_t tot = 0;
    for (int p : primes) tot += p;
    std::string cj = "{\"primes\":[";
    for (int i = 0; i < 24; ++i) cj += (i ? "," : "") + std::to_string(primes[i]);
    cj += "],\"multipliers\":[1000003,2000003,3000017,4000037],\"pad_id\":2,\"token_map\":[";
    for (int i = 0; i < 256; ++i) cj += (i ? "," : "") + std::to_string(i + 1);
    cj += "]}";

    for (const char* rel : { "q4_cmp_fp8", "q4_cmp_f32", "q4_cmp_f16", "q4_cmp_bf16", "q4_cmp_bad" }) {
        td.write_text(path_join(rel, "tokenizer.json"), dj);
        td.write_text(path_join(rel, "engram-L1.json"), cj);
    }

    /* Synthesize deterministic FP8 E4M3 + UE8M0 donor table with diverse scales/signs/zeros. */
    std::vector<uint8_t> fp8_w((size_t)tot * 256u);
    std::vector<uint8_t> fp8_s((size_t)tot * 8u);
    for (int64_t r = 0; r < tot; ++r) {
        for (int g = 0; g < 8; ++g) {
            fp8_s[(size_t)r * 8u + (size_t)g] = (r == 0 && g < 2) ? 255u : (uint8_t)(118 + ((r + g) % 10));
        }
        for (int c = 0; c < 256; ++c) {
            const uint8_t sign = (((r * 13 + c * 7) & 1) != 0) ? 0x80u : 0x00u;
            const uint8_t mag  = (uint8_t)((r * 31 + c * 17) % 110);
            fp8_w[(size_t)r * 256u + (size_t)c] = (r == 0 && c < 64) ? 0u : (uint8_t)(sign | mag);
        }
    }
    {
        const uint64_t wb = fp8_w.size(), sb = fp8_s.size();
        const std::string hdr =
            "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" +
            std::to_string(tot) + ",256],\"data_offsets\":[0," + std::to_string(wb) +
            "]},\"layers.1.engram.embed.scale\":{\"dtype\":\"U8\",\"shape\":[" +
            std::to_string(tot) + ",8],\"data_offsets\":[" + std::to_string(wb) + "," +
            std::to_string(wb + sb) + "]}}";
        std::vector<uint8_t> bin;
        append_le64(bin, (uint64_t)hdr.size());
        bin.insert(bin.end(), hdr.begin(), hdr.end());
        bin.insert(bin.end(), fp8_w.begin(), fp8_w.end());
        bin.insert(bin.end(), fp8_s.begin(), fp8_s.end());
        td.write_bin("q4_cmp_fp8/engram-L1.safetensors", bin);
    }

    std::string err;
    Layer1EngramReader r_fp8_sim4;
    assert(r_fp8_sim4.open(tdir_fp8, 16, "", true, &err, false, 4));
    assert(!r_fp8_sim4.is_q4_g64());

    /* Compute exact FP32 donor rows from FP8 E4M3 + UE8M0 and pack into native Q4 g64 tables. */
    std::array<float, 256> e4{}, e8{};
    for (int i = 0; i < 256; ++i) {
        const int s = (i >> 7) & 1, e = (i >> 3) & 0xF, m = i & 7;
        float d = (e == 15 && m == 7) ? 0.0f : (e == 0 ? (float)m * std::ldexp(1.0f, -9)
                                                       : (1.0f + (float)m / 8.0f) * std::ldexp(1.0f, e - 7));
        e4[(size_t)i] = s ? -d : d;
        e8[(size_t)i] = (i == 255) ? 0.0f : std::ldexp(1.0f, i - 127);
    }

    auto write_q4_table = [&](const char* rel_dir, const char* fname,
                              Layer1EngramReader::Q4ScaleDtype sdt, const char* sdt_str,
                              Layer1EngramReader::Q4RowLayout lay, const char* lay_str,
                              bool signed_twos, const char* enc_str) {
        const size_t rb = (sdt == Layer1EngramReader::Q4ScaleDtype::F32) ? 144u : 136u;
        std::vector<uint8_t> payload((size_t)tot * rb, 0u);
        for (int64_t r = 0; r < tot; ++r) {
            float vals[256];
            for (int g = 0; g < 8; ++g) {
                const float sc = e8[fp8_s[(size_t)r * 8u + (size_t)g]];
                for (int j = 0; j < 32; ++j)
                    vals[g * 32 + j] = e4[fp8_w[(size_t)r * 256u + (size_t)(g * 32 + j)]] * sc;
            }
            const size_t n = Layer1EngramReader::pack_head_row_q4_g64(
                vals, payload.data() + (size_t)r * rb, sdt, lay, signed_twos);
            assert(n == rb);
        }
        const std::string hdr =
            std::string("{\"__metadata__\":{\"format\":\"engram_q4_g64_row_interleaved_v1\",") +
            "\"scale_dtype\":\"" + sdt_str + "\",\"row_layout\":\"" + lay_str +
            "\",\"nibble_encoding\":\"" + enc_str + "\"}," +
            "\"layers.1.engram.embed.q4_g64_rows\":{\"dtype\":\"U8\",\"shape\":[" +
            std::to_string(tot) + "," + std::to_string(rb) + "],\"data_offsets\":[0," +
            std::to_string(payload.size()) + "]}}";
        td.write_bin(path_join(rel_dir, fname), make_safetensors(hdr, payload));
    };

    write_q4_table("q4_cmp_f32", "engram-L1-q4-g64.safetensors",
                   Layer1EngramReader::Q4ScaleDtype::F32, "F32",
                   Layer1EngramReader::Q4RowLayout::ScalesThenCodes, "scales_then_codes",
                   false, "offset8");
    write_q4_table("q4_cmp_f16", "engram-L1-q4-g64.safetensors",
                   Layer1EngramReader::Q4ScaleDtype::F16, "F16",
                   Layer1EngramReader::Q4RowLayout::InterleavedScaleFirst, "interleaved_scale_first",
                   false, "offset8");
    write_q4_table("q4_cmp_bf16", "engram-L1-q4-g64.safetensors",
                   Layer1EngramReader::Q4ScaleDtype::BF16, "BF16",
                   Layer1EngramReader::Q4RowLayout::ScalesThenCodes, "scales_then_codes",
                   true, "signed_twos");

    /* 1. F32 native Q4 g64: 100% bit-exact BF16 equality vs FP8 sim_qbits=4 AND exactly 1 pread/row! */
    Layer1EngramReader r_f32, r_f32_mmap;
    assert(r_f32.open(tdir_f32, 16, "", true, &err, false, 0));
    assert(r_f32.is_q4_g64() && r_f32.q4_row_bytes() == 144u);
    assert(r_f32_mmap.open(tdir_f32, 16, "", true, &err, true, 0));
    r_f32_mmap.wait_preload_done();

    int64_t hids[24];
    assert(r_fp8_sim4.hash_window("hello world engram q4", hids));
    std::vector<uint16_t> out_sim4(6144), out_f32(6144), out_f32_mm(6144);
    assert(r_fp8_sim4.gather_6144_bf16(hids, out_sim4.data()));
    assert(r_f32.gather_6144_bf16(hids, out_f32.data()));
    assert(r_f32_mmap.gather_6144_bf16(hids, out_f32_mm.data()));
    assert(out_f32 == out_sim4);
    assert(out_f32_mm == out_sim4);
    assert(r_fp8_sim4.pread_calls() == 48u);
    assert(r_f32.pread_calls() == 24u);       /* Exact 2x syscall reduction! */
    assert(r_f32_mmap.pread_calls() == 0u && r_f32_mmap.mmap_reads() == 24u);

    /* Zero-group preservation on row 0 (first 64 elements zero). */
    uint16_t row0_sim[256], row0_f32[256];
    assert(r_fp8_sim4.read_row_bf16(0, row0_sim));
    assert(r_f32.read_row_bf16(0, row0_f32));
    assert(std::memcmp(row0_sim, row0_f32, sizeof row0_sim) == 0);
    for (int j = 0; j < 64; ++j) assert(row0_f32[j] == 0u);

    /* 2. F16 (136B, interleaved) & BF16 (136B, signed_twos): tight parity vs sim_qbits=4 & 1 pread/row. */
    Layer1EngramReader r_f16, r_bf16;
    assert(r_f16.open(tdir_f16, 16, "", true, &err, false, 0));
    assert(r_f16.is_q4_g64() && r_f16.q4_row_bytes() == 136u);
    assert(r_bf16.open(tdir_bf16, 16, "", true, &err, false, 0));
    assert(r_bf16.is_q4_g64() && r_bf16.q4_row_bytes() == 136u);
    std::vector<uint16_t> out_f16(6144), out_bf16(6144);
    assert(r_f16.gather_6144_bf16(hids, out_f16.data()));
    assert(r_bf16.gather_6144_bf16(hids, out_bf16.data()));
    assert(r_f16.pread_calls() == 24u && r_bf16.pread_calls() == 24u);
    for (size_t i = 0; i < 6144u; ++i) {
        const float ref = bf16_to_f32(out_sim4[i]);
        const float tol_f16 = std::max(1e-6f, std::fabs(ref) * 0.01f);
        const float tol_bf16 = std::max(1e-6f, std::fabs(ref) * 0.02f);
        assert(std::fabs(bf16_to_f32(out_f16[i]) - ref) <= tol_f16);
        assert(std::fabs(bf16_to_f32(out_bf16[i]) - ref) <= tol_bf16);
    }

    /* 2b. Canonical exporter alias: key layers.1.engram.embed.q4g64 + nibble_order=lo_even_hi_odd_bias8. */
    {
        const std::string tdir_q4g = td.make_subdir("q4_cmp_q4g64");
        td.write_text("q4_cmp_q4g64/engram-L1.json", cj);
        td.write_text("q4_cmp_q4g64/tokenizer.json", dj);
        std::vector<uint8_t> payload((size_t)tot * 136u, 0u);
        for (int64_t r = 0; r < tot; ++r) {
            float vals[256];
            for (int g = 0; g < 8; ++g) {
                const float sc = e8[fp8_s[(size_t)r * 8u + (size_t)g]];
                for (int j = 0; j < 32; ++j)
                    vals[g * 32 + j] = e4[fp8_w[(size_t)r * 256u + (size_t)(g * 32 + j)]] * sc;
            }
            const size_t n = Layer1EngramReader::pack_head_row_q4_g64(
                vals, payload.data() + (size_t)r * 136u,
                Layer1EngramReader::Q4ScaleDtype::F16,
                Layer1EngramReader::Q4RowLayout::ScalesThenCodes, false);
            assert(n == 136u);
        }
        const std::string hdr =
            "{\"__metadata__\":{\"format\":\"engram_l1_q4_g64_interleaved_v1\","
            "\"scale_dtype\":\"F16\",\"nibble_order\":\"lo_even_hi_odd_bias8\"},"
            "\"layers.1.engram.embed.q4g64\":{\"dtype\":\"U8\",\"shape\":[" +
            std::to_string(tot) + ",136],\"data_offsets\":[0," +
            std::to_string(payload.size()) + "]}}";
        td.write_bin("q4_cmp_q4g64/engram-L1-q4-g64.safetensors", make_safetensors(hdr, payload));
        Layer1EngramReader r_q4g;
        assert(r_q4g.open(tdir_q4g, 16, "", true, &err, false, 0));
        assert(r_q4g.is_q4_g64() && r_q4g.q4_row_bytes() == 136u);
        std::vector<uint16_t> out_q4g(6144);
        assert(r_q4g.gather_6144_bf16(hids, out_q4g.data()));
        assert(out_q4g == out_f16);
        assert(r_q4g.pread_calls() == 24u);
    }

    /* 3. Fail-closed checks: sim_qbits != 0 on native Q4 table, and mismatched scale_dtype/row_bytes. */
    Layer1EngramReader r_bad;
    assert(!r_bad.open(tdir_f16, 16, "", true, &err, false, 4));
    const std::string bad_hdr =
        "{\"__metadata__\":{\"scale_dtype\":\"F32\"},"
        "\"layers.1.engram.embed.q4_g64_rows\":{\"dtype\":\"U8\",\"shape\":[" +
        std::to_string(tot) + ",136],\"data_offsets\":[0," + std::to_string((size_t)tot * 136u) + "]}}";
    std::vector<uint8_t> bad_payload((size_t)tot * 136u, 0u);
    td.write_bin("q4_cmp_bad/engram-L1-q4-g64.safetensors", make_safetensors(bad_hdr, bad_payload));
    assert(!r_bad.open(tdir_bad, 16, "", true, &err, false, 0));

    std::printf("  -> OK\n");
}

}  /* namespace */

int main() {
    std::printf("engram_l1_common_test:\n");
    TempDir td;
    test_causal_utf8_bridge_64_and_256();
    test_donor_bpe_pread_mmap_and_sim_qbits(td);
    test_recipient_vocab_tekken_sentencepiece_and_rad(td);
    test_adapter_validator_bf16_and_q8_wres(td);
    test_host_parallel_async_rollback_and_tekken_masking(td);
    test_native_q4_g64_row_interleaved_reader(td);
    std::printf("ALL engram_l1_common_test CHECKS PASSED\n");
    return 0;
}
