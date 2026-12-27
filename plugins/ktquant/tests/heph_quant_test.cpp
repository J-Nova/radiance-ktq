// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* heph_quant_test.cpp -- the heph importer on small random codewords: every rate, what it refuses, reading by rows,
 * and deterministic multi-threaded packing across thread counts and concurrent callers. */
#undef NDEBUG
#include "heph_quant.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Weight { std::string name; int64_t rows, cols; std::vector<uint8_t> codes, scales; };

/* A weight on the code's trellis: random labels, decoded. */
Weight make(const std::string& name, int r4, int ring, int64_t rows, int64_t cols, std::mt19937& rg) {
    Weight w{ name, rows, cols, std::vector<uint8_t>((size_t)(rows * cols / 2)), std::vector<uint8_t>((size_t)(rows * cols / 32)) };
    for (uint8_t& s : w.scales) s = (uint8_t)(120 + rg() % 4);
    const HephCode* c = heph_code_of(r4);
    if (!c) { for (uint8_t& b : w.codes) b = (uint8_t)rg(); return w; }
    std::vector<uint8_t> lab((size_t)(rows * cols)), exps((size_t)(rows * heph_exp_bytes(cols)));
    std::vector<uint32_t> labels((size_t)(rows * heph_row_words(cols, r4)));
    for (int64_t i = 0; i < rows * cols; ++i) { const HephPhase& p = c->ph[(i & 3) % c->phases]; lab[(size_t)i] = (uint8_t)(rg() & ((1u << (p.coded + p.free)) - 1)); }
    assert(!heph_pack_labels(c, rows, cols, lab.data(), labels.data()) && !heph_pack_exps(rows, cols, w.scales.data(), exps.data()));
    assert(!heph_decode(c, ring, rows, cols, labels.data(), exps.data(), w.codes.data(), nullptr));
    return w;
}
void put(const std::string& path, const std::string& text) { FILE* f = std::fopen(path.c_str(), "wb"); assert(f && std::fwrite(text.data(), 1, text.size(), f) == text.size()); std::fclose(f); }
void write(const std::string& dir, const std::vector<Weight>& ws, const std::string& plan) {
    std::string h, body;
    for (const Weight& w : ws)
        for (int s = 0; s < 2; ++s) {
            const std::vector<uint8_t>& v = s ? w.scales : w.codes;
            h += (h.empty() ? "{" : ",") + ("\"" + w.name) + (s ? ".weight_scale" : ".weight") + "\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(w.rows) + "," + std::to_string(w.cols / (s ? 32 : 2)) +
                 "],\"data_offsets\":[" + std::to_string(body.size()) + "," + std::to_string(body.size() + v.size()) + "]}";
            body.append((const char*)v.data(), v.size());
        }
    h += "}";
    const uint64_t n = h.size();
    put(dir + "/model.safetensors", std::string((const char*)&n, 8) + h + body);
    put(dir + "/config.json", "{\"num_hidden_layers\": 4, \"quantization_config\": {\"quant_method\": \"ktq\"}}");
    put(dir + "/heph.json", plan);
}
struct Planes { RadEncoding e{}; std::vector<uint8_t> codes; std::vector<uint32_t> labels; std::vector<uint8_t> exps; int rc = 0; };
Planes run(const std::string& dir, const char* name, int64_t rows, int64_t cols) {
    Planes p;
    RadParam o[1] = { RAD_STR("src", dir.c_str()) };
    RadQuantWeight w{};
    w.name = name; w.rank = 2; w.shape[0] = w.rows = rows; w.shape[1] = w.cols = cols; w.layer = w.expert = -1;
    if ((p.rc = ktq::heph_encoding(o, 1, &w, &p.e)) != RAD_OK) return p;
    p.codes.resize((size_t)rows); p.labels.resize((size_t)(p.e.plane[1].extent[0] * p.e.plane[1].extent[1])); p.exps.resize((size_t)(p.e.plane[2].extent[0] * p.e.plane[2].extent[1]));
    void* const pl[3] = { p.codes.data(), p.labels.data(), p.exps.data() };
    p.rc = ktq::heph_quantize(o, 1, &w, nullptr, 0, rows, pl);
    return p;
}
}  // namespace

int main() {
    std::mt19937 rg(5);
    char tmpl[] = "/tmp/heph_quant_XXXXXX";
    const std::string root = mkdtemp(tmpl);
    const auto dir = [&](const char* n) { const std::string d = root + "/" + n; assert(!std::system(("mkdir " + d).c_str())); return d; };
    /* layer 2: a pair of rates an expert, all nine; layer 3: one pair */
    std::vector<Weight> ws;
    std::string plan = "{\"ring\": [4, 2], \"layers\": {\"2\": [";
    for (int e = 0; e < 9; ++e) {
        const int up = 8 + e, dn = 16 - e;
        ws.push_back(make("layers.2.experts." + std::to_string(e) + ".w1", up, 4, 256, 128, rg));
        ws.push_back(make("layers.2.experts." + std::to_string(e) + ".w2", dn, 2, 128, 256, rg));
        plan += std::string(e ? ", " : "") + "[" + std::to_string(up) + ", " + std::to_string(dn) + "]";
    }
    ws.push_back(make("layers.3.experts.0.w1", 12, 4, 256, 128, rg));
    ws.push_back(make("layers.3.experts.0.w2", 13, 2, 128, 256, rg));
    plan += "], \"3\": [12, 13]}}";
    const std::string good = dir("good");
    write(good, ws, plan);
    for (const Weight& w : ws) {
        int l = 0, e = 0, m = 0;
        assert(std::sscanf(w.name.c_str(), "layers.%d.experts.%d.w%d", &l, &e, &m) == 3);
        const std::string name = "blk." + std::to_string(l) + (m == 1 ? ".ffn_up_exps." : ".ffn_down_exps.") + std::to_string(e) + ".weight";
        Planes p = run(good, name.c_str(), w.rows, w.cols);
        assert(p.rc == RAD_OK);
        HephWeight h{};
        const char* why = nullptr;
        assert(heph_encoding_read(&p.e, &h, &why) == RAD_OK && h.rows == w.rows && h.cols == w.cols && h.r4 == (l == 3 ? 11 + m : m == 1 ? 8 + e : 16 - e));
        /* rows 5 .. 11 cross ring borders */
        const void* const pl[3] = { p.codes.data(), p.labels.data(), p.exps.data() };
        std::vector<float> f((size_t)(7 * w.cols));
        assert(ktq::heph_decode_rows(&p.e, nullptr, pl, 5, 7, f.data()) == RAD_OK);
        static const float val[8] = { 0, .5f, 1, 1.5f, 2, 3, 4, 6 };
        for (int64_t i = 0; i < 7 * w.cols; ++i) {
            const int64_t at = 5 * w.cols + i;
            const int b = w.codes[(size_t)(at / 2)] >> 4 * (at & 1) & 15;
            assert(f[(size_t)i] == std::ldexp(b & 8 ? -val[b & 7] : val[b & 7], w.scales[(size_t)(at / 32)] - 127));
        }
    }
    assert(run(good, "blk.1.ffn_up_exps.0.weight", 256, 128).rc == RAD_E_UNSUPPORTED);        /* not listed: the next rule */
    assert(run(good, "blk.2.ffn_up_shexp.weight", 256, 128).rc == RAD_E_UNSUPPORTED);
    assert(run(good, "mtp.blk.2.ffn_up_exps.0.weight", 256, 128).rc == RAD_E_UNSUPPORTED);
    /* Explicit "mtp" entry in heph.json imports mtp.blk.<L>.ffn_{up,down}_exps.<E>.weight. */
    {
        const std::string mtp_dir = dir("mtp");
        std::vector<Weight> mws = {
            make("mtp_layers.0.experts.0.w1", 12, 4, 256, 128, rg),
            make("mtp_layers.0.experts.0.w2", 14, 2, 128, 256, rg),
        };
        write(mtp_dir, mws, "{\"ring\": [4, 2], \"layers\": {\"mtp\": [12, 14]}}");
        assert(run(mtp_dir, "mtp.blk.92.ffn_up_exps.0.weight", 256, 128).rc == RAD_OK);
        assert(run(mtp_dir, "mtp.blk.92.ffn_down_exps.0.weight", 128, 256).rc == RAD_OK);
    }
    assert(run(good, "blk.2.ffn_up_exps.0.weight", 128, 128).rc == RAD_E_SHAPE);
    /* another rate or ring than it was coded at, one changed code, a scale out of reach */
    const std::string rate = dir("rate"), ring = dir("ring"), code = dir("code"), scale = dir("scale");
    std::vector<Weight> one(ws.end() - 2, ws.end());
    write(rate, one, "{\"ring\": [4, 2], \"layers\": {\"3\": [13, 13]}}");
    write(ring, one, "{\"ring\": [2, 2], \"layers\": {\"3\": [12, 13]}}");
    for (const std::string& d : { rate, ring }) assert(run(d, "blk.3.ffn_up_exps.0.weight", 256, 128).rc == RAD_E_FORMAT);
    int refused = 0;
    for (int i = 0; i < 16; ++i) {   /* some single changes are codewords' neighbours at no place; count */
        std::vector<Weight> bad = one;
        bad[0].codes[(size_t)(997 * i)] ^= 1;
        const std::string d = dir(("code" + std::to_string(i)).c_str());
        write(d, bad, "{\"ring\": [4, 2], \"layers\": {\"3\": [12, 13]}}");
        refused += run(d, "blk.3.ffn_up_exps.0.weight", 256, 128).rc == RAD_E_FORMAT;
    }
    assert(refused >= 14);
    std::vector<Weight> far = one;
    far[0].scales[0] = 100;
    write(scale, far, "{\"ring\": [4, 2], \"layers\": {\"3\": [12, 13]}}");
    assert(run(scale, "blk.3.ffn_up_exps.0.weight", 256, 128).rc == RAD_E_FORMAT);

    /* Multi-thread determinism across thread counts (1, 2, 4, 7, 16), raw K4, tail refusals, and concurrent outer callers. */
    {
        const std::string mt_dir = dir("mt");
        std::vector<Weight> mtw = {
            make("layers.0.experts.0.w1", 13, 4, 384, 256, rg),
            make("layers.0.experts.0.w2", 11, 2, 256, 512, rg),
            make("layers.1.experts.0.w1", 16, 1, 128, 256, rg),
            make("layers.1.experts.0.w2", 9,  2, 256, 256, rg),
        };
        write(mt_dir, mtw, "{\"ring\": [4, 2], \"layers\": {\"0\": [13, 11], \"1\": [16, 9]}}");

        const char* names[4] = {
            "blk.0.ffn_up_exps.0.weight",
            "blk.0.ffn_down_exps.0.weight",
            "blk.1.ffn_up_exps.0.weight",
            "blk.1.ffn_down_exps.0.weight",
        };
        std::vector<Planes> ref_p(4);
        ::setenv("KTQ_HEPH_THREADS", "1", 1);
        for (int i = 0; i < 4; ++i) {
            ref_p[(size_t)i] = run(mt_dir, names[i], mtw[(size_t)i].rows, mtw[(size_t)i].cols);
            assert(ref_p[(size_t)i].rc == RAD_OK);
        }
        for (const char* tc : { "2", "4", "7", "16" }) {
            ::setenv("KTQ_HEPH_THREADS", tc, 1);
            for (int i = 0; i < 4; ++i) {
                Planes got = run(mt_dir, names[i], mtw[(size_t)i].rows, mtw[(size_t)i].cols);
                assert(got.rc == RAD_OK);
                assert(got.labels == ref_p[(size_t)i].labels);
                assert(got.exps == ref_p[(size_t)i].exps);
            }
        }

        /* Bad scale in a non-zero worker slice must still refuse deterministically under multi-threading. */
        const std::string mt_bad_scale = dir("mt_bad_scale");
        std::vector<Weight> bsw = { mtw[0], mtw[1] };
        bsw[0].scales[(size_t)(300 * (bsw[0].cols / 32))] = 90;
        write(mt_bad_scale, bsw, "{\"ring\": [4, 2], \"layers\": {\"0\": [13, 11]}}");
        ::setenv("KTQ_HEPH_THREADS", "8", 1);
        assert(run(mt_bad_scale, "blk.0.ffn_up_exps.0.weight", bsw[0].rows, bsw[0].cols).rc == RAD_E_FORMAT);

        /* Bad trellis codes across multiple slices must refuse identically on 1 and 8 threads. */
        const std::string mt_bad_code = dir("mt_bad_code");
        std::vector<Weight> bcw = { mtw[0], mtw[1] };
        for (int r : { 8, 120, 260, 360 }) bcw[0].codes[(size_t)(r * (bcw[0].cols / 2) + 3)] ^= 0x05;
        write(mt_bad_code, bcw, "{\"ring\": [4, 2], \"layers\": {\"0\": [13, 11]}}");
        ::setenv("KTQ_HEPH_THREADS", "1", 1);
        const int rc1 = run(mt_bad_code, "blk.0.ffn_up_exps.0.weight", bcw[0].rows, bcw[0].cols).rc;
        ::setenv("KTQ_HEPH_THREADS", "8", 1);
        const int rc8 = run(mt_bad_code, "blk.0.ffn_up_exps.0.weight", bcw[0].rows, bcw[0].cols).rc;
        assert(rc1 == RAD_E_FORMAT && rc8 == RAD_E_FORMAT);

        /* Concurrent outer callers (simulating rad-convert parallel jobs contending on the pool). */
        ::setenv("KTQ_HEPH_THREADS", "8", 1);
        std::vector<std::thread> callers;
        for (int t = 0; t < 8; ++t) {
            callers.emplace_back([&, t] {
                for (int it = 0; it < 6; ++it) {
                    const int idx = (t + it) & 3;
                    Planes got = run(mt_dir, names[idx], mtw[(size_t)idx].rows, mtw[(size_t)idx].cols);
                    assert(got.rc == RAD_OK);
                    assert(got.labels == ref_p[(size_t)idx].labels);
                    assert(got.exps == ref_p[(size_t)idx].exps);
                }
            });
        }
        for (std::thread& th : callers) th.join();
        ::unsetenv("KTQ_HEPH_THREADS");
    }

    /* TP4 Flash geometry: omitted "seg" preserves legacy e2s2048; explicit "seg": 0 selects
     * heph_best_seg(1792) = e2s256, and heph_quantize is bit-identical across thread counts. */
    {
        const std::string def2048 = dir("wide_def");
        std::vector<Weight> wws{ make("layers.4.experts.0.w2", 12, 2, 256, 1792, rg) };
        write(def2048, wws, "{\"ring\": [4, 2], \"layers\": {\"4\": [12, 12]}}");
        Planes d0 = run(def2048, "blk.4.ffn_down_exps.0.weight", 256, 1792);
        assert(d0.rc == RAD_OK && !std::strcmp(d0.e.scheme, HEPH_SCHEME_FULL) && d0.e.plane[2].extent[1] == 15);
        const std::string wide = dir("wide");
        write(wide, wws, "{\"ring\": [4, 2], \"seg\": 0, \"layers\": {\"4\": [12, 12]}}");
        assert(::setenv("OMP_NUM_THREADS", "1", 1) == 0);
        Planes a = run(wide, "blk.4.ffn_down_exps.0.weight", 256, 1792);
        assert(a.rc == RAD_OK && !std::strcmp(a.e.scheme, "heph.d1/mxfp4/e2s256") && a.e.plane[2].extent[1] == 21);
        assert(::setenv("OMP_NUM_THREADS", "4", 1) == 0);
        Planes b = run(wide, "blk.4.ffn_down_exps.0.weight", 256, 1792);
        assert(b.rc == RAD_OK && b.labels == a.labels && b.exps == a.exps && !std::strcmp(b.e.scheme, a.e.scheme));
        /* Explicit seg=512 in heph.json: e2s512 container, 18 exponent bytes a row. */
        const std::string s512 = dir("s512");
        write(s512, wws, "{\"ring\": [4, 2], \"seg\": [256, 512], \"layers\": {\"4\": [12, 12]}}");
        Planes c = run(s512, "blk.4.ffn_down_exps.0.weight", 256, 1792);
        assert(c.rc == RAD_OK && !std::strcmp(c.e.scheme, "heph.d1/mxfp4/e2s512") && c.e.plane[2].extent[1] == 18 && c.labels == a.labels);
        ::unsetenv("OMP_NUM_THREADS");
    }
    assert(!std::system(("rm -r " + root).c_str()));
    std::printf("heph_quant_test: ALL PASS (%d of 16 single changed codes refused)\n", refused);
}
