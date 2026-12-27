// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
#include "heph_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace ktq {
namespace {

int say(const RadQuantWeight* w, int rc, const std::string& why) {
    std::fprintf(stderr, "radiance: heph: '%s': %s\n", w && w->name ? w->name : "?", why.c_str());
    return rc;
}

struct Import {
    Source*     src = nullptr;
    int         r4 = 0, ring = 0;
    std::string base;   /* layers.<L>.experts.<E>.w1 */
};

/* heph.json of a directory, read once a process. */
const Json* plan_of(const std::string& dir, std::string* why) {
    static std::mutex mu;
    static std::map<std::string, Json> read;
    std::lock_guard<std::mutex> lk(mu);
    const auto it = read.find(dir);
    if (it != read.end()) return &it->second;
    std::string text;
    Json j;
    if (!read_file(dir + "/heph.json", &text, why) || !parse_json(text.data(), text.data() + text.size(), &j, why)) return nullptr;
    return &(read[dir] = std::move(j));
}

bool pair_of(const Json* j, int p, int* out) {
    if (!j || j->kind != Json::Arr || j->arr.size() != 2 || j->arr[(size_t)p].kind != Json::Num) return false;
    const double v = j->arr[(size_t)p].num;
    *out = v >= 0 && v <= 64 ? (int)v : -1;
    return *out == v;
}

int find(const RadParam* o, int n_o, const RadQuantWeight* w, Import* im) {
    int l = -1, e = -1, end = 0;
    char way[8] = "";
    std::string dir, why;
    if (!w || !w->name) return RAD_E_INVAL;
    bool is_mtp = false;
    if (std::sscanf(w->name, "blk.%d.ffn_%7[a-z]_exps.%d.weight%n", &l, way, &e, &end) != 3 || !end || w->name[end] || l < 0 || e < 0) {
        end = 0;
        if (std::sscanf(w->name, "mtp.blk.%d.ffn_%7[a-z]_exps.%d.weight%n", &l, way, &e, &end) != 3 || !end || w->name[end] || l < 0 || e < 0)
            return RAD_E_UNSUPPORTED;
        is_mtp = true;
    }
    const int p = !std::strcmp(way, "up") ? 0 : !std::strcmp(way, "down") ? 1 : -1;
    if (p < 0) return RAD_E_UNSUPPORTED;
    for (int i = 0; i < n_o; ++i) {
        if (!o[i].key || std::strcmp(o[i].key, "src") || o[i].kind != RAD_P_STR || !o[i].sval) return say(w, RAD_E_INVAL, "the one option is src=DIR");
        dir = o[i].sval;
    }
    if (dir.empty()) return say(w, RAD_E_INVAL, "src=DIR is required");
    const Json* plan = plan_of(dir, &why);
    if (!plan) return say(w, RAD_E_FORMAT, dir + "/heph.json: " + why);
    const Json* layers = plan->get("layers");
    if (!layers || layers->kind != Json::Obj) return say(w, RAD_E_FORMAT, dir + "/heph.json has no \"layers\"");
    const Json* lay = is_mtp ? layers->get(("mtp." + std::to_string(l)).c_str())
                             : layers->get(std::to_string(l).c_str());
    if (!lay && is_mtp) lay = layers->get("mtp");
    if (!lay) return RAD_E_UNSUPPORTED;
    if (lay->kind == Json::Arr && !lay->arr.empty() && lay->arr[0].kind == Json::Arr) lay = (size_t)e < lay->arr.size() ? &lay->arr[(size_t)e] : nullptr;
    if (!pair_of(lay, p, &im->r4) || !pair_of(plan->get("ring"), p, &im->ring)) return say(w, RAD_E_FORMAT, dir + "/heph.json: no rate or ring for it");
    if (im->r4 == HEPH_RAW) im->ring = 1;
    im->base = (is_mtp ? "mtp_layers.0.experts." : ("layers." + std::to_string(l) + ".experts.")) + std::to_string(e) + (p ? ".w2" : ".w1");
    im->src = Source::open(dir, &why);
    if (im->src && is_mtp) {
        Tensor probe_t;
        std::string probe_why;
        if (im->src->find(im->base + ".weight", &probe_t, &probe_why) <= 0)
            im->base = "layers." + std::to_string(l) + ".experts." + std::to_string(e) + (p ? ".w2" : ".w1");
    }
    return im->src ? RAD_OK : say(w, RAD_E_FORMAT, why);
}

int fetch(Source* s, const std::string& name, int64_t rows, int64_t cols, std::vector<uint8_t>* out, std::string* why) {
    Tensor t;
    const int f = s->find(name, &t, why);
    if (f <= 0) { if (!f) *why = name + " is not in the source"; return f ? RAD_E_IO : RAD_E_NOTFOUND; }
    if (t.dtype != "U8" || t.shape != std::vector<int64_t>{ rows, cols } || t.bytes() != (uint64_t)(rows * cols)) {
        *why = name + " is not U8 [" + std::to_string(rows) + ", " + std::to_string(cols) + "]";
        return RAD_E_SHAPE;
    }
    out->resize((size_t)(rows * cols));
    return s->read(t, out->data(), why) ? RAD_OK : RAD_E_IO;
}

/* 0 and -0 are one value */
uint8_t no_neg_zero(uint8_t b) { return (uint8_t)(((b & 0x0F) == 0x08 ? 0 : b & 0x0F) | ((b & 0xF0) == 0x80 ? 0 : b & 0xF0)); }

}  // namespace

const RadQuantOption kHephOptions[1] = {
    { "src", RAD_P_STR, nullptr, "the directory of the encode: heph.json, config.json, the index and the shards (plugins/ktquant/tools/heph_source.py makes the first three)" },
};

int heph_encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    if (!w || !out) return RAD_E_INVAL;
    try {
        Import im;
        const int rc = find(o, n_o, w, &im);
        if (rc != RAD_OK) return rc;
        if (w->rank != 2 || heph_encoding_make(im.r4, im.ring, w->rows, w->cols, out) != RAD_OK)
            return say(w, RAD_E_SHAPE, "no record for r4 " + std::to_string(im.r4) + ", ring " + std::to_string(im.ring) + " at " + std::to_string(w->rows) + " x " + std::to_string(w->cols));
        return RAD_OK;
    } catch (const std::bad_alloc&) { return RAD_E_NOMEM; }
}

int64_t heph_row_block(const RadParam*, int, const RadQuantWeight*) { return 0; }

int heph_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0, int64_t rows, void* const* planes) {
    if (!w || !planes || !planes[1] || !planes[2]) return RAD_E_INVAL;
    if (row0 != 0 || rows != w->rows) return say(w, RAD_E_STATE, "this quantiser takes a weight whole");
    try {
        Import im;
        std::string why;
        std::vector<uint8_t> codes, scales, codes2((size_t)(rows * w->cols / 2)), scales2((size_t)(rows * w->cols / 32));
        int rc = find(o, n_o, w, &im);
        if (rc != RAD_OK) return rc;
        if (!heph_rate_ok(im.r4) || !heph_ring_ok(im.r4, im.ring) || rows % im.ring || w->cols % 128) return RAD_E_SHAPE;
        if ((rc = fetch(im.src, im.base + ".weight", rows, w->cols / 2, &codes, &why)) != RAD_OK || (rc = fetch(im.src, im.base + ".weight_scale", rows, w->cols / 32, &scales, &why)) != RAD_OK)
            return say(w, rc, why);
        const HephCode* code = heph_code_of(im.r4);
        uint32_t* const labels = static_cast<uint32_t*>(planes[1]);
        uint8_t* const exps = static_cast<uint8_t*>(planes[2]);
        if (heph_pack_exps(rows, w->cols, scales.data(), exps)) return say(w, RAD_E_FORMAT, "a scale is more than 3 steps below its row's largest; the encoder has to raise it");
        if (!code) std::memcpy(labels, codes.data(), codes.size());
        else {
            std::vector<uint8_t> lab((size_t)(rows * w->cols)), work(heph_find_work());
            const int64_t off = heph_find_labels(code, im.ring, rows, w->cols, codes.data(), lab.data(), work.data());
            if (off) return say(w, RAD_E_FORMAT, std::to_string(off) + " rings are not on the trellis of r4 " + std::to_string(im.r4) + ", ring " + std::to_string(im.ring));
            if (heph_pack_labels(code, rows, w->cols, lab.data(), labels)) return RAD_E_SHAPE;
        }
        if (heph_decode(code, im.ring, rows, w->cols, labels, exps, codes2.data(), scales2.data())) return RAD_E_SHAPE;
        for (size_t i = 0; i < codes.size(); ++i)
            if (no_neg_zero(codes[i]) != no_neg_zero(codes2[i])) return say(w, RAD_E_FORMAT, "decodes to other values than the source's at byte " + std::to_string(i));
        if (scales != scales2) return say(w, RAD_E_FORMAT, "decodes to other scales than the source's");
        return RAD_OK;
    } catch (const std::bad_alloc&) { return RAD_E_NOMEM; }
}

int heph_decode_rows(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes, int64_t row0, int64_t rows, float* out) {
    HephWeight h;
    const char* why = nullptr;
    const int rc = heph_encoding_read(e, &h, &why);
    if (rc != RAD_OK) return rc == RAD_E_UNSUPPORTED ? rc : say(w, rc, why ? why : "unreadable");
    if (w && (w->rows != h.rows || w->cols != h.cols)) return RAD_E_SHAPE;
    if (!planes || !planes[1] || !planes[2] || row0 < 0 || rows < 0 || row0 > h.rows - rows) return RAD_E_INVAL;
    if (!rows) return RAD_OK;
    if (!out) return RAD_E_INVAL;
    try {
        const int64_t lo = row0 / h.ring * h.ring, hi = (row0 + rows + h.ring - 1) / h.ring * h.ring, c = h.cols;
        std::vector<uint8_t> codes((size_t)((hi - lo) * c / 2)), scales((size_t)((hi - lo) * c / 32));
        if (heph_decode(h.code, h.ring, hi - lo, c, static_cast<const uint32_t*>(planes[1]) + lo * heph_row_words(c, h.r4),
                        static_cast<const uint8_t*>(planes[2]) + lo * heph_exp_bytes(c), codes.data(), scales.data()))
            return RAD_E_SHAPE;
        static const float val[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < c; ++i) {
                const int64_t at = row0 - lo + r;
                const int b = codes[(size_t)(at * c / 2 + i / 2)] >> 4 * (i & 1) & 15, s = scales[(size_t)(at * c / 32 + i / 32)];
                const float v = s == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(val[b & 7], s - 127);
                out[r * c + i] = b & 8 ? -v : v;
            }
        return RAD_OK;
    } catch (const std::bad_alloc&) { return RAD_E_NOMEM; }
}

}  // namespace ktq
