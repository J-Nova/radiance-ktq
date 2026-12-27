// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
#include "heph_quant.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace ktq {
namespace {

int say(const RadQuantWeight* w, int rc, const std::string& why) {
    std::fprintf(stderr, "radiance: heph: '%s': %s\n", w && w->name ? w->name : "?", why.c_str());
    return rc;
}

struct Import {
    Source*     src = nullptr;
    int         r4 = 0, ring = 0;
    int64_t     seg = HEPH_SEG;   /* exponent segment from heph.json "seg"; absent = 2048, 0 = heph_best_seg(cols) */
    std::string base;   /* layers.<L>.experts.<E>.w1 */
};

/* Reusable per-worker scratch buffers so multi-thousand-weight imports avoid repeated mmap/munmap churn. */
struct Scratch {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> work;
    std::vector<uint8_t> lab;
    std::vector<uint8_t> codes2;
    std::vector<uint8_t> scales2;
};

struct SliceRes {
    bool    oom       = false;
    bool    exp_err   = false;
    int64_t off       = 0;
    bool    shape_err = false;
    int64_t bad_byte  = -1;
    bool    bad_scale = false;
};

int parse_env_threads(const char* name) {
    const char* s = std::getenv(name);
    if (!s || !*s) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0' || v <= 0) return 0;
    return (int)std::min<long>(v, 64);
}

int default_hw_threads() {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        const int c = CPU_COUNT(&mask);
        if (c > 0) return std::min(c, 32);
    }
#endif
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    return (int)std::min(hw, 32u);
}

/* Desired worker count for one weight, and whether KTQ_HEPH_THREADS explicitly pinned it. */
int wanted_threads(bool* explicit_pin) {
    const int ktq_n = parse_env_threads("KTQ_HEPH_THREADS");
    if (ktq_n > 0) {
        if (explicit_pin) *explicit_pin = true;
        return ktq_n;
    }
    if (explicit_pin) *explicit_pin = false;
    const int omp_n = parse_env_threads("OMP_NUM_THREADS");
    if (omp_n > 0) return std::min(omp_n, 32);
    static const int hw = default_hw_threads();
    return hw;
}

class HephPool {
public:
    std::mutex job_mu;

    ~HephPool() {
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (std::thread& t : workers_)
            if (t.joinable()) t.join();
    }

    template <class F>
    void run(int total_threads, Scratch& caller_sc, F&& body) {
        const int nw = total_threads - 1;
        ensure_workers(nw);
        std::function<void(int, Scratch&)> task(std::forward<F>(body));
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            fn_ = &task;
            active_workers_ = nw;
            pending_ = nw;
            ++gen_;
        }
        cv_work_.notify_all();

        task(0, caller_sc);

        {
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_done_.wait(lk, [&] { return pending_ == 0; });
            fn_ = nullptr;
            active_workers_ = 0;
        }
    }

private:
    void ensure_workers(int need) {
        const int have = (int)workers_.size();
        if (need <= have) return;
        scratch_.reserve((size_t)need);
        workers_.reserve((size_t)need);
        for (int id = have; id < need; ++id) {
            scratch_.push_back(std::make_unique<Scratch>());
            Scratch* sc = scratch_.back().get();
            uint64_t seen_gen = 0;
            {
                std::lock_guard<std::mutex> lk(cv_mu_);
                seen_gen = gen_;
            }
            workers_.emplace_back([this, id, sc, seen_gen]() mutable {
                for (;;) {
                    const std::function<void(int, Scratch&)>* task = nullptr;
                    bool run_it = false;
                    {
                        std::unique_lock<std::mutex> lk(cv_mu_);
                        cv_work_.wait(lk, [&] { return stop_ || gen_ != seen_gen; });
                        if (stop_) return;
                        seen_gen = gen_;
                        if (id < active_workers_) {
                            task = fn_;
                            run_it = true;
                        }
                    }
                    if (run_it) {
                        (*task)(id + 1, *sc);
                        std::lock_guard<std::mutex> lk(cv_mu_);
                        if (--pending_ == 0) cv_done_.notify_one();
                    }
                }
            });
        }
    }

    std::mutex                                        cv_mu_;
    std::condition_variable                           cv_work_;
    std::condition_variable                           cv_done_;
    std::vector<std::thread>                          workers_;
    std::vector<std::unique_ptr<Scratch>>             scratch_;
    uint64_t                                          gen_ = 0;
    int                                               active_workers_ = 0;
    int                                               pending_ = 0;
    bool                                              stop_ = false;
    const std::function<void(int, Scratch&)>*         fn_ = nullptr;
};

HephPool& heph_pool() {
    static HephPool pool;
    return pool;
}

std::atomic<int>& active_heph_callers() {
    static std::atomic<int> n{0};
    return n;
}

struct CallerCountGuard {
    std::atomic<int>& ref;
    int               callers;
    explicit CallerCountGuard(std::atomic<int>& r)
        : ref(r), callers(r.fetch_add(1, std::memory_order_acq_rel) + 1) {}
    ~CallerCountGuard() { ref.fetch_sub(1, std::memory_order_acq_rel); }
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
    {   /* optional "seg": a segment size, or [up, down] like ring; absent = e2s2048, 0 = heph_best_seg(cols) */
        const Json* sg = plan->get("seg");
        if (sg && sg->kind == Json::Arr && !sg->arr.empty() && sg->arr[0].kind == Json::Num) {
            if ((size_t)p < sg->arr.size() && sg->arr[(size_t)p].kind == Json::Num) im->seg = (int64_t)sg->arr[(size_t)p].num;
        } else if (sg && sg->kind == Json::Num) im->seg = (int64_t)sg->num;
        if (im->seg && !heph_seg_ok(im->seg)) return say(w, RAD_E_FORMAT, dir + "/heph.json: seg must be 0 or 128..2048, power of two");
    }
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
        if (w->rank != 2 || heph_encoding_make_seg(im.r4, im.ring, w->rows, w->cols, im.seg, out) != RAD_OK)
            return say(w, RAD_E_SHAPE, "no record for r4 " + std::to_string(im.r4) + ", ring " + std::to_string(im.ring) + " at " + std::to_string(w->rows) + " x " + std::to_string(w->cols));
        return RAD_OK;
    } catch (const std::bad_alloc&) { return RAD_E_NOMEM; }
}

int64_t heph_row_block(const RadParam*, int, const RadQuantWeight*) { return 0; }

int heph_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0, int64_t rows, void* const* planes) {
    if (!w || !planes || !planes[1] || !planes[2]) return RAD_E_INVAL;
    if (row0 != 0 || rows != w->rows) return say(w, RAD_E_STATE, "this quantiser takes a weight whole");
    try {
        CallerCountGuard caller_guard(active_heph_callers());
        thread_local Scratch tl_sc;
        Import im;
        std::string why;
        int rc = find(o, n_o, w, &im);
        if (rc != RAD_OK) return rc;
        const int64_t cols = w->cols;
        if (rows <= 0 || cols <= 0 || !heph_rate_ok(im.r4) || !heph_ring_ok(im.r4, im.ring) || rows % im.ring || cols % 128)
            return RAD_E_SHAPE;
        const int64_t cb_row = cols / 2, sb_row = cols / 32;
        if ((rc = fetch(im.src, im.base + ".weight", rows, cb_row, &tl_sc.codes, &why)) != RAD_OK ||
            (rc = fetch(im.src, im.base + ".weight_scale", rows, sb_row, &tl_sc.scales, &why)) != RAD_OK)
            return say(w, rc, why);

        const HephCode* const code = heph_code_of(im.r4);
        uint32_t* const labels = static_cast<uint32_t*>(planes[1]);
        uint8_t* const exps = static_cast<uint8_t*>(planes[2]);
        const int64_t seg = im.seg ? im.seg : heph_best_seg(cols);
        if (!seg) return RAD_E_SHAPE;
        const int64_t rw = heph_row_words(cols, im.r4);
        const int64_t eb = heph_exp_bytes_seg(cols, seg);
        const int64_t n_groups = rows / im.ring;
        const uint8_t* const codes_ptr = tl_sc.codes.data();
        const uint8_t* const scales_ptr = tl_sc.scales.data();

        bool explicit_pin = false;
        const int want = wanted_threads(&explicit_pin);
        const int budget = std::max(1, want - (caller_guard.callers - 1));
        const int64_t max_by_work = explicit_pin
                                        ? n_groups
                                        : std::min<int64_t>(n_groups / 4, (rows * cols) / 16384);
        int nt = (int)std::max<int64_t>(1, std::min<int64_t>(budget, max_by_work));

        HephPool& pool = heph_pool();
        std::unique_lock<std::mutex> pool_lk(pool.job_mu, std::defer_lock);
        if (nt > 1 && !pool_lk.try_lock()) nt = 1;

        std::vector<SliceRes> res((size_t)nt);
        auto run_slice = [&](int k, Scratch& sc) {
            SliceRes& r = res[(size_t)k];
            try {
                const int64_t g0 = (n_groups * k) / nt;
                const int64_t g1 = (n_groups * (k + 1)) / nt;
                const int64_t sr0 = g0 * im.ring;
                const int64_t srn = (g1 - g0) * im.ring;
                if (srn <= 0) return;

                const uint8_t* const s_codes = codes_ptr + (size_t)(sr0 * cb_row);
                const uint8_t* const s_scales = scales_ptr + (size_t)(sr0 * sb_row);
                uint32_t* const s_labels = labels + (size_t)(sr0 * rw);
                uint8_t* const s_exps = exps + (size_t)(sr0 * eb);

                if (heph_pack_exps_seg(srn, cols, seg, s_scales, s_exps)) {
                    r.exp_err = true;
                    return;
                }
                if (!code) {
                    std::memcpy(s_labels, s_codes, (size_t)(srn * cb_row));
                } else {
                    const size_t lab_need = (size_t)(srn * cols);
                    const size_t work_need = heph_find_work();
                    if (sc.lab.size() < lab_need) sc.lab.resize(lab_need);
                    if (sc.work.size() < work_need) sc.work.resize(work_need);
                    r.off = heph_find_labels(code, im.ring, srn, cols, s_codes, sc.lab.data(), sc.work.data());
                    if (r.off != 0) return;
                    if (heph_pack_labels(code, srn, cols, sc.lab.data(), s_labels)) {
                        r.shape_err = true;
                        return;
                    }
                }
                const size_t c2_need = (size_t)(srn * cb_row);
                const size_t s2_need = (size_t)(srn * sb_row);
                if (sc.codes2.size() < c2_need) sc.codes2.resize(c2_need);
                if (sc.scales2.size() < s2_need) sc.scales2.resize(s2_need);
                if (heph_decode_seg(code, im.ring, srn, cols, seg, s_labels, s_exps, sc.codes2.data(), sc.scales2.data())) {
                    r.shape_err = true;
                    return;
                }
                for (size_t i = 0; i < c2_need; ++i) {
                    if (no_neg_zero(s_codes[i]) != no_neg_zero(sc.codes2[i])) {
                        r.bad_byte = sr0 * cb_row + (int64_t)i;
                        return;
                    }
                }
                if (std::memcmp(s_scales, sc.scales2.data(), s2_need) != 0) r.bad_scale = true;
            } catch (const std::bad_alloc&) {
                r.oom = true;
            }
        };

        if (nt > 1) pool.run(nt, tl_sc, run_slice);
        else run_slice(0, tl_sc);

        if (pool_lk.owns_lock()) pool_lk.unlock();

        for (int k = 0; k < nt; ++k)
            if (res[(size_t)k].oom) return RAD_E_NOMEM;
        for (int k = 0; k < nt; ++k)
            if (res[(size_t)k].exp_err)
                return say(w, RAD_E_FORMAT, "a scale is more than 3 steps below its segment's largest; the encoder has to raise it");
        int64_t total_off = 0;
        for (int k = 0; k < nt; ++k) {
            if (res[(size_t)k].off < 0) return RAD_E_SHAPE;
            total_off += res[(size_t)k].off;
        }
        if (total_off)
            return say(w, RAD_E_FORMAT, std::to_string(total_off) + " rings are not on the trellis of r4 " +
                                            std::to_string(im.r4) + ", ring " + std::to_string(im.ring));
        for (int k = 0; k < nt; ++k)
            if (res[(size_t)k].shape_err) return RAD_E_SHAPE;
        for (int k = 0; k < nt; ++k)
            if (res[(size_t)k].bad_byte >= 0)
                return say(w, RAD_E_FORMAT, "decodes to other values than the source's at byte " +
                                                std::to_string(res[(size_t)k].bad_byte));
        for (int k = 0; k < nt; ++k)
            if (res[(size_t)k].bad_scale)
                return say(w, RAD_E_FORMAT, "decodes to other scales than the source's");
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
        if (heph_decode_seg(h.code, h.ring, hi - lo, c, h.seg, static_cast<const uint32_t*>(planes[1]) + lo * heph_row_words(c, h.r4),
                        static_cast<const uint8_t*>(planes[2]) + lo * heph_exp_bytes_seg(c, h.seg), codes.data(), scales.data()))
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
