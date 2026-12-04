/* r4d_iqr_layout.cpp -- the IQR logits weights' stored form (r4d_iqr.h) from a container's
 * planes, and back. Pure host C++, as r4d_fp8_layout.cpp.
 */

#include "r4d_plugin.h"
#include "r4d_iqr.h"
#include "r4d_enc.h"

#include <cstdint>
#include <cstring>

using namespace r4d_iqr;

namespace {

int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while (((int64_t)1 << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}

int signed_bits(uint32_t dt) {
    static const uint32_t kS[] = { RAD_I2, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_I7 };
    for (int i = 0; i < 6; ++i)
        if (dt == kS[i]) return i + 2;
    return 0;
}

/* The scale plane a form reads: one bf16 per [1 x 128], or E4M3 per [1 x 128] under an f32 or bf16
 * second level for the tensor or the row. */
bool scale_form(const RadEncoding* enc, int want_planes, uint32_t* out) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    /* one f32 a row (block [1 x whole]), with a "scale.col" f32 a [whole x 128] or none */
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        sc->dtype == RAD_F32 && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        return true;
    }
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128) return false;
    if (!s2) {
        if (sc->dtype != RAD_BF16 || enc->n_planes != want_planes) return false;
        *out = kBf16;
        return true;
    }
    if (sc->dtype != RAD_F8E4M3 || enc->n_planes != want_planes + 1) return false;
    if (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
        s2->block[1] != 0 || (s2->block[0] != 0 && s2->block[0] != 1))
        return false;
    *out = s2->block[0] == 0 ? kE4m3Tensor : kE4m3Row;
    return true;
}

/* Which IQR form `enc` is at transform `tr`, and the entries its table holds. Int8 codes are not
 * one: the int8 GEMMs read them as they are. */
bool classify(const RadEncoding* enc, const char* tr, Form* f, int64_t* entries) {
    *f = Form{};
    *entries = 0;
    if (!enc || std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    if (rad_enc_is(enc, "trellis")) {
        const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
        const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        uint32_t sc = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 || !scale_form(enc, mp ? 4 : 3, &sc))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        const int L = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || lrb < 0 || lrb > lrun)
            return false;
        f->kind = mp ? kTrellisMad : kTrellis; f->bits = (uint32_t)b; f->L = (uint32_t)L; f->lrun = (uint32_t)lrun;
        f->lrb = (uint32_t)lrb; f->scale = sc;
        *entries = tp->extent[0];
        return span(*f) <= 16;
    }
    if (!rad_enc_is(enc, "affine")) return false;
    uint32_t sc = 0;
    if (cp.block[0] != 1) return false;
    if (cp.block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(enc, "grid");
        const int b = unsigned_bits(cp.dtype) ? unsigned_bits(cp.dtype)
                    : cp.dtype == RAD_U9 ? 9 : cp.dtype == RAD_U10 ? 10 : cp.dtype == RAD_U11 ? 11
                    : cp.dtype == RAD_U12 ? 12 : 0;
        const int lv = log2_exact(cp.block[1]);
        if (!gr || !b || lv < 1 || lv > 2 || !scale_form(enc, 3, &sc) || sc != kBf16 ||
            gr->kind != RAD_PLANE_TABLE || gr->dtype != RAD_I8 || gr->extent[1] != cp.block[1] ||
            gr->extent[0] < 1 || gr->extent[0] > ((int64_t)1 << b) ||
            ((int64_t)1 << b) * cp.block[1] > 16384)
            return false;
        f->kind = kGrid; f->bits = (uint32_t)b; f->lv = (uint32_t)lv; f->scale = kBf16;
        *entries = gr->extent[0];
        return true;
    }
    if (const int b = signed_bits(cp.dtype)) {
        if (!scale_form(enc, 2, &sc) || sc != kBf16) return false;
        f->kind = kSigned; f->bits = (uint32_t)b;
        return true;
    }
    const int b = unsigned_bits(cp.dtype);
    if (!b || b > 8 || (b == 8 && !rad_enc_plane(enc, "zero"))) return false;
    if (const RadEncPlane* zp = rad_enc_plane(enc, "zero")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || !unsigned_bits(zp->dtype) ||
            zp->block[0] != 1 || zp->block[1] != 128)
            return false;
        f->kind = kZero; f->bits = (uint32_t)b;
        return true;
    }
    if (const RadEncPlane* tp = rad_enc_plane(enc, "table")) {
        if (!scale_form(enc, 3, &sc) || sc != kBf16 || tp->kind != RAD_PLANE_TABLE ||
            tp->dtype != RAD_I8 || tp->extent[0] != 1 || tp->extent[1] < 2 ||
            tp->extent[1] > ((int64_t)1 << b))
            return false;
        f->kind = kTable; f->bits = (uint32_t)b;
        *entries = tp->extent[1];
        return true;
    }
    return false;
}

void lfill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 256;
    out->bytes = bytes;
}

/* The selected planes by role. */
struct Planes {
    const RadTensor *codes = nullptr, *aux = nullptr, *scale = nullptr, *scale2 = nullptr,
                    *mad = nullptr, *colf = nullptr;
};

bool planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, Planes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = r4d_enc::role(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR)) o->codes = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR)) o->scale = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR)) o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR)) o->colf = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR) || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR) || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}

enum { LG_W = 1 };

int lm_view(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
            const RadTensor* pl, int n, Form* f, int64_t* entries, Planes* v, long long* rows,
            long long* dim) {
    if (operand != LG_W) return RAD_E_UNSUPPORTED;
    *rows = r4d_pgeti_or(p, n_p, "n_vocab", 0);
    *dim = r4d_pgeti_or(p, n_p, "n_embd", 0);
    if (*rows <= 0 || *dim <= 0 || *dim % 128) return RAD_E_SHAPE;
    if (!classify(enc, "", f, entries) || !lm_built(word(*f))) return RAD_E_DTYPE;
    if (!planes_of(enc, sel, pl, n, v) || !v->codes || !v->scale || !v->aux) return RAD_E_SHAPE;
    if (!r4d_enc::dims(*v->codes, *rows, *dim) || !r4d_enc::dims(*v->scale, *rows, *dim / 128))
        return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

extern "C" int r4d_rad_layout_iqr_logits(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    lfill(out, "r4d.iqr.lm", R4D_DT_IQR_W | word(f), rows, lm_row(f, dim), lm_bytes(f, rows, dim));
    return RAD_OK;
}

extern "C" int r4d_rad_relayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst,
                                           int64_t dst_bytes) {
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    const long long stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    const long long used = cb + 2 * nkb;
    for (long long r = 0; r < rows; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, r4d_enc::row(*v.codes, r), (size_t)cb);
        std::memcpy(row + cb, r4d_enc::row(*v.scale, r), (size_t)(2 * nkb));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > rows * stride) std::memset(d + rows * stride, 0, (size_t)(dst_bytes - rows * stride));
    const int8_t* t = (const int8_t*)v.aux->data;
    for (int64_t i = 0; i < entries; ++i)
        if (t[i] < -127) return RAD_E_FORMAT;
    std::memcpy(d + lm_tab(f, rows, dim), t, (size_t)entries);
    return RAD_OK;
}

extern "C" int r4d_rad_unrelayout_iqr_logits(const RadParam* p, int n_p, int operand,
                                             const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes,
                                             const RadTensor* pl, int n) {
    Form f;
    int64_t entries = 0;
    Planes v;
    long long rows = 0, dim = 0;
    const int rc = lm_view(p, n_p, operand, enc, sel, pl, n, &f, &entries, &v, &rows, &dim);
    if (rc != RAD_OK) return rc;
    if (src_bytes != lm_bytes(f, rows, dim) || !v.codes->data || !v.scale->data || !v.aux->data)
        return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    const long long stride = lm_row(f, dim), cb = dim / 8 * f.bits, nkb = dim / 128;
    for (long long r = 0; r < rows; ++r) {
        std::memcpy((uint8_t*)v.codes->data + r * cb, s + r * stride, (size_t)cb);
        std::memcpy((uint8_t*)v.scale->data + r * nkb * 2, s + r * stride + cb, (size_t)(2 * nkb));
    }
    std::memcpy(v.aux->data, s + lm_tab(f, rows, dim), (size_t)entries);
    return RAD_OK;
}
