/* libr4d_qwen4moe_gpu_test.hip -- RDNA 4 device tests for libr4d_qwen4moe.so.
 *
 * Usage: libr4d_qwen4moe_gpu_test /path/to/libr4d_qwen4moe.so
 *
 * Covers:
 *   1. Plugin ABI open and rad_kernel_chain == 2 contract.
 *   2. qsa_score_bf16_h16 across heads in {9, 12, 16}, n in {32, 64, 128, 192, 256}
 *      (exercising kvec=1, 2, 4 and VPL=1..8), ragged multi-sequence batches,
 *      negative page IDs (-INFINITY), nc < nb clamping, and pitched tensors.
 *   3. Edge heights M in {1, 4, 16, 64, 65, 128}.
 *   4. Chained (chain=1) vs unchained (chain=0) bit-exact device parity.
 *   5. Launch-shim refusal checks for invalid args, shapes, and strides.
 */
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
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

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T) + 64));
    }
    explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
        HIPCHECK(hipMalloc(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T) + 64));
        if (!h.empty()) HIPCHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    std::vector<T> to_host() const {
        std::vector<T> out(count);
        if (count) HIPCHECK(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

RadTensor mk_t(void* data, uint32_t dt, std::initializer_list<int64_t> shp) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)shp.size();
    int i = 0;
    for (int64_t s : shp) t.shape[i++] = s;
    int64_t acc = 1;
    for (int k = (int)t.rank - 1; k >= 0; --k) {
        t.stride[k] = acc;
        acc *= t.shape[k];
    }
    return t;
}

RadTensor mk_t_pitch2(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t s0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[0] = s0;
    t.stride[1] = 1;
    return t;
}

void ref_qsa_score(
    const uint16_t* q, int q_ld,
    const uint16_t* bk, int bk_ld,
    const int32_t* bt, int bt_ld,
    const int32_t* cu, const int32_t* nc,
    float* out, int out_ld,
    int nseq, int heads, int n, int nb)
{
    const float inv = 1.0f / std::sqrt((float)n);
    for (int s = 0; s < nseq; ++s) {
        const int nbs = std::min(nc[s], nb);
        for (int m = cu[s]; m < cu[s + 1]; ++m) {
            for (int b = 0; b < nbs; ++b) {
                const int pg = bt[(size_t)s * bt_ld + b];
                if (pg < 0) {
                    out[(size_t)m * out_ld + b] = -INFINITY;
                    continue;
                }
                const uint16_t* kp = bk + (size_t)pg * bk_ld;
                float sum = 0.0f;
                for (int h = 0; h < heads; ++h) {
                    const uint16_t* qp = q + (size_t)m * q_ld + (size_t)h * n;
                    double dot = 0.0;
                    for (int d = 0; d < n; ++d) dot += (double)bf2f(qp[d]) * (double)bf2f(kp[d]);
                    if (dot > 0.0) sum += (float)dot;
                }
                out[(size_t)m * out_ld + b] = sum * inv;
            }
        }
    }
}

void run_qsa_case(const RadKernelInfo* ki, const char* tag,
                  int heads, int n, int nb, int pages,
                  const std::vector<int>& q_lens, const std::vector<int>& nc_vals,
                  int q_pad, int bk_pad, int bt_pad, int out_pad)
{
    const int nseq = (int)q_lens.size();
    std::vector<int32_t> cu(nseq + 1, 0);
    int M = 0;
    for (int s = 0; s < nseq; ++s) {
        M += q_lens[s];
        cu[s + 1] = M;
    }
    const int q_ld = heads * n + q_pad;
    const int bk_ld = n + bk_pad;
    const int bt_ld = nb + bt_pad;
    const int out_ld = nb + out_pad;

    std::vector<uint16_t> h_q((size_t)M * q_ld, 0);
    for (int m = 0; m < M; ++m)
        for (int i = 0; i < heads * n; ++i)
            h_q[(size_t)m * q_ld + i] = f2bf(rndf(-0.75f, 0.75f));

    std::vector<uint16_t> h_bk((size_t)pages * bk_ld, 0);
    for (int p = 0; p < pages; ++p)
        for (int i = 0; i < n; ++i)
            h_bk[(size_t)p * bk_ld + i] = f2bf(rndf(-0.75f, 0.75f));

    std::vector<int32_t> h_bt((size_t)nseq * bt_ld, -1);
    for (int s = 0; s < nseq; ++s) {
        for (int b = 0; b < nb; ++b) {
            if ((b + s) % 9 == 4) h_bt[(size_t)s * bt_ld + b] = -1;
            else h_bt[(size_t)s * bt_ld + b] = (int32_t)((s * 17 + b * 5 + 3) % pages);
        }
    }
    std::vector<int32_t> h_nc(nc_vals.begin(), nc_vals.end());

    const float sentinel = 12345.0f;
    std::vector<float> ref((size_t)M * out_ld, sentinel);
    ref_qsa_score(h_q.data(), q_ld, h_bk.data(), bk_ld, h_bt.data(), bt_ld,
                  cu.data(), h_nc.data(), ref.data(), out_ld, nseq, heads, n, nb);

    DevBuf<uint16_t> d_q(h_q), d_bk(h_bk);
    DevBuf<int32_t> d_bt(h_bt), d_cu(cu), d_nc(h_nc);
    std::vector<float> init_out((size_t)M * out_ld, sentinel);
    DevBuf<float> d_o0(init_out), d_o1(init_out);

    for (int ch : { 0, 1 }) {
        RadTensor ts[6] = {
            mk_t_pitch2(d_q.ptr, RAD_BF16, M, heads * n, q_ld),
            mk_t_pitch2(d_bk.ptr, RAD_BF16, pages, n, bk_ld),
            mk_t_pitch2(d_bt.ptr, RAD_I32, nseq, nb, bt_ld),
            mk_t(d_cu.ptr, RAD_I32, { nseq + 1 }),
            mk_t(d_nc.ptr, RAD_I32, { nseq }),
            mk_t_pitch2(ch ? d_o1.ptr : d_o0.ptr, RAD_F32, M, nb, out_ld),
        };
        RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("heads", heads),
            RAD_INT("blocks", nb), RAD_INT("seqs", nseq),
            RAD_STR("dtype", "bf16"), RAD_INT("chain", ch),
        };
        RadArgs args{ ts, 6, ps, (int)(sizeof(ps) / sizeof(ps[0])), nullptr, 0 };
        const int rc = ki->launch(&args, nullptr);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "FAIL [%s chain=%d]: launch rc=%d\n", tag, ch, rc);
            ++g_fails;
            return;
        }
    }
    HIPCHECK(hipDeviceSynchronize());

    const auto got0 = d_o0.to_host();
    const auto got1 = d_o1.to_host();

    /* Bit-exact parity between chain=0 and chain=1 across the entire output buffer. */
    const bool chain_exact = (std::memcmp(got0.data(), got1.data(), got0.size() * sizeof(float)) == 0);
    if (!chain_exact) {
        std::fprintf(stderr, "FAIL [%s]: chain=0 != chain=1\n", tag);
        ++g_fails;
    }

    float max_diff = 0.0f;
    int bad = 0;
    for (int s = 0; s < nseq; ++s) {
        const int nbs = std::min(h_nc[s], nb);
        for (int m = cu[s]; m < cu[s + 1]; ++m) {
            for (int b = 0; b < out_ld; ++b) {
                const float g = got0[(size_t)m * out_ld + b];
                const float r = ref[(size_t)m * out_ld + b];
                if (b >= nbs) {
                    if (g != sentinel) ++bad;
                } else if (std::isinf(r)) {
                    if (!(std::isinf(g) && g < 0.0f)) ++bad;
                } else {
                    const float d = std::fabs(g - r);
                    if (d > max_diff) max_diff = d;
                    if (!std::isfinite(g) || d > 2e-3f) ++bad;
                }
            }
        }
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [%s]: %d bad element(s), max_diff=%g\n", tag, bad, max_diff);
        ++g_fails;
    } else {
        std::printf("  ok %-36s M=%3d H=%2d n=%3d nb=%2d max_diff=%.6f chain_exact=%d\n",
                    tag, M, heads, n, nb, max_diff, (int)chain_exact);
    }
}

void test_refusals(const RadKernelInfo* ki) {
    std::printf("[GPU] qsa_score_h16 launch-shim refusals...\n");
    check(ki->launch(nullptr, nullptr) == RAD_E_INVAL, "null RadArgs refused");

    DevBuf<uint16_t> d_q(4 * 16 * 256), d_bk(8 * 256);
    DevBuf<int32_t> d_bt(2 * 8), d_cu(3), d_nc(2);
    DevBuf<float> d_out(4 * 8);

    auto run_bad = [&](int heads, int n, int nb, int nseq, int64_t q_rank_elems) {
        RadTensor ts[6] = {
            mk_t(d_q.ptr, RAD_BF16, { q_rank_elems }),
            mk_t(d_bk.ptr, RAD_BF16, { 8, n }),
            mk_t(d_bt.ptr, RAD_I32, { nseq, nb }),
            mk_t(d_cu.ptr, RAD_I32, { nseq + 1 }),
            mk_t(d_nc.ptr, RAD_I32, { nseq }),
            mk_t(d_out.ptr, RAD_F32, { 4, nb }),
        };
        RadParam ps[] = {
            RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("heads", heads),
            RAD_INT("blocks", nb), RAD_INT("seqs", nseq), RAD_STR("dtype", "bf16"),
        };
        RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
        return ki->launch(&a, nullptr);
    };

    check(run_bad(17, 256, 8, 2, 4 * 17 * 256) == RAD_E_SHAPE, "heads > 16 refused");
    check(run_bad(16, 48, 8, 2, 4 * 16 * 48) == RAD_E_SHAPE, "n not multiple of 32 refused");
    check(run_bad(16, 288, 8, 2, 4 * 16 * 288) == RAD_E_SHAPE, "n > 256 refused");
    check(run_bad(16, 256, 8, 2, 16) == RAD_E_SHAPE, "undersized q refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s /path/to/libr4d_qwen4moe.so\n", argv[0]);
        return 2;
    }

    int ndev = 0;
    HIPCHECK(hipGetDeviceCount(&ndev));
    if (ndev <= 0) {
        std::fprintf(stderr, "No HIP devices visible\n");
        return 2;
    }
    hipDeviceProp_t prop{};
    HIPCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    void* handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", argv[1], dlerror());
        return 2;
    }
    auto kc = reinterpret_cast<int (*)()>(dlsym(handle, "rad_kernel_count"));
    auto ka = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
    auto ch = reinterpret_cast<int (*)(int)>(dlsym(handle, "rad_kernel_chain"));
    auto open_fn = reinterpret_cast<int (*)()>(dlsym(handle, "rad_plugin_open"));
    check(kc && ka && ch && open_fn, "required ABI symbols present");
    if (open_fn) check(open_fn() == RAD_OK, "rad_plugin_open == RAD_OK on gfx12");

    const RadKernelInfo* qsa_h16 = nullptr;
    const int n = kc ? kc() : 0;
    check(n >= 1, "at least one kernel row exported");
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = ka(i);
        if (!k || !k->name) continue;
        check(ch(i) == 2, "rad_kernel_chain == 2");
        if (std::strcmp(k->name, "qsa_score_bf16_h16") == 0) qsa_h16 = k;
    }
    check(qsa_h16 != nullptr, "qsa_score_bf16_h16 resolved");

    if (qsa_h16) {
        std::printf("[GPU] qsa_score_bf16_h16 parity & chain suite...\n");
        run_qsa_case(qsa_h16, "M1_H16_n256_kvec4",      16, 256, 40, 24, { 1 },          { 37 },           0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M4_H9_n32_kvec1",         9,  32, 35, 20, { 1, 3 },       { 12, 35 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M16_H12_n64_kvec2_pad",  12,  64, 48, 32, { 5, 4, 7 },    { 48, 0, 29 },    8, 2, 4, 5);
        run_qsa_case(qsa_h16, "M64_H16_n128_ragged",    16, 128, 64, 48, { 17, 23, 24 }, { 64, 33, 50 },   0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M65_H13_n192_kvec2",     13, 192, 40, 32, { 31, 34 },     { 40, 21 },       0, 0, 0, 0);
        run_qsa_case(qsa_h16, "M128_H16_n256_wide",     16, 256, 72, 64, { 40, 44, 44 }, { 72, 55, 68 },   0, 0, 0, 0);
        test_refusals(qsa_h16);
    }

    dlclose(handle);
    if (g_fails) {
        std::fprintf(stderr, "libr4d_qwen4moe_gpu_test: %d check(s) failed\n", g_fails);
        return 1;
    }
    std::printf("libr4d_qwen4moe_gpu_test: all checks passed\n");
    return 0;
}
