// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* heph_moe_bank_test.cpp -- host unit test verifying HephMoeBank splits mixed-rate runs
 * into one launch per rate run so single-rate ktqi_heph decode kernels serve every run. */
#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "heph_moe_bank.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static int64_t op_param_i(const rad_fake::RecOp& o, const char* key, int64_t dflt = -999999) {
    for (const auto& p : o.p)
        if (p.key == key) return p.ival;
    return dflt;
}

static int check_case(int n_exp, const std::vector<rad::ktq::HephMoeBank::Run>& runs, size_t want_launches) {
    RadBuilder b{};
    rad::arch::Names nm{};
    rad::ktq::HephMoeBank bank{};
    rad::ktq::HephMoeBank::Shape s{};
    s.n = n_exp;
    s.top_k = 2;
    s.rows = 128;
    s.D = 768;
    s.F = 2048;
    s.F_full = 2048;
    s.F_at = 0;
    s.limit = 16.0;
    s.round = 1;

    for (const auto& r : runs) {
        RadEncoding u{}, d{};
        assert(heph_encoding_make(r.r4[0], r.r4[0] == HEPH_RAW ? 1 : 4, s.F, s.D, &u) == RAD_OK);
        assert(heph_encoding_make(r.r4[1], r.r4[1] == HEPH_RAW ? 1 : 2, s.D, s.F, &d) == RAD_OK);
        for (int64_t j = r.base; j < r.base + r.len; ++j) {
            b.encs.push_back({ nm.f("blk.0.ffn_up_exps.%lld.weight", (long long)j), u });
            b.encs.push_back({ nm.f("blk.0.ffn_down_exps.%lld.weight", (long long)j), d });
        }
    }

    std::vector<rad_weight> lu, ld, eu, ed;
    std::vector<rad_weight>* const labels[2] = { &lu, &ld };
    std::vector<rad_weight>* const exps[2] = { &eu, &ed };
    const rad_buf in_x = rad::arch::decl_b(&b, "in_x", RAD_BF16, { s.rows, s.D }, RAD_BUF_PERSIST);
    const rad_buf in[2] = {
        rad::arch::decl_b(&b, "in_a", RAD_F8E4M3, { s.rows, s.D }, RAD_BUF_PERSIST),
        rad::arch::decl_b(&b, "in_s", RAD_F32, { s.rows, s.D / 32 }, RAD_BUF_PERSIST),
    };
    const rad_buf mid[2] = {
        rad::arch::decl_b(&b, "mid_q", RAD_F8E4M3, { s.rows * s.top_k, s.F }, RAD_BUF_PERSIST),
        rad::arch::decl_b(&b, "mid_s", RAD_F32, { s.rows * s.top_k, s.F / 32 }, RAD_BUF_PERSIST),
    };
    const rad_buf sorted = rad::arch::decl_b(&b, "sorted", RAD_I32, { s.rows * s.top_k }, RAD_BUF_PERSIST);
    const rad_buf eoff = rad::arch::decl_b(&b, "eoff", RAD_I32, { s.n + 1 }, RAD_BUF_PERSIST);
    const rad_buf out = rad::arch::decl_b(&b, "out", RAD_BF16, { s.rows * s.top_k, s.D }, RAD_BUF_PERSIST);

    const int rc = bank.declare(&b, nm, 0, s, runs, [](int64_t j) { return j; },
                                labels, exps, in_x, in, mid, sorted, eoff, out);
    assert(rc == RAD_OK);
    assert(bank.launches.size() == want_launches);

    static const char* const kR4[HEPH_TABLES] = { "r4", "r4_1", "r4_2", "r4_3", "r4_4", "r4_5", "r4_6", "r4_7" };
    for (size_t i = 0; i < bank.launches.size(); ++i) {
        const auto& l = bank.launches[i];
        assert(l.base == runs[i].base && l.len == runs[i].len);
        for (int p = 0; p < 2; ++p) {
            const auto* op = b.op_of(l.op[p]);
            assert(op != nullptr);
            for (int t = 0; t < HEPH_TABLES; ++t) {
                assert(op_param_i(*op, kR4[t]) == runs[i].r4[p]);
            }
        }
    }
    return 0;
}

int main() {
    /* Single rate run stays one launch. */
    check_case(16, { { 0, 16, { 12, 12 }, { 4, 2 } } }, 1);
    /* Two runs that divide evenly into HEPH_TABLES (8 + 8 out of 16) must still split into 2 launches. */
    check_case(16, { { 0, 8, { 15, 13 }, { 4, 2 } }, { 8, 8, { 9, 8 }, { 4, 2 } } }, 2);
    /* Three mixed-rate runs (including even multiples of n / HEPH_TABLES) split into 3 launches. */
    check_case(64, {
        { 0, 16, { 11, 12 }, { 4, 2 } },
        { 16, 24, { 12, 13 }, { 4, 2 } },
        { 40, 24, { 14, 14 }, { 4, 2 } },
    }, 3);
    std::printf("PASS: heph_moe_bank multi-run launch splitting OK\n");
    return 0;
}
