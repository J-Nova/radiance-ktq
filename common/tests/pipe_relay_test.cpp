// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42 and contributors

#define RAD_ARCH_NO_EXPORTS 1
#undef NDEBUG

#include "arch_fakes.h"
#include "rad_pipe_relay.h"
#include "rad_test.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

struct EnvGuard {
    std::string key;
    bool        had = false;
    std::string old;
    explicit EnvGuard(const char* k) : key(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old = v;
        }
    }
    ~EnvGuard() {
        if (had) ::setenv(key.c_str(), old.c_str(), 1);
        else ::unsetenv(key.c_str());
    }
    void set(const char* v) { ::setenv(key.c_str(), v, 1); }
    void unset() { ::unsetenv(key.c_str()); }
};

TEST(pipe_stage_parse_unset_and_valid_ss) {
    rad::ktq::PipeStageConfig cfg;
    REQUIRE_OK(rad::ktq::parse_pipe_stage(nullptr, 40, &cfg));
    CHECK(!cfg.pipe_active());
    CHECK(cfg.is_first_stage());
    CHECK(cfg.is_last_stage());
    CHECK(!cfg.used_range_syntax);
    CHECK(cfg.owns_layer(0));
    CHECK(cfg.owns_layer(39));

    REQUIRE_OK(rad::ktq::parse_pipe_stage("", 40, &cfg));
    CHECK(!cfg.pipe_active());

    REQUIRE_OK(rad::ktq::parse_pipe_stage("0/2", 40, &cfg));
    CHECK(cfg.pipe_active());
    CHECK_EQ(cfg.stage, 0);
    CHECK_EQ(cfg.stages, 2);
    CHECK_EQ(cfg.layer_lo, 0);
    CHECK_EQ(cfg.layer_hi, 20);
    CHECK(cfg.is_first_stage());
    CHECK(!cfg.is_last_stage());
    CHECK(!cfg.used_range_syntax);
    CHECK(!cfg.owns_layer(-1));
    CHECK(cfg.owns_layer(0));
    CHECK(cfg.owns_layer(19));
    CHECK(!cfg.owns_layer(20));

    REQUIRE_OK(rad::ktq::parse_pipe_stage("1/2", 40, &cfg));
    CHECK(cfg.pipe_active());
    CHECK_EQ(cfg.stage, 1);
    CHECK_EQ(cfg.stages, 2);
    CHECK_EQ(cfg.layer_lo, 20);
    CHECK_EQ(cfg.layer_hi, 40);
    CHECK(!cfg.is_first_stage());
    CHECK(cfg.is_last_stage());
    CHECK(!cfg.used_range_syntax);
    CHECK(!cfg.owns_layer(19));
    CHECK(cfg.owns_layer(20));
    CHECK(cfg.owns_layer(39));
    CHECK(!cfg.owns_layer(40));

    /* Odd layer count and minimal 2-layer count. */
    REQUIRE_OK(rad::ktq::parse_pipe_stage("0/2", 35, &cfg));
    CHECK_EQ(cfg.layer_lo, 0);
    CHECK_EQ(cfg.layer_hi, 17);
    REQUIRE_OK(rad::ktq::parse_pipe_stage("1/2", 35, &cfg));
    CHECK_EQ(cfg.layer_lo, 17);
    CHECK_EQ(cfg.layer_hi, 35);
    REQUIRE_OK(rad::ktq::parse_pipe_stage("0/2", 2, &cfg));
    CHECK_EQ(cfg.layer_lo, 0);
    CHECK_EQ(cfg.layer_hi, 1);
    REQUIRE_OK(rad::ktq::parse_pipe_stage("1/2", 2, &cfg));
    CHECK_EQ(cfg.layer_lo, 1);
    CHECK_EQ(cfg.layer_hi, 2);
}

TEST(pipe_stage_parse_range_and_errors) {
    rad::ktq::PipeStageConfig cfg;

    REQUIRE_OK(rad::ktq::parse_pipe_stage("0:20", 40, &cfg));
    CHECK(cfg.pipe_active());
    CHECK_EQ(cfg.stage, 0);
    CHECK_EQ(cfg.stages, 2);
    CHECK_EQ(cfg.layer_lo, 0);
    CHECK_EQ(cfg.layer_hi, 20);
    CHECK(cfg.is_first_stage());
    CHECK(!cfg.is_last_stage());
    CHECK(cfg.used_range_syntax);
    CHECK(cfg.owns_layer(0));
    CHECK(cfg.owns_layer(19));
    CHECK(!cfg.owns_layer(20));

    REQUIRE_OK(rad::ktq::parse_pipe_stage("15:40", 40, &cfg));
    CHECK(cfg.pipe_active());
    CHECK_EQ(cfg.stage, 1);
    CHECK_EQ(cfg.stages, 2);
    CHECK_EQ(cfg.layer_lo, 15);
    CHECK_EQ(cfg.layer_hi, 40);
    CHECK(!cfg.is_first_stage());
    CHECK(cfg.is_last_stage());
    CHECK(cfg.used_range_syntax);
    CHECK(!cfg.owns_layer(14));
    CHECK(cfg.owns_layer(15));
    CHECK(cfg.owns_layer(39));

    /* Unsupported multi-stage or interior middle slices. */
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/3", 40, &cfg), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad::ktq::parse_pipe_stage("1/3", 40, &cfg), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad::ktq::parse_pipe_stage("2/3", 40, &cfg), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad::ktq::parse_pipe_stage("1/4", 40, &cfg), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad::ktq::parse_pipe_stage("5:15", 40, &cfg), RAD_E_UNSUPPORTED);
    CHECK_EQ(rad::ktq::parse_pipe_stage("1:39", 40, &cfg), RAD_E_UNSUPPORTED);

    /* Malformed or out-of-range specs. */
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/2", 40, nullptr), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("-1/2", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("2/2", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/1", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/0", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("3/3", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/2", 1, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0:40", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("10:5", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("-1:5", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0:41", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("5:5", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("abc", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/2x", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0:10x", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage(" 0/2", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0/2 ", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("/", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage(":", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage("0:", 40, &cfg), RAD_E_INVAL);
    CHECK_EQ(rad::ktq::parse_pipe_stage(":10", 40, &cfg), RAD_E_INVAL);
}

TEST(pipe_pack_layout_offsets_and_bytes) {
    rad::ktq::PipePackLayout single{};
    single.stream_cols = 8192;
    single.tap_cols = 2048;
    single.n_stage0_taps = 0;
    single.elem_bytes = 2;
    CHECK_EQ(single.total_cols(), 8192);
    CHECK_EQ(single.row_bytes(), 16384);
    CHECK_EQ(single.stream_offset_bytes(), 0);

    rad::ktq::PipePackLayout packed{};
    packed.stream_cols = 2048;
    packed.tap_cols = 2048;
    packed.n_stage0_taps = 3;
    packed.elem_bytes = 2;
    CHECK_EQ(packed.total_cols(), 8192);
    CHECK_EQ(packed.row_bytes(), 16384);
    CHECK_EQ(packed.stream_offset_bytes(), 0);
    CHECK_EQ(packed.tap_col_offset(0), 2048);
    CHECK_EQ(packed.tap_col_offset(1), 4096);
    CHECK_EQ(packed.tap_col_offset(2), 6144);
    CHECK_EQ(packed.tap_offset_bytes(0), 4096);
    CHECK_EQ(packed.tap_offset_bytes(1), 8192);
    CHECK_EQ(packed.tap_offset_bytes(2), 12288);
}

TEST(pipe_relay_open_and_layout_mismatch) {
    CHECK_EQ(rad::ktq::PipeRelay::kMagic, 0x524144504950454ull);
    CHECK_EQ(rad::ktq::PipeRelay::kReaders, 2);
    CHECK_EQ(rad::ktq::PipeRelay::kSlotHead, 256);
    CHECK_EQ(rad::ktq::PipeRelay::kMaxRing, 16);
    CHECK_EQ(sizeof(rad::ktq::PipeRelay::Header), (size_t)48);
    CHECK(sizeof(rad::ktq::PipeRelay::Slot) <= (size_t)rad::ktq::PipeRelay::kSlotHead);

    const std::string path = radtest::tmp_path("relay_layout.bin");
    ::unlink(path.c_str());

    rad::ktq::PipeRelay r0;
    CHECK_EQ(r0.open("", 0, 0, 64, 8, 4), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 2, 0, 64, 8, 4), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 0, -1, 64, 8, 4), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 0, 0, 0, 8, 4), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 0, 0, 64, 0, 4), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 0, 0, 64, 8, 1), RAD_E_INVAL);
    CHECK_EQ(r0.open(path.c_str(), 0, 0, 64, 8, 17), RAD_E_INVAL);

    REQUIRE_OK(r0.open(path.c_str(), 0, 0, 64, 8, 4));
    CHECK(r0.base != nullptr);
    CHECK(r0.h != nullptr);
    CHECK_EQ(r0.h->magic, rad::ktq::PipeRelay::kMagic);
    CHECK_EQ(r0.h->ring, 4ULL);
    CHECK_EQ(r0.h->rowb, 64ULL);
    CHECK_EQ(r0.h->max_rows, 8ULL);
    CHECK_EQ(r0.h->readers, 2ULL);

    /* Matching consumer open succeeds. */
    rad::ktq::PipeRelay r1;
    REQUIRE_OK(r1.open(path.c_str(), 1, 0, 64, 8, 4));
    CHECK(r1.base != nullptr);

    /* Mismatched ring / rowb / max_rows fail cleanly without clobbering base. */
    rad::ktq::PipeRelay bad_ring;
    CHECK(bad_ring.open(path.c_str(), 1, 0, 64, 8, 6) < 0);
    CHECK(bad_ring.base == nullptr);
    CHECK(std::strlen(bad_ring.why) > 0);

    rad::ktq::PipeRelay bad_rowb;
    CHECK(bad_rowb.open(path.c_str(), 1, 0, 128, 8, 4) < 0);
    CHECK(bad_rowb.base == nullptr);

    rad::ktq::PipeRelay bad_rows;
    CHECK(bad_rows.open(path.c_str(), 1, 0, 64, 16, 4) < 0);
    CHECK(bad_rows.base == nullptr);

    r1.close();
    r0.close();
    ::unlink(path.c_str());
}

TEST(pipe_relay_staged_round_trip_and_wraparound) {
    EnvGuard g_sync("RADIANCE_PIPE_SYNC");
    g_sync.unset();

    const std::string path = radtest::tmp_path("relay_staged.bin");
    ::unlink(path.c_str());

    const int64_t rowb = 64;
    const int64_t max_rows = 8;
    const int ring = 4;

    RadBuilder fb;
    RadBufDecl bd{};
    bd.dtype = RAD_BF16;
    bd.rank = 2;
    bd.kind = RAD_BUF_TRANSIENT;
    bd.domain = RAD_DOMAIN_DEVICE;
    bd.shape[0] = max_rows;
    bd.shape[1] = 32;
    const rad_buf src_buf = rad_decl_buffer(&fb, "src_h", &bd);
    const rad_buf dst_buf = rad_decl_buffer(&fb, "dst_h", &bd);
    REQUIRE_EQ(src_buf, (rad_buf)1);
    REQUIRE_EQ(dst_buf, (rad_buf)2);

    rad::ktq::PipeRelay prod, con;
    REQUIRE_OK(prod.open(path.c_str(), 0, 0, rowb, max_rows, ring));
    REQUIRE_OK(con.open(path.c_str(), 1, 0, rowb, max_rows, ring));

    RadCtx c_prod{};
    c_prod.b = &fb;
    c_prod.rank = 0;
    c_prod.world = 1;

    RadCtx c_con{};
    c_con.b = &fb;
    c_con.rank = 0;
    c_con.world = 1;
    c_con.capture_copies = true;

    CHECK(rad::ktq::pipe_staged_ready(prod, 0, 0));
    CHECK(prod.helper.joinable());

    struct JoinGuard {
        std::thread& t;
        ~JoinGuard() { if (t.joinable()) t.join(); }
    };

    /* Exercise 6 pieces (> ring=4) concurrently across producer and consumer threads so
     * k >= ring slot release on consumer unblocks producer slot reuse, matching real PP2. */
    std::thread prod_thr([&] {
        for (int p = 0; p < 6; ++p) {
            const int64_t rows = 2 + (p % 3);
            const uint8_t tag = (uint8_t)(0x20 + p);
            if (p >= ring) {
                const uint64_t need = (uint64_t)(p - ring + 1);
                CHECK(rad::ktq::pipe_wait_bounded(
                    [&] { return prod.freed.load(std::memory_order_acquire) >= need; },
                    "producer pinned slot freed", need - 1));
            }
            std::memset(prod.pin_slot((uint64_t)p), tag, (size_t)rows * (size_t)rowb);
            CHECK(rad::ktq::pipe_produce(&c_prod, prod, 0, 0, src_buf, rows));
        }
    });
    JoinGuard jg_prod{prod_thr};

    for (int p = 0; p < 6; ++p) {
        const int64_t rows = 2 + (p % 3);
        const uint8_t tag = (uint8_t)(0x20 + p);
        CHECK(rad::ktq::pipe_consume(&c_con, con, 1, 0, dst_buf, rows));
        CHECK(c_con.step_fail.empty());
        CHECK_EQ(c_con.copy_data.size(), (size_t)(p + 1));
        if (c_con.copy_data.size() == (size_t)(p + 1)) {
            CHECK_EQ(c_con.copy_data.back().buf, dst_buf);
            CHECK_EQ(c_con.copy_data.back().data.size(), (size_t)rows * (size_t)rowb);
            CHECK_EQ(c_con.copy_data.back().data[0], tag);
            CHECK_EQ(c_con.copy_data.back().data.back(), tag);
        }
    }

    prod_thr.join();
    CHECK(c_prod.step_fail.empty());
    CHECK_EQ(c_con.copies.size(), (size_t)6);
    CHECK_EQ(prod.pieces, 6ULL);
    CHECK_EQ(con.pieces, 6ULL);

    /* Row mismatch fails cleanly via rad_step_fail. */
    std::thread mismatch_thr([&] {
        CHECK(rad::ktq::pipe_produce(&c_prod, prod, 0, 0, src_buf, 3));
    });
    CHECK(!rad::ktq::pipe_consume(&c_con, con, 1, 0, dst_buf, 4));
    mismatch_thr.join();
    CHECK(!c_con.step_fail.empty());

    /* Oversized step fails cleanly on producer. */
    CHECK(!rad::ktq::pipe_produce(&c_prod, prod, 0, 0, src_buf, max_rows + 1));
    CHECK(!c_prod.step_fail.empty());

    con.close();
    prod.close();
    CHECK(!prod.helper.joinable());
    CHECK(prod.base == nullptr);
    CHECK(prod.pin == nullptr);
    ::unlink(path.c_str());
}

TEST(pipe_relay_sync_tp2_round_trip) {
    EnvGuard g_sync("RADIANCE_PIPE_SYNC");
    g_sync.set("1");

    const std::string path = radtest::tmp_path("relay_sync_tp2.bin");
    ::unlink(path.c_str());

    const int64_t rowb = 32;
    const int64_t max_rows = 4;
    const int ring = 4;

    RadBuilder fb;
    RadBufDecl bd{};
    bd.dtype = RAD_BF16;
    bd.rank = 2;
    bd.kind = RAD_BUF_TRANSIENT;
    bd.domain = RAD_DOMAIN_DEVICE;
    bd.shape[0] = max_rows;
    bd.shape[1] = 16;
    const rad_buf src_buf = rad_decl_buffer(&fb, "src_sync", &bd);
    const rad_buf dst_buf = rad_decl_buffer(&fb, "dst_sync", &bd);

    rad::ktq::PipeRelay prod0, prod1, con0, con1;
    REQUIRE_OK(prod0.open(path.c_str(), 0, 0, rowb, max_rows, ring));
    REQUIRE_OK(prod1.open(path.c_str(), 0, 1, rowb, max_rows, ring));
    REQUIRE_OK(con0.open(path.c_str(), 1, 0, rowb, max_rows, ring));
    REQUIRE_OK(con1.open(path.c_str(), 1, 1, rowb, max_rows, ring));

    RadCtx cp0{}; cp0.b = &fb; cp0.rank = 0; cp0.world = 2;
    RadCtx cp1{}; cp1.b = &fb; cp1.rank = 1; cp1.world = 2;
    RadCtx cc0{}; cc0.b = &fb; cc0.rank = 0; cc0.world = 2;
    RadCtx cc1{}; cc1.b = &fb; cc1.rank = 1; cc1.world = 2;
    cc0.capture_copies = true;
    cc1.capture_copies = true;

    for (int p = 0; p < 6; ++p) {
        const int64_t rows = 1 + (p % 4);
        CHECK(rad::ktq::pipe_produce(&cp0, prod0, 0, 0, src_buf, rows));
        CHECK(rad::ktq::pipe_produce(&cp1, prod1, 0, 1, src_buf, rows));
        CHECK(!prod0.helper.joinable());
        CHECK(!prod1.helper.joinable());

        /* Write known bytes to shared slot before consumer reads. */
        const uint8_t pat = (uint8_t)(0x70 + p);
        std::memset(prod0.data((uint64_t)p), pat, (size_t)rows * (size_t)rowb);

        CHECK(rad::ktq::pipe_consume(&cc0, con0, 1, 0, dst_buf, rows));
        CHECK(rad::ktq::pipe_consume(&cc1, con1, 1, 1, dst_buf, rows));
        CHECK_EQ(__atomic_load_n(&prod0.slot((uint64_t)p)->done[0], __ATOMIC_ACQUIRE),
                 (uint64_t)(p + 1));
        CHECK_EQ(__atomic_load_n(&prod0.slot((uint64_t)p)->done[1], __ATOMIC_ACQUIRE),
                 (uint64_t)(p + 1));
        CHECK_EQ(cc0.copy_data.back().data[0], pat);
        CHECK_EQ(cc1.copy_data.back().data[0], pat);
    }

    con1.close();
    con0.close();
    prod1.close();
    prod0.close();
    ::unlink(path.c_str());
}

TEST(pipe_relay_env_unset_and_shape_probe_noop) {
    EnvGuard g_stage("RADIANCE_PIPE_STAGE");
    EnvGuard g_shm("RADIANCE_PIPE_SHM");
    EnvGuard g_ring("RADIANCE_PIPE_RING");

    const std::string unused_path = radtest::tmp_path("should_not_exist.bin");
    ::unlink(unused_path.c_str());
    g_shm.set(unused_path.c_str());
    g_stage.unset();
    g_ring.unset();

    rad::ktq::PipeStageConfig cfg;
    REQUIRE_OK(rad::ktq::pipe_stage_from_env(40, &cfg));
    CHECK(!cfg.pipe_active());

    RadBuildCtx ctx = rad_fake::build_ctx(0, 2);
    rad::ktq::PipeRelay* relay = nullptr;
    REQUIRE_OK(rad::ktq::pipe_open_if_live(cfg, &ctx, 0, 4096, &relay));
    CHECK(relay == nullptr);
    CHECK(::access(unused_path.c_str(), F_OK) != 0);

    /* Even when RADIANCE_PIPE_STAGE is active, shape_probe != 0 must not touch shm. */
    g_stage.set("0/2");
    REQUIRE_OK(rad::ktq::pipe_stage_from_env(40, &cfg));
    CHECK(cfg.pipe_active());
    ctx.shape_probe = 1;
    REQUIRE_OK(rad::ktq::pipe_open_if_live(cfg, &ctx, 0, 4096, &relay));
    CHECK(relay == nullptr);
    CHECK(::access(unused_path.c_str(), F_OK) != 0);

    /* RADIANCE_PIPE_RING validation. */
    int ring = 0;
    REQUIRE_OK(rad::ktq::pipe_ring_from_env(&ring));
    CHECK_EQ(ring, 4);
    g_ring.set("8");
    REQUIRE_OK(rad::ktq::pipe_ring_from_env(&ring));
    CHECK_EQ(ring, 8);
    g_ring.set("1");
    CHECK_EQ(rad::ktq::pipe_ring_from_env(&ring), RAD_E_INVAL);
    g_ring.set("17");
    CHECK_EQ(rad::ktq::pipe_ring_from_env(&ring), RAD_E_INVAL);
    g_ring.set("abc");
    CHECK_EQ(rad::ktq::pipe_ring_from_env(&ring), RAD_E_INVAL);

    /* Bounded wait respects short timeouts cleanly. */
    const std::string msg = stderr_of([&] {
        CHECK(!rad::ktq::pipe_wait_bounded([] { return false; }, "test-timeout", 7,
                                           std::chrono::milliseconds(5)));
    });
    CHECK(has(msg, "test-timeout"));
}

}  // namespace

RAD_TEST_MAIN()
