/* exl3i_slot_test.cpp -- host unit test for Exl3iSlotTable keying and rad_plugin_freed recycling. */
#include "exl3i_slot_table.h"
#include <cstdio>
#include <cstdint>
#include <set>
#include <vector>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void test_key_isolation_and_recycling() {
    Exl3iSlotTable<64, 2048, 1024> tab;
    std::vector<unsigned> pool(64 * 16, 0u);
    auto get_base = [&]() -> unsigned* { return pool.data(); };

    void* s0 = reinterpret_cast<void*>(0x1000);
    void* s1 = reinterpret_cast<void*>(0x2000);
    const void* y0 = reinterpret_cast<const void*>(0x100000);
    const void* y1 = reinterpret_cast<const void*>(0x104000);

    /* Same stream, distinct outputs must receive distinct counter blocks (a8d concurrency fix). */
    unsigned* p0 = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* p1 = tab.lookup_or_alloc(0, s0, y1, 16, get_base);
    unsigned* p0_again = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* p0_s1 = tab.lookup_or_alloc(0, s1, y0, 16, get_base);
    check(p0 != nullptr && p1 != nullptr && p0 != p1, "distinct outputs on one stream get distinct slots");
    check(p0_again == p0, "same (dev, stream, output) reuses slot");
    check(p0_s1 != nullptr && p0_s1 != p0, "distinct streams get distinct slots");

    /* Unrelated freed range keeps live entries intact. */
    tab.freed(reinterpret_cast<const void*>(0x900000), 4096);
    check(tab.lookup_or_alloc(0, s0, y0, 16, get_base) == p0, "unrelated freed keeps entry");

    /* Free y0 only; y1 remains live and y0's slot is recycled on next allocation. */
    tab.freed(y0, 4096);
    check(tab.lookup_or_alloc(0, s0, y1, 16, get_base) == p1, "other output survives selective freed");
    tab.freed(y1, 4096);

    /* Fill all 64 slots on device 0, confirm 65th fails, then free and recycle across 4 rounds (256 pointers). */
    for (int round = 0; round < 4; ++round) {
        const uintptr_t arena = 0x20000000ull + (uintptr_t)round * 0x1000000ull;
        std::set<unsigned*> seen;
        for (int i = 0; i < 64; ++i) {
            const void* key = reinterpret_cast<const void*>(arena + (uintptr_t)i * 4096u);
            unsigned* p = tab.lookup_or_alloc(0, s0, key, 16, get_base);
            check(p != nullptr, "slot alloc within 64 succeeds");
            seen.insert(p);
        }
        check(seen.size() == 64, "all 64 slots are distinct");
        const void* extra = reinterpret_cast<const void*>(arena + 64u * 4096u);
        check(tab.lookup_or_alloc(0, s0, extra, 16, get_base) == nullptr, "65th slot on full device returns null");
        tab.freed(reinterpret_cast<const void*>(arena), 64 * 4096);
    }

    /* Separate devices have independent 64-slot budgets. */
    unsigned* d0 = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* d1 = tab.lookup_or_alloc(1, s0, y0, 16, get_base);
    check(d0 != nullptr && d1 != nullptr, "independent devices allocate cleanly");
}

}  /* namespace */

int main() {
    test_key_isolation_and_recycling();
    std::fprintf(stderr, "%s: %d failure(s)\n", FAILS ? "FAIL" : "ok", FAILS);
    return FAILS ? 1 : 0;
}
