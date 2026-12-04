/* r4d_hsimd.cpp -- CPU detection for r4d_hsimd.h.
 */
#include "r4d_hsimd.h"

#include <atomic>

#if defined(__x86_64__)
#define R4D_HSIMD_X86 1
#endif

namespace r4d_hsimd {
namespace {

/* The live level, read on every call (a relaxed load) so force_level takes effect between calls. */
std::atomic<int> g_level{ -1 };

}  // namespace

int detect_level() {
    static const int lvl = [] {
#ifdef R4D_HSIMD_X86
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx2"))
            return (int)kAvx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
            __builtin_cpu_supports("f16c"))
            return (int)kAvx2;
        if (__builtin_cpu_supports("avx")) return (int)kAvx;
        if (__builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("sse4.1") &&
            __builtin_cpu_supports("popcnt"))
            return (int)kSse4;
#endif
        return (int)kScalar;
    }();
    return lvl;
}

int level() {
    const int l = g_level.load(std::memory_order_relaxed);
    return l < 0 ? detect_level() : l;
}

const char* level_name(int lvl) {
    switch (lvl) {
        case kScalar: return "scalar";
        case kSse4:   return "sse4";
        case kAvx:    return "avx";
        case kAvx2:   return "avx2";
        case kAvx512: return "avx512";
        default:      return "?";
    }
}

int force_level(int lvl) {
    const int top = detect_level();
    if (lvl > top) lvl = top;
    if (lvl < 0) lvl = 0;
    g_level.store(lvl, std::memory_order_relaxed);
    return lvl;
}

}  // namespace r4d_hsimd
