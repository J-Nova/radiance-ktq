/* r4d_hsimd.h -- CPU feature level detection for libr4d_hy4flash host paths.
 */
#pragma once

namespace r4d_hsimd {

enum Level { kScalar = 0, kSse4 = 1, kAvx = 2, kAvx2 = 3, kAvx512 = 4, kLevels = 5 };

/* The highest level this CPU and OS can execute, computed once. */
int         detect_level();
/* The level in use (detect_level() unless forced). */
int         level();
const char* level_name(int lvl);
/* Forces a level, clamped to detect_level(); for tests only. Returns the level now in use. */
int         force_level(int lvl);

}  // namespace r4d_hsimd
