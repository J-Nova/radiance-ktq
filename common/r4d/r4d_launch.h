// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Code000
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from Code000-211/RadianceHy4Flash and StillDeadcode/radiance (v2.9.0), modified for KTQ.
/* r4d_launch.h -- kernel-launch and dynamic LDS macros for libr4d HIP units.
 *
 * R4D_KNAME wraps a template kernel name containing commas. A build expands R4D_KLAUNCH to a
 * triple-chevron launch on the engine's stream, and R4D_DYN_LDS to extern __shared__. */
#ifndef R4D_LAUNCH_H
#define R4D_LAUNCH_H
#define R4D_KNAME(...) __VA_ARGS__
#ifndef R4D_KLAUNCH
#define R4D_KLAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif
#ifndef R4D_DYN_LDS
#define R4D_DYN_LDS(type, name) extern __shared__ type name[]
#endif
#endif
