# radiance-exl3-oot

Standalone out-of-tree EXL3-V3 (`mad` codebook) plugin monorepo for [Radiance](https://codeberg.org/StillDeadcode/radiance) targeting **Plugin ABI 46** (tested against Radiance `v2.4.1`).

Every plugin builds directly against an installed Radiance SDK prefix (`find_package(radiance 46 REQUIRED)`) with zero Radiance core source mounted. Built `.so` plugins drop straight into a stock Radiance installation's `RADIANCE_HOME`.

## Plugins

| Output `.so` | Category | Role / ABI claim | CMake option |
|---|---|---|---|
| `kernels/exl3i.so` | Kernel | RDNA 4 (`gfx12`) EXL3-V3 dense (`exl3i_dense`), MoE (`moe_exl3_gate_up` / `moe_exl3_down`), activation quantizer (`exl3i_actq`, ABI v6), rerank (`exl3i_rerank`), and embeddings (`embed_exl3i`, `embed_tq`) | `EXL3_BUILD_KERNELS` + `EXL3_BUILD_HIP` |
| `quantizers/exl3quant.so` | Quantizer | `exl3i` importer (`rad_quant_at(0)`), `mad` codebook stamp checks, R16 head order, and model recipes | `EXL3_BUILD_QUANT` |
| `architectures/qwen35_exl3.so` | Architecture | Qwen3.5 / 3.6 / 3.8 dense (`qwen35`, `exl3`) with DFlash / DFlash2 drafters and TP 1/2/4 | `EXL3_BUILD_QWEN35` |
| `architectures/qwen35moe_exl3.so` | Architecture | Qwen3.5 MoE (`qwen35moe`, `exl3`) with expert-parallel EXL3 routed experts, MTP, DFlash / DFlash2, and vision tower | `EXL3_BUILD_QWEN35` |
| `architectures/gemma4_exl3.so` | Architecture | Gemma 4 dense, E2B/E4B, and 26B-A4B MoE (`gemma4`, `exl3`) with vision/audio towers, quantised token/PLE tables, and drafters | `EXL3_BUILD_GEMMA4` |
| `architectures/bailing_exl3.so` | Architecture | Ling-3.0 / LingSante hybrid KDA + MLA + MoE (`bailinghybrid`, `exl3`) with 5-plane AQ, serial MTP, and vision tower | `EXL3_BUILD_BAILING` |

## Repository Layout

- `cmake/`: Shared ABI 46 guard and standalone `dlopen(RTLD_NOW)` claim-test helpers (`Exl3OotHelpers.cmake`).
- `common/exl3import/`: Shared EXL3-V3 wire format, `mad` codebook headers, bit-exact C99 reference decoder (`-ffp-contract=off`), and `exl3i` ABI (`EXL3I_IFACE_VERSION = 6`, `EXL3I_MOE_IFACE_VERSION = 5`).
- `common/exl3_arch/`: Shared C++20 EXL3 architecture helpers (`exl3_dense_op.h`, `exl3_fuse.h`, `rad_block_mlp_exl3.h`, `rad_block_moe_q_exl3.h`).
- `common/tests/`: Standalone host test harness (`rad_test.h`, `arch_fakes.h`, `oot_claim_stubs.cpp`).
- `plugins/`: One directory per plugin (`exl3i`, `exl3quant`, `qwen35_exl3`, `gemma4_exl3`, `bailing_exl3`).
- `tools/`: Standalone recipe checker (`exl3_recipe_check.py`), level stamp helper (`exl3_level_stamp.py`), and end-to-end OOT verification script (`verify_oot.sh`).

## Quick Start

Install Radiance `v2.4.1` (Plugin ABI 46) into `<sdk-prefix>` so CMake finds `radianceConfig.cmake`. No Radiance source tree is required at build time.

### 1. Host-only build and unit tests (no ROCm required)

```bash
cmake -S . -B build-host -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DEXL3_BUILD_HIP=OFF
cmake --build build-host -j
ctest --test-dir build-host -L host --output-on-failure
```

### 2. Full RDNA 4 (`gfx12`) build, install, and drop-in check

```bash
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_PLUGIN_INSTALL_HOME=<radiance-home> \
  -DEXL3_BUILD_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j
ctest --test-dir build-hip -L host --output-on-failure
cmake --install build-hip
```

Verify registration against a stock Radiance binary:

```bash
RADIANCE_HOME=<radiance-home> <sdk-prefix>/bin/rad-info --plugins
```

On a machine with a `gfx12` GPU, run the device selftests:

```bash
ctest --test-dir build-hip -L gpu --output-on-failure
```

### 3. Single-plugin iteration

Disable unused plugins to rebuild only the plugin you are working on:

```bash
cmake -S . -B build-gemma4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF \
  -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_BAILING=OFF \
  -DEXL3_BUILD_GEMMA4=ON
cmake --build build-gemma4 -j
ctest --test-dir build-gemma4 -L host --output-on-failure
```

## CMake Options

| Option | Default | Description |
|---|---|---|
| `EXL3_BUILD_TESTS` | `ON` | Build host unit, `dlopen` claim, and (when HIP is enabled) GPU tests |
| `EXL3_BUILD_HIP` | `ON` | Build `exl3i.so` HIP device kernels when ROCm `gfx12` is available |
| `EXL3_BUILD_KERNELS` | `ON` | Build `plugins/exl3i` (`exl3i.so` and host/GPU kernel tests) |
| `EXL3_BUILD_QUANT` | `ON` | Build `plugins/exl3quant` (`exl3quant.so`) |
| `EXL3_BUILD_QWEN35` | `ON` | Build `plugins/qwen35_exl3` (`qwen35_exl3.so` and `qwen35moe_exl3.so`) |
| `EXL3_BUILD_GEMMA4` | `ON` | Build `plugins/gemma4_exl3` (`gemma4_exl3.so`) |
| `EXL3_BUILD_BAILING` | `ON` | Build `plugins/bailing_exl3` (`bailing_exl3.so`) |
| `EXL3_OOT_GFX12_TARGETS` | auto | Explicit `gfx12` GPU target list (falls back to `RAD_GPU_TARGETS`, then `CMAKE_HIP_ARCHITECTURES`) |
| `EXL3I_ALIGN_PAGE` | `ON` | Align `exl3i` HIP device functions to 4 KiB (`-falign-functions=4096`) |
| `EXL3I_BUILD_ID` | git hash | Override build ID reported by `exl3i.so` in `rad_plugin_info` |
| `RAD_PLUGIN_INSTALL_HOME` | SDK default | Destination `RADIANCE_HOME` directory used by `cmake --install` |

## Verification and Tools

Run the end-to-end out-of-tree gate (full build, host and `dlopen(RTLD_NOW)` claim tests, `cmake --install`, `rad-info --plugins`, `rad-schemas`, and all five isolated per-plugin builds):

```bash
bash tools/verify_oot.sh <sdk-prefix> <work-dir>
```

Check a recipe against an EXL3 level directory and checkpoint:

```bash
python3 -B -I tools/exl3_recipe_check.py --recipe plugins/exl3quant/recipes/<model>.recipe <level-dir> <checkpoint-dir>
```

Write a `mad` codebook `stamp.json` to an EXL3 level directory that does not have one:

```bash
python3 -I tools/exl3_level_stamp.py <level-dir>
```

## Credits and Acknowledgments

This repository builds on the work of the Radiance and EXL3 communities:

- **Deadcode and the Radiance contributors**: Radiance core, Plugin ABI 46, the out-of-tree SDK (`radianceConfig.cmake`, `rad_add_plugin`, `rad-info`, `rad-schemas`), and the stock architecture building blocks (`rad_arch.h`, `rad_linear.h`, `rad_block_moe_q.h`, `rad_block_dflash2.h`, `gemma4_bf16`, `qwen35`, `bailing_hybrid`, `nemotronh`).
- **Turboderp (`exllamav3`, MIT)**: The EXL3 trellis wire format and reference decoding specification transcribed in `common/exl3import/` and `plugins/exl3i/`.
- **Hero422 (`rad-exl3-mix`)**: Foundational `exl3i` RDNA 4 dense kernels (`mad` codebook, A8 two-pass prefill, activation quantizer, `embed_exl3i`, `embed_tq`, `exl3i_rerank`), `exl3quant` base, and `qwen35_exl3` dense plugin (tensor parallelism and multi-instance serving).
- **Dylan Johnston (`radiance-exl3`, Apache-2.0) via Mikael Koskinen (`r9700-exact-serving`, Apache-2.0)**: Foundational EXL3 routed-expert MoE contract, host reference, device kernels (`moe_exl3_gate_up` / `moe_exl3_down`), and `MoeQ` EXL3 wiring.
- **Code000 (`RadianceHy4Flash`)**: Original Hy4-flash architecture and kernel foundation (`hyv4flash`, `libr4d_hy4flash`, Engram, iHC, DFly2) and the initial `qwen35_exl3` plugin skeleton.
- **keptn42**: Out-of-tree ABI 46 monorepo packaging, `exl3i` ABI v6 extensions and kernel optimizations, `gemma4_exl3` (dense, E-series, and 26B-A4B MoE), `bailing_exl3` (Ling-3.0 / LingSante Air VL), `nemotronh_exl3` (Nemotron 3.5 Bolt 74B-A9B and `moe_exl3_up`), `qwen35moe_exl3` fixes and optimizations, and Hy4-flash EXL3-V3 integration.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full third-party attributions.
