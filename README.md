# radiance-exl3-oot

Standalone out-of-tree EXL3-V3 plugin monorepo for Radiance (Plugin ABI 46, tested against Radiance v2.4.1).

## Layout

- `common/exl3import/`: Shared EXL3-V3 wire format, `mad` codebook headers, C99 reference decoder, and `exl3i` ABI (`EXL3I_IFACE_VERSION = 6`).
- `common/exl3_arch/`: Deduplicated C++20 EXL3 architecture helpers (`exl3_dense_op.h`, `exl3_fuse.h`, `rad_block_mlp_exl3.h`, `rad_block_moe_q_exl3.h`).
- `common/tests/`: Standalone test harness (`rad_test.h`, `arch_fakes.h`, `oot_claim_stubs.cpp`).
- `plugins/exl3i/`: RDNA 4 (`gfx1201`) HIP kernel plugin for dense, MoE, activation-quantization (`exl3i_actq`), embedding gather (`embed_exl3i`), and rerank (`exl3i_rerank`).
- `plugins/exl3quant/`: Offline EXL3-V3 quantizer and importer plugin (`exl3quant.so`) plus model recipes.
- `plugins/qwen35_exl3/`: Architecture plugins for Qwen3.5 / 3.6 / 3.8 dense (`qwen35_exl3.so`) and MoE (`qwen35moe_exl3.so`), including MTP, DFlash, and DFlash2 drafters.
- `plugins/gemma4_exl3/`: Architecture plugin for Gemma 4 dense, E-series, and 26B-A4B MoE (`gemma4_exl3.so`), including multimodal towers and drafters.
- `plugins/bailing_exl3/`: Architecture plugin for Ling-3.0 / LingSante hybrid KDA + MLA + MoE (`bailing_exl3.so`), including MTP and vision tower.
- `tools/`: Standalone recipe checker (`exl3_recipe_check.py`), level stamp helper (`exl3_level_stamp.py`), and out-of-tree verification script (`verify_oot.sh`).

## Building

Install Radiance (ABI 46) into `<sdk-prefix>` so `find_package(radiance 46 REQUIRED)` finds `radianceConfig.cmake`. No Radiance source tree is required at build time.

```bash
# Host-only build and unit tests (no ROCm required)
cmake -B build-host -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DEXL3_BUILD_HIP=OFF
cmake --build build-host
ctest --test-dir build-host --output-on-failure

# Full build including gfx1201 HIP kernels
cmake -B build-hip -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DEXL3_BUILD_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip
ctest --test-dir build-hip --output-on-failure
```

## Verification

Run the end-to-end out-of-tree check (monorepo build, host and `dlopen(RTLD_NOW)` claim tests, `rad-info --plugins`, `rad-schemas`, and isolated per-plugin builds):

```bash
bash tools/verify_oot.sh <sdk-prefix> <work-dir>
```

Check a recipe against an EXL3 level directory and checkpoint:

```bash
python3 tools/exl3_recipe_check.py --recipe plugins/exl3quant/recipes/<model>.recipe <level-dir> <checkpoint-dir>
```
