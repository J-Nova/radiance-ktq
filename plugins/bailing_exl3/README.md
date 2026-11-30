# bailing_exl3

Output plugin: `architectures/bailing_exl3.so` (Plugin ABI 46, registers `(bailinghybrid, exl3)`).

Out-of-tree Radiance architecture plugin for Ling-3.0 and LingSante (`bailinghybrid`) EXL3-V3 containers.

## Architecture

- Hybrid trunk: 5 KDA linear-attention layers + 1 dense MLA layer per group (e.g. 42 layers: 35 KDA + 7 MLA).
- First `first_k_dense_replace` layers use dense `MlpEXL3`; remaining layers use expert-parallel `MoeQEXL3` (`moe_exl3_gate_up` / `moe_exl3_down`, SwiGLU limits, BF16 shared expert).
- Packed 5-plane `exl3i_actq` (`q`, `k`, `v`, `forget`, `gate`) on KDA layers under `a8g128`.
- Serial MTP draft head (`BailingMtpExl3`) with R16-safe `lm_head` (single-consumer `eh_proj` skips `Exl3Aq` to keep decode single-launch).
- Optional BF16 vision tower for VL checkpoints when `vision_config.out_hidden_size == hidden_size`.
- Supports multi-instance (`rad_arch_multi_instance == 1`), `shape_probe_ok == 1`, and TP 1/2/4.

## Building

Build from the monorepo root against an installed Radiance ABI 46 SDK prefix:

```bash
cmake -S . -B build-bailing -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF \
  -DEXL3_BUILD_QWEN35=OFF -DEXL3_BUILD_GEMMA4=OFF \
  -DEXL3_BUILD_BAILING=ON
cmake --build build-bailing
ctest --test-dir build-bailing -L host --output-on-failure
```
