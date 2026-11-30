# radiance-exl3-oot

Standalone out-of-tree EXL3-V3 plugins for Radiance (plugin ABI 46, tested against Radiance v2.4.1).

## Layout

- `common/exl3import/`: shared EXL3-V3 wire format, op schemas, and bit-exact C99 decoder (`-ffp-contract=off`).
- `common/exl3_arch/`: shared architecture helpers (`exl3_dense_op.h`, `exl3_fuse.h`, `rad_block_mlp_exl3.h`, `rad_block_moe_q_exl3.h`) under `namespace rad::exl3`.
- `common/tests/`: standalone OOT host test harness (`rad_test.h`, `arch_fakes.h`, `oot_claim_stubs.cpp`).
- `plugins/exl3i/`: `kernels/exl3i.so` (gfx12 dense, A8 two-pass, ActQ, MoE, rerank, and token-embedding gathers).
- `plugins/exl3quant/`: `quantizers/exl3quant.so` (EXL3-V3 level importer and reference decoder) and model recipes.
- `plugins/qwen35_exl3/`: `architectures/qwen35_exl3.so` and `architectures/qwen35moe_exl3.so`.
- `plugins/gemma4_exl3/`: `architectures/gemma4_exl3.so`.
- `plugins/bailing_exl3/`: `architectures/bailing_exl3.so`.
- `tools/`: recipe and stamp utilities plus `verify_oot.sh`.

## Build and test

Build against an installed Radiance ABI 46 prefix:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/radiance-prefix \
  -DRAD_PLUGIN_INSTALL_HOME=/path/to/radiance-home
cmake --build build -j
ctest --test-dir build -L host --output-on-failure
```

To build a single plugin, toggle `-DEXL3_BUILD_<NAME>=ON|OFF` (`KERNELS`, `QUANT`, `QWEN35`, `GEMMA4`, `BAILING`).
