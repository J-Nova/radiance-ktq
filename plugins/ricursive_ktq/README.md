# ricursive_ktq -- Ricursive (`RicursiveForCausalLM`) KTQ architecture plugin (ABI 48)

Output plugin: `architectures/ricursive_ktq.so` (Plugin ABI 48).

Serves `RicursiveForCausalLM` (`ricursiveAI/Ripple-65B-Preview`) and its `DFlash2DraftModel` drafter in BF16 and KTQ (`mad`) across TP1, TP2, and TP4:

- Claims `rad_arch_id() == "ricursive"`, `rad_arch_quant() == "ktq"`, `rad_arch_serves_imports() == 0`, and `rad_arch_multi_instance() == 1`.
- Scales `embed_lookup` by `embed_scale` (`1.0` when omitted or non-positive) before seeding `value_residual`.
- Runs 4 PeriNorm RMSNorm weights per layer (`wadd = 0.0`, `eps = 1e-6`), per-head Q/K RMSNorm, `valres_lerp` before `v_proj`, and 4:1 hybrid attention (`sliding_attention` with NeoX RoPE and `RAD_KV_WINDOW` vs `full_attention` NoPE with `RAD_KV_FULL`), fusing Q/K-norm + RoPE/NoPE + KV-store via `qkv_norm_rope_kv_store` and TP2 exact-wire `all_reduce` + post-norm via `ar_rmsnorm` when served.
- Enforces `gate_full_precision = true` on `attn_gate` (`sigmoid_mul` via `KtqAq` or `act_mul` / `sigmoid` + `mul`) and clamps MLP activations via `swiglu_clamped` (`ffn_clamp_threshold = 20.0`) without `KtqAq` `silu_mul` bypass.
- Supports the 5-layer `DFlash2DraftModel` drafter (via shared `common/ktq_arch/rad_block_dflash2_ktq.h`) with 4-tap grouped convolution (`taps = 4`, `group_size = 16`), split drafter KV groups (`kv_draft_win` with `window = 4096` for layers 0..3 and `kv_draft_full` capped at `training_context = 16384` for layer 4 NoPE), optional TP layer replication (`RADIANCE_DF2_REPL=1`), padded-vocab `vocab_real` masking (`op_dpad`), fused context norm+quant (`rmsnorm_quant_fp8` / `rmsnorm_had_quant_i8g`), `qkv_norm_rope_kv_store`, `dflash_conv_had_quant_i8g` / `dflash_conv_add_rmsnorm`, `gemm_nt_q_multi`, BF16/FP8/INT8/KTQ `logit_rerank`, `block_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, and drafter query `embed_scale = 1.0`.
- Declares `rad_arch_chat_format` for `<think>\n` .. `</think>\n` reasoning extraction (`RAD_CHAT_THINK_FROM_PROMPT`).

## Build and test

This configure command builds all default-ON host plugins and tests (including `ricursive_ktq`) and omits the `libr4d_ricursive.so` HIP kernels:

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/radiance-install \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_RICURSIVE=ON
cmake --build build-ricursive -j
ctest --test-dir build-ricursive -R ricursive_ktq --output-on-failure
```

To build only `ricursive_ktq` and its host tests, pass `--target ricursive_ktq ricursive_ktq_test ricursive_ktq_claim_test` to `cmake --build`.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
