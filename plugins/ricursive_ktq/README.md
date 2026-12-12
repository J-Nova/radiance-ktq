# ricursive_ktq

Output plugin: `architectures/ricursive_ktq.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

KTQ architecture plugin (`mad` codebook) for `RicursiveForCausalLM` (`ricursiveAI/Ripple-65B-Preview`, Tier 4 WIP -> Tier 3) and its 5-layer `DFlash2DraftModel` drafter across TP1, TP2, and TP4. Registers `("ricursive", "ktq")` and legacy `("ricursive", "exl3")`.

## Architecture

- **Engine contracts:** `RAD_ARCH_MULTI_INSTANCE`, `rad_arch_serves_imports == 0`, `shape_probe_ok = 1`, `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1`, and `bf16` / `i8` KV caches.
- **Embeddings and residual stream:** Scales `embed_lookup` by `embed_scale` (`1.0` when omitted or non-positive) before seeding `value_residual`.
- **Hybrid 80-layer attention trunk (4:1 sliding / full):**
  - Runs 4 PeriNorm RMSNorm weights per layer (`wadd = 0.0`, `eps = 1e-6`), per-head Q/K RMSNorm, and `valres_lerp` before `v_proj`.
  - Interleaves `sliding_attention` (NeoX RoPE, `RAD_KV_WINDOW`) with `full_attention` (NoPE, `RAD_KV_FULL`), fusing Q/K-norm + RoPE/NoPE + KV-store via `qkv_norm_rope_kv_store` and TP2 exact-wire `all_reduce` + post-norm via `ar_rmsnorm`.
  - Keeps `attn_gate` at full precision (`gate_full_precision = true`, `sigmoid_mul` via `KtqAq` or `act_mul`) and clamps MLP activations via `swiglu_clamped` (`ffn_clamp_threshold = 20.0`).
- **DFlash2 drafter (`common/ktq_arch/rad_block_dflash2_ktq.h`):**
  - 5-layer drafter with 4-tap grouped convolution (`taps = 4`, `group_size = 16`), split KV groups (`kv_draft_win` window `4096` for layers 0..3; `kv_draft_full` capped at `16384` for layer 4 NoPE), `block_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, and drafter query `embed_scale = 1.0`.
  - Supports optional TP layer replication (`RADIANCE_DF2_REPL=1`, off by default), padded-vocab `vocab_real` masking (`op_dpad`), fused context norm+quant (`rmsnorm_quant_fp8` / `rmsnorm_had_quant_i8g`), `dflash_conv_had_quant_i8g` / `dflash_conv_add_rmsnorm`, `gemm_nt_q_multi`, and BF16/FP8/INT8/KTQ `logit_rerank`.
- **Chat format:** Declares `rad_arch_chat_format` for `<think>\n` .. `</think>\n` reasoning extraction (`RAD_CHAT_THINK_FROM_PROMPT`). OpenAI `tools=[...]` Hermes `TAG_WITH_JSON` parsing awaits upstream `core/text/chatfmt.cpp`.

## Serving Example

See [`examples/ripple-65b-tp2.yaml`](../../examples/ripple-65b-tp2.yaml). Load `libr4d_ricursive` ahead of stock `libr4d`:

```yaml
server:
  kernels: "libr4d_ricursive,libr4d,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_BAILING=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=ON
cmake --build build-ricursive -j
ctest --test-dir build-ricursive -L host --output-on-failure
```

The host suite runs `ricursive_ktq_test`, `ricursive_ktq_claim_test`, and `libr4d_ricursive_host_test`.

## See Also

- [Ricursive Delta Kernel Plugin (`plugins/libr4d_ricursive/README.md`)](../libr4d_ricursive/README.md)
- [Serving Example (`examples/ripple-65b-tp2.yaml`)](../../examples/ripple-65b-tp2.yaml)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
