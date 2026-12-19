# ricursive_ktq

Output plugin: `architectures/ricursive_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

KTQ architecture plugin (`mad` codebook) for `RicursiveForCausalLM` ([Ripple-65B-Preview KTQ](https://huggingface.co/keptn/ripple-65b-preview-ktq), Tier 4 WIP) and its 5-layer `DFlash2DraftModel` drafter across TP1, TP2, and TP4.
Registers `("ricursive", "ktq")` and legacy `("ricursive", "exl3")` (deprecated; removed in `r0.9.0`).

## Architecture

- **Engine contracts:** Sets `RAD_ARCH_MULTI_INSTANCE`, `rad_arch_serves_imports == 0`, `shape_probe_ok = 1`, `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1` (with CAST v3 `cvec_row_gates`), and `bf16` / `i8` KV caches.
- **Embeddings and residual stream:** Scales `embed_lookup` by `embed_scale` (`1.0` when omitted or non-positive) before seeding `value_residual`.
- **Hybrid 80-layer attention trunk (4:1 sliding / full):**
  - Uses 4 PeriNorm RMSNorm weights per layer (`wadd = 0.0`, `eps = 1e-6`), per-head Q/K RMSNorm, and `valres_lerp` before `v_proj`.
  - Interleaves `sliding_attention` (NeoX RoPE, `RAD_KV_WINDOW`) with `full_attention` (NoPE, `RAD_KV_FULL`).
  - Fuses Q/K-norm, RoPE/NoPE, and KV-store via `qkv_norm_rope_kv_store`, and fuses TP2 exact-wire `all_reduce` + post-norm via `ar_rmsnorm`.
  - Keeps `attn_gate` at full precision (`gate_full_precision = true`, `sigmoid_mul` via `KtqAq` or `act_mul`) and clamps MLP activations via `swiglu_clamped` (`ffn_clamp_threshold = 20.0`).
- **DFlash2 drafter (`common/ktq_arch/rad_block_dflash2_ktq.h`):**
  - Runs a 5-layer drafter with 4-tap grouped convolution (`taps = 4`, `group_size = 16`), split KV groups (`kv_draft_win` window `4096` for layers 0..3; `kv_draft_full` capped at `16384` for layer 4 NoPE), `block_size = 16`, `selector_rank = 256`, `selector_top_k = 32`, and drafter query `embed_scale = 1.0`.
  - Supports optional TP layer replication (`RADIANCE_DF2_REPL=1`, off by default), padded-vocab `vocab_real` masking (`op_dpad`), fused context norm+quant (`rmsnorm_quant_fp8` / `rmsnorm_had_quant_i8g`), `dflash_conv_had_quant_i8g` / `dflash_conv_add_rmsnorm`, `gemm_nt_q_multi`, and BF16/FP8/INT8/KTQ `logit_rerank`.
- **Chat format:** Declares `rad_arch_chat_format` for `<think>\n` .. `</think>\n` reasoning extraction (`RAD_CHAT_THINK_FROM_PROMPT`). OpenAI `tools=[...]` Hermes `TAG_WITH_JSON` parsing awaits upstream `core/text/chatfmt.cpp`.

## Serving Example

See [`examples/ripple-65b-tp2.yaml`](../../examples/ripple-65b-tp2.yaml).
Load `libr4d_ricursive` ahead of stock `libr4d`:

```yaml
server:
  kernels: "libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Historical RDNA 4 Gate Baseline (`v2.9.0`, `m500` + DFlash2)

Measured on unmodified stock `stilldeadcode/radiance:2.9.0` with `ripple-65b-preview-ktq-v1-m500-dflash2.rad` (`5.000 bpw`, `kv-cache-dtype: i8`, `tp-wire: exact`, `p2p: on`, `num-speculative-tokens: 15`):

- **TP4 (4x 32 GiB RDNA 4, `max-model-len: 131072`, `max-num-seqs: 8`):** `10.29 GiB`/card static weights, `8.65 GiB`/card KV cache (100% worst-case backing for 8 full 131K sessions), `c=1` `84.9 tok/s`, `c=8` `205.6 tok/s`, cold non-repetitive prefill `1,800.8 tok/s` (`2K`) -> `1,689.2 tok/s` (`16K`) -> `1,477.9 tok/s` (`64K`), system role PASS, 64K 50%-depth needle PASS.
- **TP2 (2x 32 GiB RDNA 4, `max-model-len: 32768`, `max-num-seqs: 8`):** `20.16 GiB`/card static weights, `5.12 GiB`/card KV cache (100% worst-case backing for 8 full 32K sessions), `c=1` `57.1 tok/s`, `c=8` `141.4 tok/s`, cold prefill `1,147.2 tok/s` (`2K`) -> `1,093.1 tok/s` (`16K`).

## Build and Test

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-ricursive --target ricursive_ktq ricursive_ktq_test ricursive_ktq_claim_test libr4d_ricursive_host_test -j
ctest --test-dir build-ricursive -R '^(ricursive_ktq|libr4d_ricursive)' -L host --output-on-failure
```

The host suite runs `ricursive_ktq_test`, `ricursive_ktq_claim_test`, and `libr4d_ricursive_host_test`.

## Provenance

Derived from **Deadcode and the radiance contributors**' `arch/common` framework, with Ricursive KTQ and DFlash2 integration by **keptn42** and **rkcth**.

## See Also

- [`libr4d_ricursive`](../libr4d_ricursive/README.md) | [Serving Example](../../examples/ripple-65b-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
