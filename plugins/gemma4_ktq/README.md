# gemma4_ktq

Output plugin: `architectures/gemma4_ktq.so` (Plugin ABI 53, Radiance `v2.13.0`).

KTQ architecture plugin (`mad` codebook) for the Gemma 4 and MedGemma 2 family. Registers canonical `("gemma4", "ktq")` and legacy `("gemma4", "exl3")`:

- **Tier 1 (First Citizen):** Gemma 4 `31B`, `12B`, `E4B`, and Nemotron 3.5 Bolt `E4B`.
- **Tier 2 (Second Lane):** Gemma 4 `26B-A4B` MoE, MedGemma 2 (`26B-A4B`, `E4B`), and Gemma 4 `E2B`.

`gemma4_ktq.so` serves KTQ trunk linears through `ktqi_dense`, rotated int8 (`i8a8h`) weights, and routed experts through `moe_ktq_*`. It keeps stock `gemma4_bf16` paths for norms, attention, vision, audio, and drafters.

## Capabilities

- **KTQ trunk linears and rotated int8 (`i8a8h`):**
  - Serves every KTQ weight at any 1/8-bit rate with codebook `mad` and `ktq.act.<weight>` (`f16`, `a8t`, `a8g<N>`). Unknown activation modes fail load by name.
  - Shares multi-plane FP16 rotation (`ktqi_nt_prep` or `KtqAq form="f16"`) across `attn_q/k[/v]` and `ffn_gate_up`. Enables `aq_gu` 2-plane `xb` at `T = 1` on TP2 and TP4.
  - Serves rotated int8 (`i8a8h`) trunk linears via `had_quant_act_i8g` and `gemm_nt_q`. Fuses entry norms with `rmsnorm_had_quant_i8g` and `group=256` attention junctions with `ar_rmsnorm_post_had_quant_i8g`.
  - Falls back to stock ops for plain BF16 weights so mixed containers load and run.
- **Residual junctions and optional `libr4d_gemma4` kernels:**
  - On TP2 and TP4 pure-BF16 junctions (`ktq`, `i8h`, `j_last`, Assistant Head), prefers `g4_ar_sandwich_rmsnorm_rot` when paired with `KtqAq form="f16"` or `ktqi_nt_prep`. That fusion folds all-reduce, sandwich RMSNorm, `suh` scaling, and FWHT128 rotation into one launch.
  - Set `RADIANCE_G4_AR_SANDWICH_ROT=0` to disable `g4_ar_sandwich_rmsnorm_rot` and fall back to `ar_sandwich_rmsnorm`. Both paths avoid dead `q8`/`s8` writes and fall back to `ar_rmsnorm_quant_i8` if absent.
  - Uses single-card `g4_sandwich_rmsnorm` for pure-BF16 junctions and prefill overlap without dead `q8`/`s8` writes. Falls back to `rmsnorm_quant_i8` or `ktqi_actq` when absent.
  - Uses `q_norm_rope` on KV-shared layers (`E2B`/`E4B`) and Assistant Head (`31B`/`12B`), falling back to `rmsnorm` plus `rope`.
  - Uses chained RDNA 4 `rmsnorm_quant_i8`, `logits_gemm` (`i8g128`), `cast` (`bf16`), and paged decode attention when `libr4d_gemma4.so` is loaded. `gemma4_ktq.so` stays self-contained when `libr4d_gemma4.so` is absent.
- **Tensor parallelism (TP1 / TP2 / TP4) and `wht6` overlap:**
  - Row-shards `q`, `k`, `v`, and `ffn_gate_up`, and column-shards `attn_o` and `ffn_down`. Replicates shared global KV heads at TP4 (for example 2 heads on `26B-A4B` and `E4B`).
  - Enables 2-lane prefill overlap by default under `--tp-wire exact`, and keeps it opt-in (`RADIANCE_G4_WHT6_OVERLAP=1`) under `--tp-wire wht6` where 64-CU full-chunk `wht6` beats 8-CU sliced overlap. Uses a 160 KiB TP2 fused-junction floor (`RADIANCE_G4_WHT6_EXACT_KB` overrides it) so `c=2` verify (`M = 14`) stays chained.
  - Refuses uneven row shares by name.
- **Token and per-layer embeddings:**
  - Supports BF16 (`embed_lookup`), `fwht128` (`embed_tq`), KTQ trellis (`embed_ktqi`), and host tables (`embed_lookup_planes`, `embed_lookup_packed`).
  - Replicates quantized tables on every rank. Rank 0 scales gathered rows by `sqrt(n_embd)`; ranks `> 0` write `+0` so all-reduce preserves media rows and avoids `NaN * 0`.
  - Pins quantized planes in host RAM under `--embedding-placement ram`.
  - Scales E-series per-layer embeddings (`ple_token_embd`) by `sqrt(n_ple)` on every rank without an all-reduce.
  - Supports assistant-head embeds without all-reduce. DFlash drafters require a BF16 token table and fail load on quantized tables.
- **Routed experts (`26B-A4B` MoE):**
  - Splits each layer FFN into a dense KTQ arm and a routed KTQ MoE arm (`moe_ktq_gate_up` with `gelu_tanh`, `a_rot = 0`, and `moe_ktq_down` / `moe_ktq_down_gather`). Router, scales, and norms stay BF16.
  - Uses width-sharded TP when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`) or whole-expert EP (`n_expert / world` even). Replicates the router and runs one shared all-reduce over `[2T, n_embd]`.
  - Uses `norm_add_norm`, `join_add_scale`, `SideOps` dense/routed overlap, and non-KTQ `prefetch_beside` (`world > 1`).
  - Refuses unpadded expert widths (pad experts to `768` and dense arm to `2560`), non-KTQ experts, mixed rates, uneven expert counts, and assistant-head speculation on MoE.
- **Multimodal, speculation, and engine contracts:**
  - Keeps BF16 vision towers (`Gemma4Vision`, `Gemma4UnifiedVision`), audio encoders (`Gemma4Audio`, `Gemma4UnifiedAudio`), and drafters (assistant head, DFlash, DFlash2 with `draft_tree`, `draft-coupling`, `ktqi_rerank`).
  - Supports `bf16` and `i8` KV cache (`i4r` is refused to match stock Gemma 4). Sets `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1`, `shape_probe_ok = 1`, FV-A3 last-layer prefill elision, and `RAD_ARCH_MULTI_INSTANCE`.

## Upstream Reference

`gemma4_ktq.cpp` derives from upstream Radiance `arch/gemma4_bf16/gemma4_bf16.cpp`. Because an out-of-tree plugin builds against installed ABI 53 headers only, it carries the Gemma 4 graph and vendored `rad_block_gemma4_unified.h` alongside KTQ extensions. Port upstream `gemma4_bf16.cpp` fixes into `plugins/gemma4_ktq/gemma4_ktq.cpp` on ABI updates.

## Build and Test

```bash
cmake -S . -B build-gemma4-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-gemma4-ktq --target gemma4_ktq gemma4_ktq_test gemma4_ktq_embed_test gemma4_ktq_claim_test -j
ctest --test-dir build-gemma4-ktq -R '^gemma4_ktq' -L host --output-on-failure
```

The host suite runs:

- `gemma4_ktq_test`: Graph declarations, TP1/2/4 sharding, mixed containers, `i8a8h`, multi-instance slots, quantized/host embeddings, E2B/E4B PLE, 26B-A4B MoE, drafters, KV cache modes, media arms, and named refusals.
- `gemma4_ktq_embed_test`: Bit-exact parity of `embed_tq` and `embed_ktqi` scaling and rank `> 0` `+0` zeroing against `libref` `embed_lookup` (skips with exit `77` if `libref` is absent).
- `gemma4_ktq_claim_test`: `dlopen(RTLD_NOW)` ABI and claim verification.

## See Also

- [Environment Variables](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md) | [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md)
