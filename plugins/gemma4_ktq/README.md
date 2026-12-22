# gemma4_ktq

Output plugin: `architectures/gemma4_ktq.so` (Plugin ABI 52, stock Radiance `v2.12.0`).

KTQ architecture plugin (`mad` codebook) for the Gemma 4 and MedGemma 2 family. Registers canonical `("gemma4", "ktq")` and legacy `("gemma4", "exl3")`:

- **Tier 1 (First Citizen):** Gemma 4 `31B`, `12B`, `E4B`, and Nemotron 3.5 Bolt `E4B`.
- **Tier 2 (Second Lane):** Gemma 4 `26B-A4B` MoE, MedGemma 2 (`26B-A4B`, `E4B`), and Gemma 4 `E2B`.

`gemma4_ktq.so` declares the model graph and serves KTQ trunk linears through `ktqi_dense` (`common/ktq_arch/ktq_dense_op.h`), per-tensor rotated int8 (`i8a8h`) records beside KTQ weights, and routed experts through `moe_ktq_*`. It keeps stock `gemma4_bf16` paths for norms, attention, vision, audio, and drafters.

## Capabilities

- **KTQ trunk linears and rotated int8 (`i8a8h`):** Serves every KTQ weight at any 1/8-bit rate with codebook `mad` and the activation mode in `ktq.act.<weight>` (`f16`, `a8t`, `a8g<N>`). Unknown activation modes fail load by name. Shares multi-plane FP16 input rotation through `ktqi_nt_prep` (`KtqNtPrep`) across `attn_q/k[/v]` and stacked `ffn_gate_up` whenever `KtqAq` is not active (`M = 2..16` on `a8g128`, or all `M` on `f16`), and enables `aq_gu` 2-plane `xb` at `T = 1` on TP2/TP4. Also serves per-tensor stock rotated int8 (`i8a8h`) trunk linears via `had_quant_act_i8g` + `gemm_nt_q`, fusing entry norms with `rmsnorm_had_quant_i8g` and TP2/TP4 `group=256` attention junctions with `ar_rmsnorm_post_had_quant_i8g`. Plain BF16 weights fall back cleanly to stock ops, so mixed containers load and run.
- **Residual junctions, sandwich AQ, and optional `libr4d_gemma4` delta kernels:** On TP2/TP4 pure-BF16 junctions (`ktq`, `i8h`, `j_last`, and Assistant Head), prefers `ar_sandwich_rmsnorm` (zero dead `junction.q8`/`s8` writes, served by `libr4d_gemma4` for TP2 and TP4, or stock `libv20` for TP2) and falls back cleanly to `ar_rmsnorm_quant_i8` when absent. Uses `q_norm_rope` on KV-shared layers (`E2B`/`E4B`) and Assistant Head (`31B`/`12B`), falling back to `rmsnorm` + `rope` when absent. At TP1 and non-AR-fused steps, sandwich-norm `ktqi_actq` fuses post-norm, residual add, layer scalar, next norm, and input quantization into one launch, and `libr4d_gemma4` provides chained RDNA 4 `rmsnorm_quant_i8`, `logits_gemm` (`i8g128`), `cast` (`bf16`), and windowed/qrow decode attention. `gemma4_ktq.so` stays self-contained and falls back gracefully when `libr4d_gemma4.so` is not loaded.
- **Tensor parallelism (TP1 / TP2 / TP4) and `wht6` overlap:** Row-shards `q`, `k`, `v`, and `ffn_gate_up` and column-shards `attn_o` and `ffn_down`. Replicates shared global KV heads (for example Gemma 4 12B's single global KV head, or 2 global KV heads on 26B-A4B and E4B at TP4 via `decl_ktq_weight_span`). Enables 2-lane prefill overlap (`trunk_overlap`) under both `--tp-wire exact` and `--tp-wire wht6` (`RADIANCE_G4_WHT6_OVERLAP=0` opts out), and uses a 160 KiB TP2 fused-junction crossover floor (`RADIANCE_G4_WHT6_EXACT_KB` overrides) so `c=2` verify (`M = 14`) stays fused and chained on `ar_sandwich_rmsnorm`. Refuses uneven row shares by name.
- **Token and per-layer embeddings:** Supports BF16 (`embed_lookup`, vocabulary-sharded), table-quantized `fwht128` (`embed_tq`), KTQ trellis (`embed_ktqi`), and host tables (`embed_lookup_planes` / `embed_lookup_packed` for per-row int8 and `ktq_hpack`).
  - Quantized tables replicate on every rank. Rank 0 scales gathered rows by `bf16(sqrt(n_embd))` (`fill` + `mul`); ranks `> 0` write `+0` over their rows so the all-reduce preserves media rows and avoids `NaN * 0`.
  - Under `--embedding-placement ram`, every plane of a quantized table pins in host RAM.
  - E-series per-layer embeddings (`ple_token_embd`) support the same quantized forms, gathered whole on every rank and scaled by `sqrt(n_ple)` without an all-reduce.
  - Assistant heads embed through the same table without all-reduce; DFlash drafters require a BF16 token table (quantized tables fail load under DFlash by name).
- **Routed experts (Gemma 4 `26B-A4B` / MedGemma 2 `26B-A4B`, `Gemma4Moe`):**
  - Splits each layer FFN into a dense KTQ MLP arm (`post_feedforward_layernorm_1`) and a routed KTQ MoE arm (`moe_ktq_gate_up` with `glu = gelu_tanh`, `a_rot = 0`, and `moe_ktq_down` / `moe_ktq_down_gather`). Router, `router.scale`, `per_expert_scale`, and norms stay BF16.
  - Uses width-sharded TP when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`) or whole-expert EP (`n_expert / world` even) otherwise, with a replicated router and one shared all-reduce over a `[2T, n_embd]` partial buffer.
  - Uses `norm_add_norm`, `join_add_scale`, `SideOps` dense/routed overlap, and non-KTQ `prefetch_beside` (`world > 1`). Refuses unpadded expert widths (pad experts to `768` and dense arm to `2560`), non-KTQ experts, mixed rates within one projection, uneven expert counts, and assistant-head speculation on MoE.
- **Multimodal, speculation, and engine contracts:** Keeps the BF16 vision tower (`Gemma4Vision`, `Gemma4UnifiedVision`, including bidirectional vision attention on sliding layers and E-series image placeholders), audio encoders (`Gemma4Audio`, `Gemma4UnifiedAudio`), and all three drafters (assistant head, DFlash, DFlash2 with `draft_tree`, `draft-coupling`, and `ktqi_rerank`). Supports `bf16` and `i8` KV cache (`i4r` is refused to match stock Gemma 4), `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1`, FV-A3 last-layer prefill elision, and `RAD_ARCH_MULTI_INSTANCE`. Sets `shape_probe_ok = 0` to match stock `arch/gemma4_bf16`.

## Upstream Reference

`gemma4_ktq.cpp` derives from upstream Radiance `arch/gemma4_bf16/gemma4_bf16.cpp`. Because an out-of-tree plugin builds against installed ABI 52 headers only, it carries the Gemma 4 graph and vendored `rad_block_gemma4_unified.h` alongside KTQ extensions (`G4Linear`, `G4TokTable`, `G4EmbedScale`, `Gemma4Moe`, AQ overlap, and FV-A3 elision). Port upstream `gemma4_bf16.cpp` fixes into `plugins/gemma4_ktq/gemma4_ktq.cpp` on ABI updates.

## Build and Test

```bash
cmake -S . -B build-gemma4-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.12.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-gemma4-ktq --target gemma4_ktq gemma4_ktq_test gemma4_ktq_embed_test gemma4_ktq_claim_test -j
ctest --test-dir build-gemma4-ktq -R '^gemma4_ktq' -L host --output-on-failure
```

The host suite runs:

- `gemma4_ktq_test`: Graph declarations, TP1/2/4 sharding, mixed containers, per-tensor `i8a8h`, multi-instance slots, quantized and host embeddings, E2B/E4B PLE, 26B-A4B MoE (width-sharded and `RADIANCE_EXPERTS_WHOLE=1`), DFlash/assistant drafters (including R16 span fallback), `draft_tree`, `max_out_rows`, `i8` KV cache (served) and `i4r` (rejected), vision, audio, and named refusals.
- `gemma4_ktq_embed_test`: Bit-exact numeric verification of `embed_tq` and `embed_ktqi` scaling and rank `> 0` `+0` zeroing (including `inf`/`NaN` rows) against `libref` `embed_lookup` (skips with exit `77` if `libref` is absent).
- `gemma4_ktq_claim_test`: `dlopen(RTLD_NOW)` ABI and claim verification.

## See Also

- [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
