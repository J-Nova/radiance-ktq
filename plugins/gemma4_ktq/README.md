# gemma4_ktq

Output plugin: `architectures/gemma4_ktq.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

KTQ architecture plugin (`mad` codebook) for the Gemma 4 and MedGemma 2 family. Registers `("gemma4", "ktq")` and legacy `("gemma4", "exl3")`:

- **Tier 1 (First Citizen):** Gemma 4 `31B`, `12B`, `E4B`, and Nemotron 3.5 Bolt `E4B`.
- **Tier 2 (Second Lane):** Gemma 4 `26B-A4B` MoE, MedGemma 2 (`26B-A4B`, `E4B`), and Gemma 4 `E2B`.

`gemma4_ktq.so` declares the model graph and serves KTQ trunk linears through `ktqi_dense` (`common/ktq_arch/ktq_dense_op.h`) and routed experts through `moe_ktq_*`, while preserving stock `gemma4_bf16` paths for norms, attention, vision, audio, and drafters.

## Capabilities

- **KTQ trunk linears:** Serves every KTQ weight at any 1/8-bit rate with codebook `mad` and the activation mode in `ktq.act.<weight>` (`f16`, `a8t`, `a8g<N>`). Unknown activation modes fail load by name. Plain BF16 weights fall back cleanly to stock ops, so mixed KTQ/BF16 containers load and run.
- **Residual junctions:** Fused residual junctions write the BF16 norm row read by KTQ linears (`into.in`) alongside a shared scratch int8 pair (`junction.q8` / `junction.s8`), replacing five unfused dispatches between blocks. Prefill overlap slices also write the BF16 row so TP > 1 never reads stale activations.
- **Tensor parallelism (TP1 / TP2 / TP4):** Row-shards `q`, `k`, `v`, and `ffn_gate_up` and column-shards `attn_o` and `ffn_down`. Replicates shared global KV heads (for example Gemma 4 12B's single global KV head, or 2 global KV heads on 26B-A4B and E4B at TP4 via `decl_ktq_weight_span`). Refuses uneven row shares by name.
- **Token and per-layer embeddings:** Supports BF16 (`embed_lookup`, vocabulary-sharded), table-quantized `fwht128` (`embed_tq`), and KTQ trellis (`embed_ktqi`) token tables.
  - Quantized tables are replicated on every rank. Rank 0 scales gathered rows by `bf16(sqrt(n_embd))` (`fill` + `mul`); ranks `> 0` write `+0` over their rows so the all-reduce preserves media rows and avoids `NaN * 0`.
  - Under `--embedding-placement ram`, every plane of a quantized table pins in host RAM.
  - E-series per-layer embeddings (`ple_token_embd`) support the same two quantized forms, gathered whole on every rank and scaled by `sqrt(n_ple)` without an all-reduce.
  - Assistant heads embed through the same table without all-reduce; DFlash drafters require a BF16 token table (quantized tables are refused under DFlash by name).
- **Routed experts (Gemma 4 `26B-A4B` / MedGemma 2 `26B-A4B`, `Gemma4Moe`):**
  - Splits each layer FFN into a dense KTQ MLP arm (`post_feedforward_layernorm_1`) and a routed KTQ MoE arm (`moe_ktq_gate_up` with `glu = gelu_tanh`, `a_rot = 0`, and `moe_ktq_down`). Router, `router.scale`, `per_expert_scale`, and norms stay BF16.
  - Uses width-sharded TP when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`) or whole-expert EP (`n_expert / world` even) otherwise, with a replicated router and one shared all-reduce over a `[2T, n_embd]` partial buffer.
  - Runs residual junctions and `prefetch_beside` (`world > 1`) on routed layers. Refuses unpadded expert widths (pad experts to `768` and dense arm to `2560`), non-KTQ experts, mixed rates within one projection, uneven expert counts, and assistant-head speculation on MoE.
- **Multimodal, speculation, and engine contracts:** Preserves the BF16 vision tower (`Gemma4Vision`, including E-series image placeholders), E2B/E4B audio encoder, and all three drafters (assistant head, DFlash, DFlash2 with `draft_tree`). Supports `bf16` and `i8` KV cache (`i4r` is refused to match stock Gemma 4), `chain_pays = RAD_CHAIN_ALWAYS`, `control_vector_ok = 1`, `pf_weight`, and `RAD_ARCH_MULTI_INSTANCE`. Sets `shape_probe_ok = 0` to match stock `arch/gemma4_bf16`.

## Upstream Reference

`gemma4_ktq.cpp` derives from upstream Radiance `arch/gemma4_bf16/gemma4_bf16.cpp`. Because an out-of-tree plugin builds against installed ABI 50 headers only, it carries the Gemma 4 graph alongside KTQ extensions (`G4Linear`, `G4TokTable`, `G4EmbedScale`, `Gemma4Moe`, AQ overlap, and KTQ weight prefetch). Port upstream `gemma4_bf16.cpp` fixes into `plugins/gemma4_ktq/gemma4_ktq.cpp` on ABI updates.

## Build and Test

```bash
cmake -S . -B build-gemma4-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_BAILING=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF \
  -DKTQ_BUILD_GEMMA4=ON
cmake --build build-gemma4-ktq -j
ctest --test-dir build-gemma4-ktq -L host --output-on-failure
```

The host suite runs:

- `gemma4_ktq_test`: Graph declarations, TP1/2/4 sharding, mixed containers, multi-instance slots, quantized embeddings, E2B/E4B PLE, 26B-A4B MoE (width-sharded and `RADIANCE_EXPERTS_WHOLE=1`), DFlash/assistant drafters, `draft_tree`, `max_out_rows`, `i8` KV cache (served) and `i4r` (rejected), vision, audio, and all named refusals.
- `gemma4_ktq_embed_test`: Bit-exact numeric verification of `embed_tq` and `embed_ktqi` scaling and rank `> 0` `+0` zeroing (including `inf`/`NaN` rows) against `libref` `embed_lookup` (skips with exit `77` if `libref` is absent).
- `gemma4_ktq_claim_test`: `dlopen(RTLD_NOW)` ABI and claim verification.

## See Also

- [Serving Examples (`examples/gemma4-31b-tp2.yaml`, `examples/gemma4-26b-a4b-tp2.yaml`)](../../examples/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
