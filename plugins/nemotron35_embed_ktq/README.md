# nemotron35_embed_ktq

Output plugin: `architectures/nemotron35_embed_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

KTQ architecture plugin (`mad` codebook) for `Nemotron-3.5-Embed` (`Mistral3Model`, `/v1/embeddings`) and `Nemotron-3.5-Rerank` (`Mistral3ForSequenceClassification`, `/v1/rerank`) 1B and 8B models at `TP1` (Tier 4 WIP). Registers `("mistral3", "ktq")` and legacy `("mistral3", "exl3")`. Stock `nemotron35_embed.so` retains `("mistral3", "")` for unquantized BF16 checkpoints.

## Architecture

- Supports `ktqi` (`mad` codebook, optional `a8g128` `KtqAq` prefill with automatic `int8_verify` up to `5.10 bpw`) and per-tensor stock rotated INT8 (`i8a8h`) across all 6 Ministral3 text-trunk linear projections per layer (`attn_q`, `attn_k`, `attn_v`, `attn_o`, stacked `ffn_gate_up`, `ffn_down`).
- Preserves exact Ministral3 BF16 RMSNorm rounding (`rmsnorm_p` + `mul_weight`), YaRN rotary scaling, and position-dependent query scaling (`position_scale`).
- Keeps `token_embd.weight` (`RAD_ACCESS_VOCAB`, supports `embedding-placement: ram`), norms, the Rerank `score.weight` head, and the full 24-layer Pixtral vision tower (`pixtral.h`) in BF16.
- Uses zero KV cache (whole-sequence bidirectional prefill, `max-model-len <= 32768`, `chain_pays = RAD_CHAIN_ALWAYS`).

## Conversion and Serving

- Recipe: [`plugins/ktquant/recipes/nemotron-3.5-embed-8b-ktq.recipe`](../ktquant/recipes/nemotron-3.5-embed-8b-ktq.recipe) (pass `--set ktq.act.*=a8g128` for fast INT8 AQ prefill).
- Serving examples: [`examples/nemotron35-embed-8b-tp1.yaml`](../../examples/nemotron35-embed-8b-tp1.yaml) and [`examples/nemotron35-rerank-8b-tp1.yaml`](../../examples/nemotron35-rerank-8b-tp1.yaml).

## Build and Test

```bash
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> -DKTQ_BUILD_HIP=OFF
cmake --build build -j --target nemotron35_embed_ktq nemotron35_embed_ktq_test nemotron35_embed_ktq_claim_test
ctest --test-dir build -R 'nemotron35_embed_ktq' --output-on-failure
```

## See Also

- [Conversion Recipes (`plugins/ktquant/recipes/README.md`)](../ktquant/recipes/README.md) | [Serving Examples (`examples/README.md`)](../../examples/README.md) | [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
