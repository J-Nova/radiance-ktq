# nemotron35_embed_ktq

Output plugin: `architectures/nemotron35_embed_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

KTQ architecture plugin (`mad`/`cub` codebooks) for `Nemotron-3.5-Embed` (`Mistral3Model`, `/v1/embeddings`) and `Nemotron-3.5-Rerank` (`Mistral3ForSequenceClassification`, `/v1/rerank`) 1B and 8B models at `TP1`. Registers `("mistral3", "ktq")` and legacy `("mistral3", "exl3")`. Stock `nemotron35_embed.so` retains `("mistral3", "")` for unquantized BF16 checkpoints.

## Architecture

- Serves `ktqi` (`mad` and `cub` codebooks, optional `a8g128`/`fp8g128`/`i8g128` prefill with `KtqAq`/`KtqNtPrep` and `int8_verify` up to `5.10 bpw`) and per-tensor rotated INT8 (`i8a8h`). Covers all 6 Ministral3 trunk projections per layer (`attn_q`, `attn_k`, `attn_v`, `attn_o`, `ffn_gate_up`, `ffn_down`).
- Runs non-causal whole-sequence attention via `attn_dense` (`causal=0`, `max-model-len <= 32768`, `chain_pays = RAD_CHAIN_ALWAYS`, zero KV cache) and chunks FFN layers via plugin option `ffn-chunk` (default `8192`, `0` = whole step).
- Preserves exact Ministral3 BF16 RMSNorm rounding (`rmsnorm_p` + `mul_weight`), YaRN rotary scaling, and position-dependent query scaling (`position_scale`).
- Keeps `token_embd.weight` (`RAD_ACCESS_VOCAB`, supports `embedding-placement: ram`), norms, the Rerank `score.weight` head, and the full 24-layer Pixtral vision tower (`pixtral.h`) in BF16.

## Conversion and Serving

- Recipe: [`plugins/ktquant/recipes/nemotron-3.5-embed-8b-ktq.recipe`](../ktquant/recipes/nemotron-3.5-embed-8b-ktq.recipe) (pass `--set ktq.act.*=a8g128` for fast INT8 AQ prefill).
- Serving examples: [`examples/nemotron35-embed-8b-tp1.yaml`](../../examples/nemotron35-embed-8b-tp1.yaml) and [`examples/nemotron35-rerank-8b-tp1.yaml`](../../examples/nemotron35-rerank-8b-tp1.yaml).

## Build and Test

See the [Build Guide](../../docs/BUILD.md) for SDK setup and CMake commands.

- Targets: `nemotron35_embed_ktq`, `nemotron35_embed_ktq_test`, `nemotron35_embed_ktq_claim_test`
- CTest filter: `-R 'nemotron35_embed_ktq'`

## See Also

- [Conversion Recipes (`plugins/ktquant/recipes/README.md`)](../ktquant/recipes/README.md) | [Serving Examples (`examples/README.md`)](../../examples/README.md) | [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
