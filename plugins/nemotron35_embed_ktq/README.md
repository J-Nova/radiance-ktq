# `nemotron35_embed_ktq` -- Nemotron-3.5-Embed / Rerank KTQ Architecture Plugin

Out-of-tree Radiance Plugin ABI 50 architecture plugin serving KTQ-quantized `Nemotron-3.5-Embed` (`Mistral3Model`, `/v1/embeddings`) and `Nemotron-3.5-Rerank` (`Mistral3ForSequenceClassification`, `/v1/rerank`) models (1B and 8B) at `TP1`.

## Claims

- Canonical: `("mistral3", "ktq")`
- Legacy compatibility alias: `("mistral3", "exl3")`
- Stock `nemotron35_embed.so` retains `("mistral3", "")` for unquantized BF16 checkpoints.

## Architecture Summary

- Quantizes all 6 Ministral3 text-trunk linear projections per layer (`attn_q`, `attn_k`, `attn_v`, `attn_o`, stacked `ffn_gate_up`, `ffn_down`) with `ktqi` (`mad` codebook) and optional `a8g128` AQ prefill (`KtqAq`, automatic `int8_verify` up to `5.10 bpw`).
- Preserves exact Ministral3 BF16 RMSNorm rounding (`rmsnorm_p` + `mul_weight`), YaRN rotary scaling, and position-dependent query scaling (`position_scale`).
- Keeps `token_embd.weight` (`RAD_ACCESS_VOCAB`, supports `embedding-placement: ram`), norms, the Rerank `score.weight` head, and the full 24-layer Pixtral vision tower (`pixtral.h`) in BF16.
- Uses zero KV cache (whole-sequence bidirectional prefill, `max-model-len <= 32768`).
