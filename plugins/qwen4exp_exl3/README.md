# qwen4exp_exl3, qwen4moe_exl3, and qwen4_exl3

Out-of-tree Radiance ABI 46 EXL3-V3 architecture plugins for the Qwen4 family:

- `qwen4exp_exl3.so`: claims `("qwen4exp", "exl3")` for `model_type: "qwen4_exp"` (Qwen3.8-Flash-Next and Qwen4-35B-A3B-1118 from sgl-amd-mono#227).
- `qwen4moe_exl3.so`: claims `("qwen4moe", "exl3")` for `model_type: "qwen4_moe"` (Qwen4 MoE from huggingface/transformers#51678).
- `qwen4_exl3.so`: claims `("qwen4", "exl3")` for `model_type: "qwen4"` (Qwen4 dense from huggingface/transformers#51678, e.g. Qwen4-27B).

## Architecture coverage

- Hybrid decoder: Gated DeltaNet (`linear_attention`, `output_gate_type` in `{"sigmoid", "silu"}`) interleaved with gated GQA and optional QSA sparse block selection (`full_attention`, `qwen_sparse_attention`, or `indexed_attention`).
- Wide GatedResidual (HyperConn): `hc_count` parallel residual streams, low-rank read mixer (`hc_lowrank`), per-stream inject write with fused TP all-reduce, and final `hyper_connection_mixer`. HyperConn emits BF16 directly (`quant = 0`) for EXL3-V3 projections.
- Per-Layer Embedding (PLE, MoE builds only): supports zero, one, or multiple 1-indexed `ple_layer_ids` on `linear_attention` layers. Dense `qwen4_exl3` rejects PLE tables.
- QSA indexer: supports `indexer_head_dim` 128 and 256, `indexer_n_heads` up to 16 (with `qsa_score_bf16_h16` in `libr4d_qwen4moe.so` covering 9..16 heads), `indexer_kv_heads = 1`, `indexer_compress_ratio = 4`, and exactness switching at `indexer_budget + indexer_compress_ratio - 1`.
- Feed-forward:
  - Routed MoE (`MoeQEXL3`, format 15) for `qwen4exp_exl3` and `qwen4moe_exl3`: width-sharded TP when `moe_intermediate_size % (128 * world) == 0`, whole-expert EP when `num_experts % world == 0`.
  - Dense SwiGLU MLP (`MlpHcEXL3`) for `qwen4_exl3`: stacked EXL3-V3 or BF16 `gate_proj | up_proj` and `down_proj` with optional fused `silu_mul` activation quantization (`Exl3Aq`) and fused TP all-reduce in `HyperConn::write`.
- Multimodal and speculation: preserves the BF16 vision/video tower (`VisionTower`) and supports the 1-layer QSA MTP draft head (`MtpHcEXL3` for MoE, `MtpHcDenseEXL3` for dense).

## Qwen/Qwen4-35B-A3B conversion note

`Qwen/Qwen4-35B-A3B` ships `tiktoken.model` at the repository root and places the HuggingFace-compatible tokenizer and Jinja template under `tokenizer-compat/`. Pass both paths explicitly to `rad-convert`:

```bash
rad-convert <checkpoint> \
  --recipe plugins/exl3quant/recipes/qwen4-35b-a3b-exl3.recipe \
  --tokenizer <checkpoint>/tokenizer-compat/tokenizer.json \
  --chat-template <checkpoint>/tokenizer-compat/chat_template.jinja \
  --set quantization_config.quant_method=exl3 \
  -o qwen4-35b-a3b-exl3.rad
```

## Status

- **Maturity tier:** `Early Preview` (see [Plugin and Model Maturity Policy](../../CONTRIBUTING.md#plugin-and-model-maturity-policy)).
- Verified against the public `Qwen/Qwen4-35B-A3B` release spec (`rev 849378c8`: `model_type: qwen4_moe`, 40 layers, M-RoPE `mrope_section=[11,11,10]` interleaved, PLE layer 2 across 128 shards, QSA 4H x 128D ratio 4, 256 experts x 512 top-8, 27-block BF16 vision tower, native 1-layer QSA MTP), `qwen4_exp` (`Qwen3.8-Flash-Next`), and dense `qwen4` (`huggingface/transformers#51678`). Live checkpoint KL and GPU card gates run as soon as the EXL3-V3 quantized level finishes.
