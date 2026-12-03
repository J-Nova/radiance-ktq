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

## Status

Pre-release / Day-0 scaffolding verified against synthetic dummy weights and metadata matching transformers PR #51678 (`qwen4`, `qwen4_moe`, and `qwen4_exp`), sgl-amd-mono PR #227 (`Qwen4-35B-A3B-1118`), and Qwen3.8-Flash-Next. Live checkpoint KL and GPU card gates run once public Qwen4 checkpoints are available.
