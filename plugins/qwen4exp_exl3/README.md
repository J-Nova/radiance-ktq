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
- Multimodal and speculation: preserves the BF16 vision/video tower (`VisionTower`) and supports both the 1-layer QSA MTP draft head (`MtpHcEXL3` for MoE, `MtpHcDenseEXL3` for dense) and DFlash2 block-diffusion drafters (`Dflash2` with HyperConn `mhc_contract` stream-mean taps and `exl3i_rerank` at TP1/TP2/TP4, e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`).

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

To pack `RadixArk/Qwen4-35B-A3B-Dflash2` in place of native MTP (MXFP4 draft linears + 2-bit draft head + `exl3i_rerank`), pass `--draft-model <dflash2-checkpoint>` with `plugins/exl3quant/recipes/qwen4-35b-a3b-exl3-df2.recipe` (and optionally `--reuse <existing.rad>` to copy trunk/PLE/vision weights without re-quantizing).

## Serving notes (`Qwen/Qwen4-35B-A3B`)

See [`examples/qwen4-35b-a3b-tp2.yaml`](../../examples/qwen4-35b-a3b-tp2.yaml) for a ready-to-use serving config:

- **Kernel order:** Include `libr4d_qwen4moe` ahead of `libr4d` in `server.kernels` (`"libr4d_qwen4moe,libr4d,libavx,exl3i,spechub"`) so QSA paged attention (`head_dim=256`, `block_size=4`, `gqa=8/4`) resolves cleanly.
- **PLE n-gram table (`38.15 GiB`):** Set `ngram-placement: disk` when co-hosting another model or on hosts with `< 128 GiB` free TTM/pinned RAM (otherwise `ram` auto-placement pins `38.15 GiB` and can exhaust Linux pinned-page limits when carving the KV pool).
- **Docker flags:** Pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host pools lock cleanly and `libavx` uses `io_uring` instead of synchronous `pread`.

## Status

- **Maturity tier:** `Early Preview` (see [Plugin and Model Maturity Policy](../../CONTRIBUTING.md#plugin-and-model-maturity-policy)).
- Verified live on R9700 (`gfx1201`) against unmodified stock `stilldeadcode/radiance:2.4.1` with a converted `Qwen/Qwen4-35B-A3B` EXL3-V3 K4 `.rad` (`57.46 GiB`, quantized `blk.40` MTP K4, `kv-cache-dtype: i8`, `ngram-placement: disk`, `chained launches: on`): TP1 (`19.70 GiB` VRAM, MTP off/on), TP2 (`11.56 GiB/card`, MTP on), and 27-block BF16 vision tower + M-RoPE (`mrope_section=[11,11,10]`). Full-vocab KL and `c1..c8` promotion gates follow in `exl3-2.4.1-r0.7.0`.
