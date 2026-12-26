# qwen4_ktq

Output plugin: `architectures/qwen4_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

This multi-claim KTQ architecture plugin serves the Qwen 4 model family.
It registers canonical `ktq` claims and legacy `exl3` compatibility claims:

- `("qwen4moe", "ktq")` / `("qwen4moe", "exl3")`: `model_type: "qwen4_moe"` (`Qwen/Qwen4-35B-A3B`, Tier 1 First Citizen).
- `("qwen4exp", "ktq")` / `("qwen4exp", "exl3")`: `model_type: "qwen4_exp"` (Qwen3.8-Flash-Next and Qwen4-35B-A3B-1118, Tier 4 WIP).
- `("qwen4", "ktq")` / `("qwen4", "exl3")`: `model_type: "qwen4"` (Qwen4 dense, Tier 4 WIP).

## Architecture Coverage

- **Hybrid decoder:** Interleaves Gated DeltaNet (`linear_attention`) with gated GQA and optional QSA sparse block selection.
  Supports `bf16`, `i8`, `i4r`, and `i6r` KV cache quantization.
  Supports `--prefill-span`, `--state-cache-dtype f16`, `--kv-resident`, `--prefill-tail-snapshot`, `control_vector_ok = 1`, `shape_probe_ok = 1`, `RAD_CHAIN_ALWAYS`, and `RAD_ARCH_MULTI_INSTANCE`.
- **Wide GatedResidual (HyperConn):** Uses `hc_count` parallel residual streams, a low-rank read mixer, per-stream inject writes with fused TP all-reduce, and `hyper_connection_mixer`.
  Emits BF16 HyperConn weights (`quant = 0`) for KTQ projections.
- **Per-Layer Embedding (PLE, MoE builds only):** Supports zero, one, or multiple 1-indexed `ple_layer_ids` on `linear_attention` layers.
  Accepts BF16, lossless FP8 E4M3, or 4-bit per-group affine (`embed_lookup_planes`) tables.
  Dense `qwen4` rejects PLE tables.
- **QSA indexer:** Supports `indexer_head_dim` 128 and 256, `indexer_n_heads` up to 16, `indexer_kv_heads = 1`, and `indexer_compress_ratio = 4`.
  Switches to exactness at `indexer_budget + indexer_compress_ratio - 1`.
- **Feed-forward (`qwen4moe` and `qwen4exp`):** Runs routed MoE (`MoeQKTQ`).
  Uses width-sharded TP when `moe_intermediate_size % (128 * world) == 0` unless `RADIANCE_EXPERTS_WHOLE=1`.
  Uses whole-expert EP when `num_experts % world == 0`.
- **Feed-forward (`qwen4` dense):** Runs dense SwiGLU MLP (`MlpHcKTQ`) with stacked KTQ or BF16 projections.
  Supports optional fused `silu_mul` activation quantization (`KtqAq`) and fused TP all-reduce in `HyperConn::write`.
- **Multimodal and speculation:** Preserves the 27-block BF16 vision/video tower (`VisionTower`, M-RoPE).
  Supports the 1-layer QSA MTP draft head (`MtpHcKTQ` / `MtpHcDenseKTQ`) and DFlash2 block-diffusion drafters (`ktqi_rerank` at TP1/TP2/TP4).

## Conversion Notes (`Qwen/Qwen4-35B-A3B`)

`Qwen/Qwen4-35B-A3B` places `tiktoken.model` at the checkpoint root and Hugging Face tokenizer files under `tokenizer-compat/`.
Pass both `tokenizer-compat/` paths explicitly to `rad-convert`:

```bash
rad-convert <checkpoint> \
  --recipe plugins/ktquant/recipes/qwen4-35b-a3b-ktq.recipe \
  --tokenizer <checkpoint>/tokenizer-compat/tokenizer.json \
  --chat-template <checkpoint>/tokenizer-compat/chat_template.jinja \
  --set quantization_config.quant_method=ktq \
  -o qwen4-35b-a3b-ktq.rad
```

- **DFlash2 recipe:** Pass `--draft-model <dflash2-checkpoint>` with `plugins/ktquant/recipes/qwen4-35b-a3b-ktq-df2.recipe`.
  Add `--reuse <existing.rad>` to copy trunk, PLE, and vision weights without re-quantizing.
- **Hybrid recipe:** Use `plugins/ktquant/recipes/qwen4-35b-a3b-ktq-hybrid-df2.recipe` to pair KTQ (`mad`) routed experts with rotated `i8` (`fwht128`) dense trunk and DFlash2 layers.
  This recipe also keeps `output.weight` unrotated `i8` for `logit_rerank`, HyperConn in BF16, PLE in FP8 E4M3, and vision in BF16.

## Serving Notes (`Qwen/Qwen4-35B-A3B`)

See [`examples/qwen4-35b-a3b-tp2.yaml`](../../examples/qwen4-35b-a3b-tp2.yaml) for a ready-to-use serving config:

- **Kernel order:** Prepend `libr4d_qwen4_prefill,libr4d_qwen4moe` ahead of stock `libr4d` (`"libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"`).
  See [`libr4d_qwen4_prefill`](../libr4d_qwen4_prefill/README.md) and [`libr4d_qwen4moe`](../libr4d_qwen4moe/README.md) for the exported kernels.
- **Opt-in `f32` residual stream (`f32-residual`):** Disabled by default.
  Enable it via ABI 53 YAML `plugin-options: { qwen4_ktq: { f32-residual: on } }` or `RADIANCE_Q4_F32_RESID=1` when `auto`.
  Requires `libr4d_qwen4moe.so` and BF16 HyperConn mixing weights.
  Keeps HyperConn stream `h` and gains `inj` in `f32` across all variants with deterministic prefill.
  Refuses cleanly with FP8 HyperConn mix weights or control vectors.
- **PLE table placement:** Pin FP8 E4M3 (`19.07 GiB`) and 4-bit affine (`~10.7 GiB`) PLE tables in host RAM (`ngram-placement: ram`).
  Use `ngram-placement: disk` for BF16 PLE containers (`38.15 GiB`) when pinned host RAM is limited.
- **DFlash2 replication and short-block drafting:** Multi-GPU runs (`world > 1`) with `n_embd <= 2048` replicate DFlash2 layers across ranks by default.
  Set `RADIANCE_DF2_REPL=0` to shard drafter layers instead.
  Set `draft-short-from: 4` to shorten the draft block at concurrency `c >= 4`.
- **Memory options:** Set `state-cache-dtype: f16` to halve GDN state VRAM vs `f32`.
  Set `kv-resident` and `kv-host-tokens` to stream cold KV blocks to host RAM up to 1M context.
- **TP wire:** Set `tp-wire: exact` to fuse P2P all-reduce into HyperConn write.
- **Opt-in f32 router (`f32-router`):** Disabled by default.
  Enable it via ABI 53 YAML `plugin-options: { qwen4_ktq: { f32-router: on } }` or `RADIANCE_Q4_F32_ROUTER=1` when `auto`.
  Keeps MoE router logits in `f32` through softmax and top-k selection to avoid `bf16` truncation ties.
- **2-bit MTP draft head (`mtp-draft-head-q2`):** Defaults to `on`.
  Set it via ABI 53 `plugin-options: { qwen4_ktq: { mtp-draft-head-q2: auto|on|off } }`.
  `on` uses the 2-bit MTP head, `auto` skips unreranked multi-GPU layouts, and `off` uses `lm_head`.
  Native MTP uses grouped `ngroup = hc` GemmaRMSNorm matching stock `v2.13.0`.
- **Docker flags:** Pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` for pinned host pools and `libavx` `io_uring`.

## Maturity Tier

- **Tier 1 (First Citizen):** `Qwen/Qwen4-35B-A3B` (`qwen4moe`).
  Verified on R9700 (`gfx1201`) across TP1, TP2, and TP4 on stock `stilldeadcode/radiance:2.13.0`.
  Covers DFlash2, native MTP, FP8 and 4-bit PLE, long-context needle, BF16 vision/video, and tool calls.
- **Tier 4 (WIP):** `qwen4exp` and `qwen4` (see [Plugin and Model Maturity Policy](../../CONTRIBUTING.md#plugin-and-model-maturity-policy)).

## Build and Test

```bash
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-qwen4 --target qwen4_ktq qwen4_ktq_test qwen4_ktq_claim_test libr4d_qwen4moe_host_test -j
ctest --test-dir build-qwen4 -R '^(qwen4_ktq|libr4d_qwen4moe)' -L host --output-on-failure
```

The host suite runs `qwen4_ktq_test`, `qwen4_ktq_claim_test`, and `libr4d_qwen4moe_host_test`.

## See Also

- [`libr4d_qwen4moe`](../libr4d_qwen4moe/README.md) | [`libr4d_qwen4_prefill`](../libr4d_qwen4_prefill/README.md) | [Serving Example](../../examples/qwen4-35b-a3b-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
