# hyv4flash_ktq

Output plugin: `architectures/hyv4flash_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

Out-of-tree architecture plugin for **Tencent Hy4-flash** and **Hy4.1-flash** (Tier 3: Good Support).
Registers `("hyv4flash", "ktq")` and legacy `("hyv4flash", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, under plugin name `hyv4flash_ktq`.
There is deliberately no empty-`""` catch-all claim: unquantized IQ-R / plain BF16 models are served by the built-in `hyv4flash.so`, so this plugin does not shadow it under `RADIANCE_HOME`.
The legacy `"exl3"` claim emits a deprecation note and is scheduled for removal in `r0.9.0`.

## Capabilities

- **KTQ trunk and LM head:** Serves `ktqi` (`cub` `K4.5..K8.0` and `mad` `K0.125..K8.0`) trunk linears across layer 0 dense MLP, MLA projections, compressed indexer projections, latent MoE `latent_in`/`latent_out`, and `shared_experts`, with `fp8g128`, `a8g128`, and `f16` activation paths, `hyv4flash_ktq` kernel-options survey (`int8_verify` up to `5.1` bpw), shared single-read input rotation (`KtqNtPrep` and `KtqAq` including `sigmoid_mul` on `attn.out` and `KtqAq` on `ffn_latent_out`), and fused `silu_mul` + Hadamard rotation on `down` projections. Supports sharded natural-order (`r16 == 0`) `ktqi` `output.weight` across TP1, TP2, and TP4 (`120832 / world` aligns to 128 on all three), replicated R16 `output.weight` at TP>1 via `ktqi_dense` row spans plus `all_gather`, optional 128-row padded heads (`ktq.head_pad` / `ktq.head_pad_rows`), and full backward compatibility with BF16, FP8, `i8`, and `IQR` containers.
- **Attention, prefill tail compaction, and KV cache:** Serves sparse and sliding-window gated MLA with a compressed indexer. Supports stock `TailLayout` (`prefill_tail` / `prefill_tail_anchors`) final-layer anchor compaction, TP4 row-sharded DSA indexer prefill (`RADIANCE_DSA_ROW_SHARD`, default on at `world=4`, `S=1`, `M >= 128`), `ar_rmsnorm_ihc_junction` up to `M=128` at TP4, bounded 8 MiB `prefetch_beside` (`RADIANCE_KTQ_PREFETCH_KB`, temporal `cub`/BF16/`i8` only by default), `--kv-cache-dtype i8` (rotated 8-bit sparse latent KV cache), and `bf16` (`kv_fp8_ok = 0`, matching stock Radiance `v2.13.0`; `libr4d_hy4flash` serves `i8` and `bf16` KV kernels only, so `--kv-cache-dtype fp8` is refused in favor of `i8`).
- **Routed MoE:** Serves KTQ (`cub` and `mad` codebooks) routed experts via `ktqi.so`, width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` or `RADIANCE_EXPERTS_WHOLE=1` selects whole-expert EP). Wires `xp_next` router-input prefetch across consecutive MoE layers, `moe_ktq_down_gather` fused prefill gather, and tiered placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`).
- **Engram tables:** Supports BF16, FP8 E4M3, affine plane, `ktq_hpack`, and `ktq_eblock` tables. Hy4.1-flash disables the E4M3 row round trip (`engram_fp8_embedding=0`). Defaults `RADIANCE_HY4_ENGRAM_EPS=f32` and disk read-ahead on (`RADIANCE_HY4_ENGRAM_AHEAD=0` disables read-ahead). Configure `ktq_eblock` placement with `-o engram-placement=disk|ram|vram` (`plugin-options: engram-placement:`) or `RADIANCE_KTQ_EBLOCK_PLACEMENT`.
- **Speculation and multimodal:** Supports DFly2 (Hy4-flash) and DFly2.1 (Hy4.1-flash) block drafters, including `ktqi` (`cub` and `mad`) DFly2/DFly2.1 projections (`fusion`, `attn_*`, `ffn_*`, `logit_correction.{gate,up,down,out}_proj`), DFly2.1 `q_split_rope`, `silu_mul_split`, and single-launch `logits_gemm_k128_scale_add_topk` (when `correct_out` is BF16), `ktqi` padded and R16-replicated trunk `output.weight` reuse, and `ktqi_rerank` candidate rescoring (skipped on DFly2.1 where `enable_lc` adds `lc_delta`). Keeps native BF16 vision and video (`mm-max-patches: 0` disables vision to save VRAM) and CAST v3 control vectors.
- **Engine contracts:** Sets `RAD_ARCH_MULTI_INSTANCE`, `chain_pays = RAD_CHAIN_ALWAYS`, `ar_slots_bounded = 1`, `kv_fp8_ok = 0`, `kv_stream_ok = 1`, `control_vector_ok = 1`, `shape_probe_ok = 1`, and `pf_weight` support.

## Quick Launch (TP2 on Stock Radiance `v2.13.0`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml) and [`examples/hy4-flash-tp4.yaml`](../../examples/hy4-flash-tp4.yaml):

```bash
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

## Build and Test

See the [Build Guide](../../docs/BUILD.md) for SDK setup, and run the host suite:

```bash
cmake -S . -B build-hy4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-hy4 --target hyv4flash_ktq hyv4flash_test hyv4flash_claim_test libr4d_hy4flash_host_test -j
ctest --test-dir build-hy4 -R '^(hyv4flash|libr4d_hy4flash)' -L host --output-on-failure
```

The host suite runs `hyv4flash_test`, `hyv4flash_claim_test`, and `libr4d_hy4flash_host_test`.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)) and **Deadcode and the radiance contributors**.
KTQ integration, whole-expert placement, Hy4.1-flash support, and stock Radiance `v2.13.0` ABI 53 out-of-tree adaptation by **keptn42**.

## See Also

- [`libr4d_hy4flash`](../libr4d_hy4flash/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
