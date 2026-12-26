# hyv4flash_ktq

Output plugin: `architectures/hyv4flash.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

Out-of-tree architecture plugin for **Tencent Hy4-flash** and **Hy4.1-flash** (Tier 3: Good Support).
Registers `("hyv4flash", "")`, `("hyv4flash", "ktq")`, and legacy `("hyv4flash", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`.
The empty `""` claim keeps compatibility with legacy Hy4-flash KTQ containers and stock BF16/FP8/MXFP4 imports.
The legacy `"exl3"` claim emits a deprecation note and is scheduled for removal in `r0.9.0`.

## Capabilities

- **KTQ trunk and LM head:** Serves `ktqi` (`cub` `K4.5..K8.0` and `mad` `K0.125..K8.0`) trunk linears across layer 0 dense MLP, MLA projections, latent MoE `latent_in`/`latent_out`, and `shared_experts`, with `fp8g128`, `a8g128`, and `f16` activation paths, shared single-read input rotation (`KtqNtPrep` and `KtqAq` `form="f16"`), and fused `silu_mul` + Hadamard rotation on `down` projections. Supports sharded natural-order (`r16 == 0`) `ktqi` `output.weight` across TP1, TP2, and TP4 (`120832 / world` aligns to 128 on all three), optional 128-row padded heads (`ktq.head_pad` / `ktq.head_pad_rows`), and full backward compatibility with BF16, FP8, `i8`, and `IQR` containers.
- **Attention and KV cache:** Serves sparse and sliding-window gated MLA with a compressed indexer. Supports `--kv-cache-dtype fp8` (`kv_fp8_ok = 1`), `--kv-cache-dtype i8` (rotated 8-bit sparse latent KV cache), and `bf16`.
- **Routed MoE:** Serves KTQ (`cub` and `mad` codebooks) routed experts via `ktqi.so`, width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` or `RADIANCE_EXPERTS_WHOLE=1` selects whole-expert EP). Supports tiered placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`).
- **Engram tables:** Supports BF16, FP8 E4M3, affine plane, `ktq_hpack`, and `ktq_eblock` tables. Hy4.1-flash disables the E4M3 row round trip (`engram_fp8_embedding=0`). Defaults `RADIANCE_HY4_ENGRAM_EPS=f32` and disk read-ahead on (`RADIANCE_HY4_ENGRAM_AHEAD=0` disables read-ahead). Configure `ktq_eblock` placement with `plugin-options: engram-placement:` (`disk` or `ram`) or `RADIANCE_KTQ_EBLOCK_PLACEMENT`.
- **Speculation and multimodal:** Supports DFly2 (Hy4-flash) and DFly2.1 (Hy4.1-flash) block drafters, including `ktqi` (`cub` and `mad`) DFly2/DFly2.1 projections (`fusion`, `attn_*`, `ffn_*`, `logit_correction.{gate,up,down,out}_proj`), `ktqi` trunk `output.weight` reuse, and `ktqi_rerank` candidate rescoring. Keeps native BF16 vision and video (`mm-max-patches: 0` disables vision to save VRAM) and CAST v3 control vectors.
- **Engine contracts:** Sets `RAD_ARCH_MULTI_INSTANCE`, `chain_pays = RAD_CHAIN_ALWAYS`, `ar_slots_bounded = 1`, `kv_fp8_ok = 1`, `kv_stream_ok = 1`, `control_vector_ok = 1`, `shape_probe_ok = 1`, and `pf_weight` support.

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
cmake --build build-hy4 --target hyv4flash hyv4flash_test hyv4flash_claim_test libr4d_hy4flash_host_test -j
ctest --test-dir build-hy4 -R '^(hyv4flash|libr4d_hy4flash)' -L host --output-on-failure
```

The host suite runs `hyv4flash_test`, `hyv4flash_claim_test`, and `libr4d_hy4flash_host_test`.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)) and **Deadcode and the radiance contributors**.
KTQ integration, whole-expert placement, Hy4.1-flash support, and stock Radiance `v2.13.0` ABI 53 out-of-tree adaptation by **keptn42**.

## See Also

- [`libr4d_hy4flash`](../libr4d_hy4flash/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
