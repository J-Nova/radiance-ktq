# ricursive_ktq

Output plugin: `architectures/ricursive_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

KTQ architecture plugin (`mad` codebook) for `RicursiveForCausalLM` ([Ripple-65B-Preview KTQ](https://huggingface.co/keptn/ripple-65b-preview-ktq)) and its 5-layer `DFlash2DraftModel` drafter.
It supports TP1, TP2, and TP4 and registers `("ricursive", "ktq")` and legacy `("ricursive", "exl3")`.

## Architecture

- **Engine contracts:** Uses `RAD_ARCH_MULTI_INSTANCE`, `RAD_ARCH_CLAIM_NO_IMPORTS`, shape probing, level-2 chaining (`RAD_CHAIN_ALWAYS`), control vectors, and `bf16` or `i8` KV caches.
- **Embeddings:** Scales `embed_lookup` by `embed_scale` before seeding the value residual stream.
- **Hybrid 80-layer trunk:** Interleaves 4:1 `sliding_attention` (NeoX RoPE) and `full_attention` (NoPE) with PeriNorm RMSNorm, per-head Q/K RMSNorm, value-residual blending, full-precision `attn_gate`, and clamped SwiGLU (`ffn_clamp_threshold = 20.0`).
- **DFlash2 drafter:** Runs a 5-layer drafter (4 sliding layers with window 4096 and 1 full NoPE layer capped at 16384), 4-tap grouped convolution, and `block_size = 16`. Set `plugin-options: { ricursive_ktq: { df2-repl: on } }` (or `RADIANCE_DF2_REPL=1` when `auto`) to replicate drafter projections across TP ranks.
- **Chat format:** Extracts `<think>` reasoning blocks (`RAD_CHAT_THINK_FROM_PROMPT`). OpenAI Hermes `tools=[...]` parsing awaits upstream chat template support.

## Serving

Start from [`examples/ripple-65b-tp2.yaml`](../../examples/ripple-65b-tp2.yaml) for TP2 serving.
Load `libr4d_ricursive` ahead of stock `libr4d` when specifying `server.kernels`:

```yaml
server:
  kernels: "libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

See [docs/BUILD.md](../../docs/BUILD.md) for SDK setup and full build options.

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-ricursive --target ricursive_ktq ricursive_ktq_test ricursive_ktq_claim_test libr4d_ricursive_host_test -j
ctest --test-dir build-ricursive -R '^(ricursive_ktq|libr4d_ricursive)' -L host --output-on-failure
```

The host suite runs `ricursive_ktq_test`, `ricursive_ktq_claim_test`, and `libr4d_ricursive_host_test`.

## Provenance

Derived from **Deadcode and the radiance contributors**' `arch/common` framework, with Ricursive KTQ and DFlash2 integration by **keptn42** and **rkcth**.

## See Also

- [`libr4d_ricursive`](../libr4d_ricursive/README.md) | [Serving Example](../../examples/ripple-65b-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
