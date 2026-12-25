# radiance-ktq

Out-of-tree **KTQ** (**Knapsack Trellis Quant**, `mad` codebook in 1/8-bit steps) plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) on AMD RDNA 4 (`gfx12`) GPUs.
`main` targets stock Radiance **`v2.13.0`** (**Plugin ABI 53**) with zero core patches, BF16 multimodal towers, speculative decoding, and unbounded GPU kernel chaining (legacy EXL3-V3 `.rad` containers load unchanged).
See [Releases](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq/releases) for prebuilt `gfx1201` tarballs matching each Radiance version.

## Quick Start

### Option A: Prebuilt Release Tarball (`gfx1201`)

Download `radiance-ktq-<version>-linux-x86_64-gfx1201.tar.gz` from [Releases](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq/releases), unpack it, and prepend it to `RADIANCE_HOME`:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-ktq-<version>-linux-x86_64-gfx1201.tar.gz --strip-components=1 -C ./oot-plugins

# Docker (bind-mount onto unmodified stock Radiance):
docker run --rm --entrypoint rad-info \
  -v "$(pwd)/oot-plugins:/plugins:ro" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  stilldeadcode/radiance:2.13.0 --plugins

# Local Radiance installation:
RADIANCE_HOME="$(pwd)/oot-plugins:/opt/radiance/share/radiance" \
  radiance --config examples/qwen4-35b-a3b-tp2.yaml
```

### Option B: Docker Overlay Image

```bash
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=radiance-ktq-<version>-linux-x86_64-gfx1201.tar.gz \
  -t radiance-ktq:2.13.0 .
docker run --rm --entrypoint rad-info radiance-ktq:2.13.0 --plugins
```

### Option C: Build From Source (Radiance `v2.13.0` SDK)

```bash
./install.sh --prefix /path/to/radiance-sdk --home ~/.local/share/radiance
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/qwen4-35b-a3b-tp2.yaml
```

## Model Support Tiers

Models use four support tiers toward `r1.0.0` (see [CONTRIBUTING.md](CONTRIBUTING.md#plugin-and-model-maturity-policy) for tier rules and delta-kernel policy):

| Tier | Model Family | Supported Models and Capabilities | Plugins |
|---|---|---|---|
| **Tier 1** | **Qwen 4 MoE** | [qwen4-35b-a3b](https://huggingface.co/keptn/qwen4-35b-a3b-ktq) (TP1/2/4, DFlash2, MTP, RAM PLE, BF16 Vision/Video) | `qwen4_ktq`, `libr4d_qwen4_prefill`, `libr4d_qwen4moe`, `ktqi` |
| **Tier 1** | **Qwen 3.8 Dense / Ornith 9B** | [qwen3.8-27b](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad), [ornith-1.5-9b](https://huggingface.co/keptn/ornith-1.5-9b-exl3), Qwen 3.5-3.8 dense | `qwen35_ktq`, `ktqi` |
| **Tier 1** | **Gemma 4 Dense / Edge / MoE & MedGemma 2** | [gemma4-31b](https://huggingface.co/keptn/gemma4-31b-exl3), [gemma4-12b](https://huggingface.co/keptn/gemma4-12b-exl3), [gemma-4-26b-a4b](https://huggingface.co/keptn/gemma-4-26b-a4b-exl3), [nemotron-3.5-bolt-e4b](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3), MedGemma 2 (`26B-A4B`, `E4B`), Gemma 4 `E4B` / `E2B` | `gemma4_ktq`, `libr4d_gemma4`, `ktqi` |
| **Tier 1** | **Mistral / NemoChonk `95B` & `422B`** | NemoChonk-Nano-95B-A7B and NemoChonk-Flash-422B-A24B hybrid KTQ-v1 + Ragged-KTQ-v1 + MXFP4 + coupled 2-bit MTP (TP2/TP4/TP8) | `nemochonk_ktq`, `libr4d_nemochonk`, `ktqi` |
| **Tier 2** | **Meta Muse Glimmer 1.0 / 1.5 30B** | Muse Glimmer 1.5 / 1.0 30B dense KTQ, BF16 vision tower, DFlash2 / DFlash1 | `museglimmer_ktq`, `libr4d_museglimmer`, `ktqi` |
| **Tier 2** | **Ling / Bailing MoE** | [ling-3.0-flash-sante](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3), [ling-3.1-air-vl](https://huggingface.co/keptn/lingsante-3.1-air-vl-ktq), [ling-3.2-air](https://huggingface.co/keptn/ling-3.2-air-ktq) (KDA + MLA + MTP, Vision) | `bailing_ktq`, `libr4d_bailing`, `ktqi` |
| **Tier 3** | **Tencent Hy4-flash** | [hy4-flash](https://huggingface.co/keptn/hy4-flash-exl3) (TP2/TP4, `i8` KV, Engram RAM/disk, DFly2, BF16 Vision/Video) | `hyv4flash`, `libr4d_hy4flash`, `ktqi` |
| **Tier 4** | **Ricursive / Ripple 65B** | [ripple-65b-preview](https://huggingface.co/keptn/ripple-65b-preview-ktq) (TP2/TP4, DFlash2) | `ricursive_ktq`, `libr4d_ricursive`, `ktqi` |
| **Tier 4** | **Nemotron-H `74B-A9B`** | Nemotron 3.5 Bolt 74B-A9B (Mamba-2 + Latent MoE + LiLiCorr + RADIO) | `nemotronh_ktq`, `ktqi` |
| **Tier 4** | **DeepSeek-V4.1-Flash** | DeepSeek-V4.1-Flash KTQ + GGUF Engram + `mxfp4` DSpark (TP8) | `deepseek41_ktq`, `libr4d_deepseek41`, `ktqi` |
| **Tier 4** | **Qwen 4 Exp / Dense** | Qwen3.8-Flash-Next (`qwen4exp`), Qwen 4 dense (`qwen4`) | `qwen4_ktq`, `libr4d_qwen4moe`, `ktqi` |
| **Tier 4** | **Nemotron-3.5 Embed / Rerank** | Nemotron-3.5-Embed and Rerank 1B/8B (`mistral3`, TP1, BF16 Pixtral) | `nemotron35_embed_ktq`, `ktqi` |
| **Tier 4** | **Nemotron-3.5 Decision 8B** | Nemotron-3.5-Decision-8B (`ministral3`, TP1, bidirectional single-pass logits + `/v1/systemone` proxy) | `nemotron35_decision_ktq`, `ktqi` |

- **Outside the 4 tiers:** `qwen35moe` (Legacy in `qwen35_ktq.so`); opt-in experimental features (`PP2xTP2` on branch `exp/pp2xtp2`, protected BF16 experts); small encoder-only BERT embedders/rerankers (use stock Radiance BF16/FP8).

## Plugins

| Plugin | Role | Tier |
|---|---|---|
| [`kernels/ktqi.so`](plugins/ktqi/README.md) | RDNA 4 (`gfx12`) KTQ dense, MoE, activation quantizer, rerank, and embedding kernels | Tier 1 |
| [`kernels/libr4d_qwen4_prefill.so`](plugins/libr4d_qwen4_prefill/README.md) | RDNA 4 zero-LDS paired/quad-row sparse QSA prefill kernel for Qwen 4 | Tier 1 |
| [`kernels/libr4d_qwen4moe.so`](plugins/libr4d_qwen4moe/README.md) | Qwen 4 delta kernels (16-head `qsa_score`, chained BF16 HyperConn junctions, opt-in f32 router/residual) | Tier 1 / 4 |
| `kernels/libr4d_nemochonk.so` | NemoChonk-Nano and Flash-422B RDNA 4 delta kernels (F32 WMMA, sparse MQA `h256`, fused GDP, wide-resid TP2/TP4/TP8, sigmoid router, MXFP4 decode) | Tier 1 |
| `kernels/libr4d_gemma4.so` | Gemma 4 RDNA 4 delta kernels (chained TP2 AR-sandwich, fused RMSNorm+INT8 quant, attention, logits, elementwise ops) | Tier 1 |
| [`kernels/libr4d_museglimmer.so`](plugins/libr4d_museglimmer/README.md) | Muse Glimmer RDNA 4 delta kernels (chained QK-norm/RoPE/KV, sigmoid gate, sandwich norms, TP2/TP4 AR-sandwich, BF16 rerank) | Tier 2 |
| [`kernels/libr4d_bailing.so`](plugins/libr4d_bailing/README.md) | Ling / Bailing delta kernel plugin (chained fused grouped sigmoid router GEMM + top-k scatter; stock `libr4d` provides MLA expand on `v2.12.0`) | Tier 2 |
| [`kernels/libr4d_hy4flash.so`](plugins/libr4d_hy4flash/README.md) | Hy4-flash delta kernels (16-head/i8 DSA, i8 latent KV, QSA select, 2-rank AR iHC junctions) | Tier 3 |
| [`kernels/libr4d_ricursive.so`](plugins/libr4d_ricursive/README.md) | Ripple-65B delta kernels (`gqa10` paged/SWA attention, fused 4-tap DFlash2 conv+FP8 quant, `valres_lerp`, chained SwiGLU) | Tier 4 |
| [`kernels/libr4d_deepseek41.so`](plugins/libr4d_deepseek41/README.md) | DeepSeek-V4.1-Flash RDNA 4 delta kernels (8-rank mHC collectives, fused KV, GGML pair, MXFP4, sparse fast, router, DSpark walk) | Tier 4 |
| [`quantizers/ktqquant.so`](plugins/ktquant/README.md) | `rad-convert` KTQ importer, codebook stamp validator, and conversion recipes | Tier 1 |
| [`architectures/qwen4_ktq.so`](plugins/qwen4_ktq/README.md) | Qwen 4 MoE (`qwen4moe`), Exp (`qwen4exp`), and dense (`qwen4`) architecture plugin | Tier 1 / 4 |
| [`architectures/qwen35_ktq.so`](plugins/qwen35_ktq/README.md) | Qwen 3.5-3.8 dense (`qwen35`) and legacy MoE (`qwen35moe`) architecture plugin | Tier 1 / Legacy |
| [`architectures/gemma4_ktq.so`](plugins/gemma4_ktq/README.md) | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE architecture plugin | Tier 1 |
| `architectures/nemochonk_ktq.so` | NemoChonk-Nano-95B and Flash-422B hybrid KTQ-v1 + Ragged-KTQ-v1 + MXFP4 + coupled MTP architecture plugin | Tier 1 |
| [`architectures/museglimmer_ktq.so`](plugins/museglimmer_ktq/README.md) | Meta Muse Glimmer 1.0 / 1.5 30B dense KTQ, BF16 vision, and DFlash2 architecture plugin | Tier 2 |
| [`architectures/bailing_ktq.so`](plugins/bailing_ktq/README.md) | InclusionAI Ling 3.0 / 3.1 Air VL / 3.2 hybrid KDA + MLA + MoE architecture plugin | Tier 2 |
| [`architectures/hyv4flash.so`](plugins/hyv4flash_ktq/README.md) | Tencent Hy4-flash / Hy4.1-flash MoE, Engram (`ktq_eblock`), DFly2 / DFly2.1, and vision architecture plugin | Tier 3 |
| [`architectures/ricursive_ktq.so`](plugins/ricursive_ktq/README.md) | Ricursive Ripple-65B-Preview dense + DFlash2 architecture plugin | Tier 4 |
| [`architectures/nemotronh_ktq.so`](plugins/nemotronh_ktq/README.md) | NVIDIA Nemotron-H / Bolt 74B-A9B hybrid Mamba-2 + Latent MoE architecture plugin | Tier 4 |
| [`architectures/deepseek41_ktq.so`](plugins/deepseek41_ktq/README.md) | DeepSeek-V4.1-Flash `_mod4` ETP, mixed GGUF + KTQ, and DSpark architecture plugin | Tier 4 |
| [`architectures/nemotron35_embed_ktq.so`](plugins/nemotron35_embed_ktq/README.md) | Nemotron-3.5-Embed / Rerank (`mistral3`) bidirectional KTQ retrieval plugin | Tier 4 |
| [`architectures/nemotron35_decision_ktq.so`](plugins/nemotron35_decision_ktq/README.md) | Nemotron-3.5-Decision-8B (`ministral3`) bidirectional KTQ single-pass decision plugin | Tier 4 |

## Documentation

- **Build and Serving:** [Build and Packaging (`docs/BUILD.md`)](docs/BUILD.md) | [Serving Examples (`examples/README.md`)](examples/README.md) | [Conversion Recipes (`plugins/ktquant/recipes/README.md`)](plugins/ktquant/recipes/README.md) | [Plugin Options and Env Vars (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)
- **Architecture and Features:** [Stock `v2.13.0` Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md) | [Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- **Project and Operations:** [Contributing and Tiers (`CONTRIBUTING.md`)](CONTRIBUTING.md) | [CI and Release Automation (`docs/AUTOMATION.md`)](docs/AUTOMATION.md) | [Quantization and Eval Tooling (`keptn42/ktq-tooling`)](https://codeberg.org/keptn42/ktq-tooling) | [Security Policy (`SECURITY.md`)](SECURITY.md)

## Credits and License

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance inference engine, plugin ABI, out-of-tree SDK, and stock model architectures.
- **[Deadcode](https://codeberg.org/StillDeadcode) (`mad` codebook and `iqr_gemv_kernel`)**: Solo author of the computed `mad` codebook and byte-sum `iqr_gemv_kernel` decode form designed for Radiance IQR.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Dylan Johnston](https://github.com/Dyluhn) ([Hugging Face](https://huggingface.co/Dyluhn), [radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0)**: Foundational EXL3 MoE op contract, host reference, device kernel design, `MoeQ` wiring, and the Apache-2.0 `ktq_eblock` lossless BF16 Engram block codec.
- **[Hero422](https://codeberg.org/Hero422) ([Hugging Face](https://huggingface.co/Hero422), [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: EXL3-V3 `mad` quantization stack (`rad-exl3-mix`), foundational RDNA 4 dense kernels and performance optimizations, initial `ktqi`/`mad` MoE port, `ktqquant` importer base, and Qwen 3.5 dense plugin.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: External Hy4-flash plugin and HIP kernel foundation (adapted to OOT and KTQ by keptn42), initial `qwen35_exl3` skeleton, and upstream draft-coupling and GPU kernel-chaining foundations.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn))**: Out-of-tree plugin monorepo and KTQ architecture, RDNA 4 MoE kernel extensions and delta kernel plugins, and multi-architecture KTQ plugins (Qwen 4, Qwen 3.5-3.8, Gemma 4, NemoChonk, Muse Glimmer, Ling, Hy4-flash, Ripple-65B, Nemotron-H, Nemotron-3.5 Embed/Decision).

For the complete project contributor list (maintainers, code/review contributors including [@C_Tamas](https://codeberg.org/C_Tamas), [@eddie168](https://codeberg.org/eddie168), [@Nunze](https://codeberg.org/Nunze), [@rkcth](https://codeberg.org/rkcth), and [@Sergey7210](https://codeberg.org/Sergey7210), bug reporters, and upstream foundations), see [CONTRIBUTORS.md](CONTRIBUTORS.md). For individual fixes, kernel optimizations, and bug reports per release, see [CHANGELOG.md](CHANGELOG.md).

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

**KTQuant** - Made of bits and pixels.
A quantization and inference research project by Hero and keptn42
[Hugging Face](https://huggingface.co/ktquant) | [Radiance KTQ Plugins](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq)
