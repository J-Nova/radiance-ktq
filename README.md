# radiance-ktq

**KTQuant** - Made of bits and pixels.
A quantization and inference research project by Hero and keptn42
[Hugging Face](https://huggingface.co/ktquant) | [Radiance KTQ Plugins](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq)

[Releases](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq/releases) | [Quantization Tooling](https://git.radiance.stilldeadco.de/ktquant/ktq-tooling) | [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro)

Out-of-tree **KTQ** (**Knapsack Trellis Quant**) plugins for unmodified stock [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) on AMD RDNA 4 (`gfx12`) GPUs.
`main` targets stock Radiance **`v2.13.0`** (**Plugin ABI 53**) with zero core patches, full BF16 multimodal towers, speculative decoding, and backward compatibility with legacy EXL3-V3 `.rad` containers.

## Quick Start

### 1. Prebuilt Release Tarball (`gfx1201`)

Download `radiance-ktq-<ver>-r<rev>-linux-x86_64-gfx1201.tar.gz` (for example `radiance-ktq-2.13.0-r0.7.10-linux-x86_64-gfx1201.tar.gz`) from [Releases](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq/releases), unpack it, and prepend it to `RADIANCE_HOME`:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-ktq-2.13.0-r0.7.10-linux-x86_64-gfx1201.tar.gz --strip-components=1 -C ./oot-plugins

# Docker (mount plugins onto unmodified stock Radiance):
docker run --rm --entrypoint rad-info \
  -v "$(pwd)/oot-plugins:/plugins:ro" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  stilldeadcode/radiance:2.13.0 --plugins

# Local Radiance installation:
RADIANCE_HOME="$(pwd)/oot-plugins:/opt/radiance/share/radiance" \
  radiance --config examples/museglimmer-1.5-30b-tp2.yaml
```

### 2. Docker Overlay or Source Build

Build a custom overlay image with `Dockerfile.overlay`, or compile from source against a Radiance `v2.13.0` SDK:

```bash
./install.sh --prefix /path/to/radiance-sdk --home ~/.local/share/radiance
```

See [docs/BUILD.md](docs/BUILD.md) for full CMake, Docker, and ROCm build instructions.

## Supported Models

New KTQ releases publish under [huggingface.co/ktquant](https://huggingface.co/ktquant). Existing models remain live under their current links until migrated. Models use four support tiers toward `r1.0.0` (see [CONTRIBUTING.md](CONTRIBUTING.md#plugin-and-model-maturity-policy)).

| Tier | Model Family | Highlights and Prebuilt Quants | Serving Config |
|---|---|---|---|
| **Tier 1** | **NemoChonk `95B` & `422B`** | [NemoChonk-Nano-95B](https://huggingface.co/ktquant/nemochonk-nano-95B-a7b-preview-ktq) and Flash-422B (TP1/2/4/8, coupled MTP, up to 1M ctx) | [TP2 1M](examples/nemochonk-nano-tp2-1m.yaml), [Flash TP4](examples/nemochonk-flash-422b-tp4-tiered.yaml) |
| **Tier 1** | **Qwen 4 MoE** | [Qwen4-35B-A3B](https://huggingface.co/keptn/qwen4-35b-a3b-ktq) (TP1/2/4, DFlash2, MTP, RAM PLE, BF16 Vision/Video) | [TP2](examples/qwen4-35b-a3b-tp2.yaml), [TP1](examples/qwen4-35b-a3b-tp1.yaml) |
| **Tier 1** | **Gemma 4 Dense & Edge** | [Gemma 4 31B](https://huggingface.co/keptn/gemma4-31b-exl3), [Gemma 4 12B](https://huggingface.co/keptn/gemma4-12b-exl3), [Bolt E4B](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3), [MedGemma 2 E4B](https://huggingface.co/keptn/medgemma-2-e4b-ktq) (Vision, Video, Audio, MTP) | [31B TP2](examples/gemma4-31b-tp2.yaml), [12B TP1](examples/gemma4-12b-tp1.yaml) |
| **Tier 1** | **Qwen 3.8 Dense / Ornith 9B** | [Qwen 3.8 27B](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad), Qwen 3.5-3.8 dense, Ornith 9B (BF16 Vision/Video) | [TP2](examples/qwen35-dense-tp2.yaml) |
| **Tier 2** | **Muse Glimmer 1.5 `30B`** | [Muse-Glimmer-1.5-30B](https://huggingface.co/ktquant/muse-glimmer-1.5-30b-ktq) (TP1/2/4, BF16 Vision, padded KTQ head, DFlash2) | [TP2](examples/museglimmer-1.5-30b-tp2.yaml), [TP1](examples/museglimmer-1.5-30b-tp1.yaml) |
| **Tier 2** | **Gemma 4 `26B-A4B` MoE** | [Gemma 4 26B-A4B](https://huggingface.co/keptn/gemma-4-26b-a4b-ktq) and [MedGemma 2 26B-A4B](https://huggingface.co/keptn/medgemma-2-26b-a4b-ktq) (TP1/2, DFlash, Vision/Video) | [TP2](examples/gemma4-26b-a4b-tp2.yaml) |
| **Tier 2** | **Ling / Bailing MoE** | [Ling 3.0](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3), [Ling 3.1 Air VL](https://huggingface.co/keptn/lingsante-3.1-air-vl-ktq), [Ling 3.2 Air](https://huggingface.co/keptn/ling-3.2-air-ktq) (KDA + MLA + MTP, Vision) | [TP2](examples/ling-air-vl-tp2.yaml) |
| **Tier 3** | **Tencent Hy4 / Hy4.1-flash** | [Hy4-flash](https://huggingface.co/keptn/hy4-flash-exl3) and Hy4.1-flash (TP2/4, `i8` KV, lossless `ktq_eblock` Engram, DFly2.1, Vision) | [Hy4.1 TP4](examples/hy4.1-flash-tp4.yaml), [Hy4 TP4](examples/hy4-flash-tp4.yaml) |
| **Tier 3** | **Ripple-65B-Preview** | [Ripple-65B-Preview](https://huggingface.co/keptn/ripple-65b-preview-ktq) (TP2/4, DFlash2) | [TP2](examples/ripple-65b-tp2.yaml) |
| **Tier 3** | **Nemotron-H `74B-A9B`** | Nemotron 3.5 Bolt 74B-A9B (Mamba-2 + Latent MoE + LiLiCorr + RADIO) | [TP2](examples/nemotronh-tp2.yaml) |
| **Tier 4** | **DeepSeek-V4.1-Flash** | DeepSeek-V4.1-Flash KTQ + GGUF Engram + MXFP4 DSpark (TP8) | [TP8](examples/deepseek-v4.1-flash-tp8.yaml) |
| **Tier 4** | **Qwen 4 Exp / Dense** | Qwen3.8-Flash-Next (`qwen4exp`) and Qwen 4 dense (`qwen4`) | [Examples](examples/README.md) |
| **Tier 4** | **Nemotron-3.5 `8B` Trio** | Embed, Rerank (`mistral3`, Pixtral vision), and Decision (`ministral3` + `/v1/systemone`) | [Embed](examples/nemotron35-embed-8b-tp1.yaml), [Rerank](examples/nemotron35-rerank-8b-tp1.yaml), [Decision](examples/nemotron35-decision-8b-tp1.yaml) |

Outside the four tiers: `qwen35moe` (legacy compatibility in `qwen35_ktq.so`), opt-in experimental engine work (`exp/pp2xtp2`), and small encoder-only BERT models (use stock Radiance BF16/FP8).

## Plugins

The release tarball ships **24 plugins** (`11` RDNA 4 kernel libraries, `1` importer, and `12` architecture plugins).

| Plugin | Role | Tier |
|---|---|---|
| [`kernels/ktqi.so`](plugins/ktqi/README.md) | Core RDNA 4 KTQ dense, MoE, activation quantizer, rerank, and embedding kernels | Tier 1 |
| [`kernels/ktqi_heph.so`](plugins/ktqi_heph/README.md) | Kernels for routed experts stored as HEPH records (MXFP4 weights as trellis labels, 2 to 4 bits a weight) | Tier 4 |
| [`kernels/libr4d_nemochonk.so`](plugins/libr4d_nemochonk/README.md) | NemoChonk-Nano and Flash-422B RDNA 4 delta kernels | Tier 1 |
| [`kernels/libr4d_qwen4_prefill.so`](plugins/libr4d_qwen4_prefill/README.md) | Qwen 4 zero-LDS sparse QSA prefill kernel | Tier 1 |
| [`kernels/libr4d_qwen4moe.so`](plugins/libr4d_qwen4moe/README.md) | Qwen 4 delta kernels (16-head QSA score, HyperConn junctions, opt-in f32 router/residual) | Tier 1 / 4 |
| [`kernels/libr4d_gemma4.so`](plugins/libr4d_gemma4/README.md) | Gemma 4 delta kernels (TP2/TP4 AR-sandwich, sandwich norms, WMMA attention, logits) | Tier 1 |
| [`kernels/libr4d_museglimmer.so`](plugins/libr4d_museglimmer/README.md) | Muse Glimmer delta kernels (QK-norm/RoPE/KV, gated attention, sandwich norms, logits) | Tier 2 |
| [`kernels/libr4d_bailing.so`](plugins/libr4d_bailing/README.md) | Ling / Bailing delta kernels (fused grouped sigmoid router GEMM + top-k scatter) | Tier 2 |
| [`kernels/libr4d_hy4flash.so`](plugins/libr4d_hy4flash/README.md) | Hy4 / Hy4.1-flash delta kernels (DSA, i8 latent KV, QSA select, AR iHC junctions) | Tier 3 |
| [`kernels/libr4d_ricursive.so`](plugins/libr4d_ricursive/README.md) | Ripple-65B delta kernels (`gqa10` attention, fused DFlash2 conv, `valres_lerp`, SwiGLU) | Tier 3 |
| [`kernels/libr4d_deepseek41.so`](plugins/libr4d_deepseek41/README.md) | DeepSeek-V4.1-Flash delta kernels (8-rank mHC, fused KV, GGML pair, MXFP4, sparse walk) | Tier 4 |
| [`quantizers/ktqquant.so`](plugins/ktquant/README.md) | `rad-convert` KTQ importer (`ktqi`, `ktq_hpack`, `ktq_eblock`) and conversion recipes | Tier 1 |
| [`architectures/nemochonk_ktq.so`](plugins/nemochonk_ktq/README.md) | NemoChonk-Nano-95B and Flash-422B architecture plugin | Tier 1 |
| [`architectures/qwen4_ktq.so`](plugins/qwen4_ktq/README.md) | Qwen 4 MoE (`qwen4moe`), Exp (`qwen4exp`), and dense (`qwen4`) architecture plugin | Tier 1 / 4 |
| [`architectures/gemma4_ktq.so`](plugins/gemma4_ktq/README.md) | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE architecture plugin | Tier 1 / 2 |
| [`architectures/qwen35_ktq.so`](plugins/qwen35_ktq/README.md) | Qwen 3.5-3.8 dense (`qwen35`) and legacy MoE (`qwen35moe`) architecture plugin | Tier 1 / Legacy |
| [`architectures/museglimmer_ktq.so`](plugins/museglimmer_ktq/README.md) | Meta Muse Glimmer 1.0 / 1.5 30B architecture plugin | Tier 2 |
| [`architectures/bailing_ktq.so`](plugins/bailing_ktq/README.md) | InclusionAI Ling 3.0 / 3.1 Air VL / 3.2 architecture plugin | Tier 2 |
| [`architectures/hyv4flash.so`](plugins/hyv4flash_ktq/README.md) | Tencent Hy4-flash and Hy4.1-flash architecture plugin | Tier 3 |
| [`architectures/ricursive_ktq.so`](plugins/ricursive_ktq/README.md) | Ricursive Ripple-65B-Preview architecture plugin | Tier 3 |
| [`architectures/nemotronh_ktq.so`](plugins/nemotronh_ktq/README.md) | NVIDIA Nemotron-H / Bolt 74B-A9B architecture plugin | Tier 3 |
| [`architectures/deepseek41_ktq.so`](plugins/deepseek41_ktq/README.md) | DeepSeek-V4.1-Flash architecture plugin | Tier 4 |
| [`architectures/nemotron35_embed_ktq.so`](plugins/nemotron35_embed_ktq/README.md) | Nemotron-3.5-Embed and Rerank (`mistral3`) architecture plugin | Tier 4 |
| [`architectures/nemotron35_decision_ktq.so`](plugins/nemotron35_decision_ktq/README.md) | Nemotron-3.5-Decision-8B (`ministral3`) architecture plugin | Tier 4 |

## Documentation

- **Getting Started:** [Build Guide](docs/BUILD.md) | [Serving Examples](examples/README.md) | [Conversion Recipes](plugins/ktquant/recipes/README.md)
- **Reference:** [Plugin Options and Env Vars](docs/ENVIRONMENT.md) | [Stock `v2.13.0` Parity Matrix](docs/FEATURE_PARITY.md) | [Glossary](docs/GLOSSARY.md)
- **Contributing and Operations:** [Contributing and Tier Policy](CONTRIBUTING.md) | [CI and Release Automation](docs/AUTOMATION.md) | [Security Policy](SECURITY.md) | [Quantization Tooling (`ktq-tooling`)](https://git.radiance.stilldeadco.de/ktquant/ktq-tooling)

## Credits and License

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) contributors**: Radiance inference engine, plugin ABI, out-of-tree SDK, stock architectures, computed `mad` codebook, and byte-sum `iqr_gemv_kernel`.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Dylan Johnston](https://github.com/Dyluhn) ([Hugging Face](https://huggingface.co/Dyluhn), [radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0)**: Foundational EXL3 MoE op contract, host reference, device kernel design, `MoeQ` wiring, and Apache-2.0 `ktq_eblock` lossless BF16 Engram codec.
- **[Hero422](https://codeberg.org/Hero422) ([Hugging Face](https://huggingface.co/Hero422), [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: EXL3-V3 `mad` quantization stack, foundational RDNA 4 dense kernels and optimizations, initial `ktqi` MoE port, `ktqquant` importer base, and Qwen 3.5 dense plugin.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: Hy4-flash plugin and HIP kernel foundation, initial `qwen35_exl3` skeleton, and upstream draft-coupling and GPU kernel-chaining foundations.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/ktquant))**: Out-of-tree plugin monorepo, KTQ architecture, RDNA 4 MoE and delta kernel plugins, and multi-architecture KTQ plugins.

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the full contributor directory and [CHANGELOG.md](CHANGELOG.md) for per-release credits.
Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

**KTQuant** - Made of bits and pixels.
A quantization and inference research project by Hero and keptn42
[Hugging Face](https://huggingface.co/ktquant) | [Radiance KTQ Plugins](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq)
