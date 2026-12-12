# radiance-ktq

Out-of-tree **KTQ** (**Knapsack Trellis Quant**) plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) on AMD RDNA 4 (`gfx12`) GPUs.
KTQ combines knapsack dynamic-programming bitrate allocation with trellis-coded quantization (`mad` codebook, legacy EXL3-V3 compatible).
Load prebuilt `.so` plugins on top of stock `stilldeadcode/radiance`, or build from source against an installed Radiance SDK prefix with zero core patches.
Check [Releases](https://codeberg.org/keptn42/radiance-ktq/releases) for the Radiance version and Plugin ABI targeted by each tag.

## Policy and Focus

This repository provides out-of-tree KTQ kernels, quantizer support, and architecture plugins for consumer RDNA 4 GPUs (R9700 / RX 9070):

- **KTQ (`mad`) accuracy:** Uses Deadcode's computed `mad` codebook in 1/8-bit fractional steps, verified by full-vocabulary KL divergence and top-1 agreement against BF16.
- **Complete models:** Keeps all available multimodal towers (vision, video, audio) in BF16 and keeps the best available speculation (native MTP/NextN, DFlash/DFlash2, Dragonfly-2, or N-gram).
- **Upstream compatibility:** Runs alongside unmodified stock Radiance with fused RDNA 4 kernels and GPU kernel chaining. Stock models keep working unchanged.
- **Focused scope:** Prioritizes stability and speed for curated model families over broad unmaintained coverage. Open an issue with a concrete use case to propose a new family.
- **Next milestones:** Harden MoE kernels and models, then add QAT and next-generation codebooks.

## Maintainers

- **[Hero422](https://huggingface.co/Hero422):** `rad-exl3-mix`, `ktqi` kernels, QAT, and next-gen codebooks.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn)):** Out-of-tree monorepo, quantization pipelines, architecture plugins, and releases.

## Model Support Tiers

Models follow a **4-tier maturity policy** toward `r1.0.0`.
See [CONTRIBUTING.md](CONTRIBUTING.md#plugin-and-model-maturity-policy) for tier definitions, release gates, and promotion rules.

### Tier 1: First Citizen (Mainline / Flagship)

| Model Family | Models and Hugging Face | Status / 1.0 Aim | Plugins |
|---|---|---|---|
| **Core KTQ Runtime** | All KTQ and legacy EXL3-V3 containers (`ktqi` dense + MoE, `ktqi_rerank`, `embed_ktqi`/`embed_tq`, `ktqquant`) | Tier 1 -> Tier 1 | `ktqi.so`, `ktqquant.so` |
| **Qwen 4 MoE (`Qwen4-35B-A3B`)** | `Qwen/Qwen4-35B-A3B` (TP1/TP2/TP4, DFlash2, native MTP, FP8/4-bit PLE in RAM, BF16 Vision/Video) | Tier 1 -> Tier 1 | `qwen4_ktq.so`, `libr4d_qwen4_prefill.so`, `libr4d_qwen4moe.so`, `ktqi.so` |
| **Qwen 3.8 Dense / Ornith 9B** | [Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad), [keptn/ornith-1.5-9b-exl3](https://huggingface.co/keptn/ornith-1.5-9b-exl3), Qwen 3.5-3.8 dense | Tier 1 -> Tier 1 | `qwen35_ktq.so` (`qwen35`), `ktqi.so` |
| **Gemma 4 Dense / Edge** | [keptn/gemma4-31b-exl3](https://huggingface.co/keptn/gemma4-31b-exl3), [keptn/gemma4-12b-exl3](https://huggingface.co/keptn/gemma4-12b-exl3), Gemma 4 E4B, [keptn/nemotron-3.5-bolt-e4b-exl3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) | Tier 1 -> Tier 1 | `gemma4_ktq.so`, `ktqi.so` |

### Tier 2: Second Lane (Strong Support)

| Model Family | Models and Hugging Face | Status / 1.0 Aim | Plugins |
|---|---|---|---|
| **Ling / Bailing MoE** | [keptn/ling-3.0-flash-sante-exl3](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3), Ling 3.1 Air VL, Ling 3.2 (WMMA MLA prefill + `a8g128` + MTP) | Tier 2 -> Tier 2 | `bailing_ktq.so`, `libr4d_bailing.so`, `ktqi.so` |
| **Gemma 4 `26B-A4B` MoE** | [keptn/gemma-4-26b-a4b-exl3](https://huggingface.co/keptn/gemma-4-26b-a4b-exl3) (BF16 Vision/Video + DFlash) | Tier 2 -> Tier 2 | `gemma4_ktq.so`, `ktqi.so` |
| **MedGemma 2** | MedGemma 2 `26B-A4B` MoE and `E4B` | Tier 2 -> Tier 2 | `gemma4_ktq.so`, `ktqi.so` |
| **Gemma 4 `E2B`** | Gemma 4 `E2B` edge model | Tier 2 -> Tier 2 | `gemma4_ktq.so`, `ktqi.so` |

### Tier 3 & Tier 4: Good Support and WIP Incubator

| Model Family | Models and Hugging Face | Status / 1.0 Aim | Plugins |
|---|---|---|---|
| **Ricursive / Ripple 65B** | Ricursive Ripple 65B Preview (verified on `v2.9.0` TP2/TP4 with DFlash2, 64K needle, and prefill ladder) | Tier 3 -> Tier 3 | `ricursive_ktq.so`, `libr4d_ricursive.so`, `ktqi.so` |
| **Tencent Hy4-flash** | [keptn/hy4-flash-exl3](https://huggingface.co/keptn/hy4-flash-exl3) (BF16 Vision/Video + Dragonfly-2) | Tier 4 -> Tier 3 | `hyv4flash.so`, `libr4d_hy4flash.so`, `ktqi.so` |
| **Nemotron-H (`74B-A9B`)** | Nemotron 3.5 Bolt 74B-A9B (Bolt E4B is Gemma 4 under Tier 1) | Tier 4 -> Tier 3 | `nemotronh_ktq.so`, `ktqi.so` |
| **Qwen 4 Exp / Dense** | Qwen3.8-Flash-Next (`qwen4exp`), Qwen 4 dense (`qwen4`) | Tier 4 -> Tier 4 | `qwen4_ktq.so`, `libr4d_qwen4moe.so`, `ktqi.so` |
| **DeepSeek-V4.1-Flash** | DeepSeek-V4.1-Flash KTQ + `iq4_nl` Engram + `mxfp4` DSpark (community TP8 by `@Nunze`) | Tier 4 -> Tier 4 | `deepseek41_ktq.so`, `ktqi.so` |

### Outside the 4 Model Tiers

- **Maintenance / Legacy:** `qwen35moe` (Qwen 3.5 MoE / Ornith 1.5 35B-A3B in `qwen35_ktq.so`) stays buildable without active quantization or release gates.
- **Experimental Engine Features:** Opt-in engine features (`PP2xTP2`, protected BF16 outlier experts, `moe-h-a8: on` / `KTQI_MOE_H_A8=1`) are tracked separately.
- **Out of Scope:** Standalone embedding and cross-encoder reranker models remain on stock Radiance BF16/FP8.

## Quick Start

> **Target:** `main` targets unmodified stock Radiance `v2.9.0` (Plugin ABI 50).
> For Radiance `v2.8.0`, see tag [`ktq-2.8.0-r0.6.5`](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.8.0-r0.6.5/README.md).

### Option A: Prebuilt Release Tarball (`gfx1201`)

Download `radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz` from [Releases](https://codeberg.org/keptn42/radiance-ktq/releases) and unpack it:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz \
  --strip-components=1 -C ./oot-plugins
```

Mount `./oot-plugins` into unmodified `stilldeadcode/radiance:<radiance-version>` and prepend `/plugins` to `RADIANCE_HOME`:

```bash
docker run --rm --entrypoint rad-info \
  -v "$(pwd)/oot-plugins:/plugins:ro" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  stilldeadcode/radiance:<radiance-version> --plugins
```

For a local installation, prepend `./oot-plugins` to your stock `RADIANCE_HOME`:

```bash
RADIANCE_HOME="$(pwd)/oot-plugins:/opt/radiance/share/radiance" \
  radiance --config examples/gemma4-31b-tp2.yaml
```

### Option B: Docker Overlay Image

`Dockerfile.overlay` layers a release tarball or unpacked directory onto `stilldeadcode/radiance:<radiance-version>` and sets `RADIANCE_HOME=/opt/radiance-ktq-home:/opt/radiance/share/radiance`:

```bash
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz \
  -t radiance-ktq:latest .

docker run --rm --entrypoint rad-info radiance-ktq:latest --plugins
```

To compile from source inside a Radiance SDK builder image, use [`Dockerfile.build`](Dockerfile.build) (see [`docs/BUILD.md`](docs/BUILD.md)).

### Option C: Build From Source (Local Radiance SDK)

```bash
./install.sh --prefix <radiance-sdk-prefix> --home ~/.local/share/radiance
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-31b-tp2.yaml
```

`install.sh` checks Plugin ABI 50, detects `gfx12` targets, builds and tests all plugins, links stock plugins, and runs `rad-info --plugins`.

## Plugins

| Plugin | Role | Tier |
|---|---|---|
| `kernels/ktqi.so` | RDNA 4 (`gfx12`) KTQ dense (AQ v10, `JOIN`/`JOIN3`, 8 KiB LDS MAD GEMV, KS slab, INT8 verify, 0-spill `gemmd`) and MoE (`gate_up`/`up`/`down`/`down_gather`/`_mod4`, ABI 50 `plugin-options:`, chaining, rerank, embeddings, legacy `exl3i` read) | Tier 1 |
| `kernels/libr4d_bailing.so` | BF16 WMMA `mla_expand_paged` and `mla_expand_rows` (`0` spills, up to `2.38x` faster long-context Ling MLA prefill) | Tier 2 |
| `kernels/libr4d_hy4flash.so` | Hy4-flash delta kernels (`12` ops / `19` rows, `0` stock overrides, `11 MiB`) | Tier 4 -> 3 |
| `kernels/libr4d_ricursive.so` | Ripple-65B delta kernels (`h128_gqa10` attention, 4-tap `dflash_conv`, `valres_lerp`, chained `swiglu_clamped_bf16`) | Tier 3 |
| `kernels/libr4d_qwen4moe.so` | Qwen4 delta kernels (`5` ops / `7` rows, `0` stock overrides: 16-head `qsa_score` and chained BF16 HyperConn junctions) | Tier 1 / 4 |
| `kernels/libr4d_qwen4_prefill.so` | Zero-LDS `BQ=2` (`gqa=8`) and `BQ=4` (`gqa=4`) sparse QSA `attn_paged_gate_had_quant` prefill (`0` spills/scratch/waterfalls) | Tier 1 |
| `quantizers/ktqquant.so` | `ktqi` (and legacy `exl3i`) `rad-convert` importer, codebook stamp checks, and model recipes | Tier 1 |
| `architectures/qwen35_ktq.so` | Qwen 3.5-3.8 dense (`qwen35`) and legacy MoE (`qwen35moe`) with MTP/DFlash/DFlash2, F16 GDN state, rerank, control vectors, vision | Tier 1 / Legacy |
| `architectures/gemma4_ktq.so` | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE with control vectors, vision, and audio | Tier 1 / 2 |
| `architectures/bailing_ktq.so` | Ling 3.0 / 3.1 Air VL / 3.2 hybrid KDA + MLA + MoE with fused KDA, `down_gather`, MTP, control vectors, vision | Tier 2 |
| `architectures/nemotronh_ktq.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_ktq_up`) with LiLiCorr and control vectors | Tier 4 -> 3 |
| `architectures/nemotron35_embed_ktq.so` | Nemotron-3.5-Embed / Rerank (`mistral3`) bidirectional KTQ retrieval (`TP1`, zero KV cache, `a8g128` AQ prefill, BF16 Pixtral vision) | Tier 4 (WIP) |
| `architectures/hyv4flash.so` | Tencent Hy4-flash KTQ MoE, sparse MLA, Engram (RAM + disk), Dragonfly-2, control vectors, native `v2.9.0` vision/chat | Tier 4 -> 3 |
| `architectures/ricursive_ktq.so` | Ripple-65B-Preview KTQ dense (80L 4:1 sliding/full NoPE, PeriNorm, `valres_lerp`, DFlash2, control vectors) | Tier 3 |
| `architectures/qwen4_ktq.so` | Qwen4 MoE (`qwen4moe`), Qwen4-Exp (`qwen4exp`), and dense (`qwen4`) with GDN/QSA, HyperConn, PLE in RAM, MTP/DFlash2, vision/video | Tier 1 / 4 |
| `architectures/deepseek41_ktq.so` | DeepSeek-V4.1-Flash KTQ (`_mod4` ETP, mixed GGUF + KTQ, `mxfp4a8` DSpark, Engram, vision) | Tier 4 (WIP) |

## Documentation

- [Build, CMake Options, Tests, and Packaging (`docs/BUILD.md`)](docs/BUILD.md)
- [Runtime Environment Variables (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)
- [Release Automation and CI (`docs/AUTOMATION.md`)](docs/AUTOMATION.md)
- [Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [Feature Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md)
- [Cleanup and Ownership Plan (`docs/CLEANUP_AND_OWNERSHIP.md`)](docs/CLEANUP_AND_OWNERSHIP.md)
- [Conversion Recipes (`plugins/ktqquant/recipes/README.md`)](plugins/ktqquant/recipes/README.md)
- [Serving Examples (`examples/README.md`)](examples/README.md)
- [Historical Kernel Notes (PR #53, `docs/PERFORMANCE.md`)](docs/PERFORMANCE.md)
- [Security Policy (`SECURITY.md`)](SECURITY.md)
- [Experimental PP2xTP2 Pipeline Parallelism (`docs/PP2XTP2.md`)](docs/PP2XTP2.md)
- Plugin guides: [`ktqi`](plugins/ktqi/README.md), [`ktqquant`](plugins/ktqquant/README.md), [`libr4d_bailing`](plugins/libr4d_bailing/README.md), [`hyv4flash`](plugins/hyv4flash_ktq/README.md), [`libr4d_hy4flash`](plugins/libr4d_hy4flash/README.md), [`ricursive_ktq`](plugins/ricursive_ktq/README.md), [`libr4d_ricursive`](plugins/libr4d_ricursive/README.md), [`qwen4_ktq`](plugins/qwen4_ktq/README.md), [`libr4d_qwen4moe`](plugins/libr4d_qwen4moe/README.md), [`libr4d_qwen4_prefill`](plugins/libr4d_qwen4_prefill/README.md), [`qwen35_ktq`](plugins/qwen35_ktq/README.md), [`gemma4_ktq`](plugins/gemma4_ktq/README.md), [`bailing_ktq`](plugins/bailing_ktq/README.md), [`nemotronh_ktq`](plugins/nemotronh_ktq/README.md), [`nemotron35_embed_ktq`](plugins/nemotron35_embed_ktq/README.md), [`deepseek41_ktq`](plugins/deepseek41_ktq/README.md)

## Credits and Acknowledgments

- **[Deadcode](https://codeberg.org/StillDeadcode) and [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors:** Inference engine, plugin ABI, out-of-tree SDK, stock architectures, computed `mad` codebook, and byte-sum `iqr_gemv_kernel`.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT):** EXL3 trellis wire format and Hadamard reference decoder specification.
- **[Dylan Johnston](https://github.com/Dyluhn) ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0):** EXL3 MoE op contract, host reference, device kernel design, and `MoeQ` wiring.
- **[Hero422](https://codeberg.org/Hero422) ([Hugging Face](https://huggingface.co/Hero422), [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix)):** EXL3-V3 `mad` quantization stack, RDNA 4 dense kernels, initial MoE port, `exl3quant` importer base, and Qwen 3.5 dense plugin.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)):** Hy4-flash plugin and HIP kernel foundation, initial `qwen35_exl3` skeleton, and upstream draft-coupling and chaining foundations.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn)):** Out-of-tree monorepo, KTQ architecture, RDNA 4 MoE kernel optimizations, and multi-architecture plugins.

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for all contributors and [CHANGELOG.md](CHANGELOG.md) for per-release credits.

## License

Licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
