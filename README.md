# radiance-ktq

Out-of-tree **KTQ** (**Knapsack Trellis Quant**, knapsack DP mixed-bitrate layer allocation + trellis-coded quantization, legacy EXL3-V3 compatible) plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) on RDNA 4 (`gfx12`) GPUs.
Load prebuilt `.so` plugins directly on top of stock `stilldeadcode/radiance`, or build from source against an installed Radiance SDK prefix with zero core patches.
See the [Releases](https://codeberg.org/keptn42/radiance-ktq/releases) page for the exact stock Radiance version and Plugin ABI targeted by each release.

## Goal and Policy

This repository provides out-of-tree KTQ kernels, quantizer support, and architecture plugins for stock Radiance on consumer RDNA 4 hardware (R9700 / RX 9070):

- **KTQ (`mad`) first:** High BF16 logit accuracy per byte on Deadcode's IQR `mad` computed codebook with 1/8-step fractional bitrates, verified with full-vocabulary KL divergence and top-1 agreement against BF16.
- **Complete models:** Every published model keeps all available multimodal towers (vision, video, audio) in BF16 and keeps the best available speculation (native MTP/NextN, DFlash/DFlash2, Dragonfly-2, or N-gram).
- **100% upstream compatibility:** All plugins run cleanly alongside unmodified stock Radiance with fused RDNA 4 kernels and GPU kernel chaining. Every other model supported by mainline Radiance continues to work in its existing quantizations.
- **Stability and focus over feature creep:** Stability, performance for a curated set of supported model families, and upstream compatibility come first. We do not aim to support every model family out there. If you want to request a new model family, open an issue describing the concrete use case and what gap KTQ quantization and plugin support solve.
- **Next up (QAT and KTQ v4):** Active development covers hardening MoE kernels and models, plus testing and building support for QAT and next-generation codebooks.

## Maintainers

- **[Hero422](https://huggingface.co/Hero422):** `rad-exl3-mix`, `ktqi` kernels, QAT and next-gen codebook development and testing.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn)):** Out-of-tree monorepo, quantization pipelines, multi-architecture KTQ plugins, and releases.

## Model Support and Roadmap

Supported model families use a **4-tier model classification** from today toward `r1.0.0`.
See the [Plugin and Model Maturity Policy](CONTRIBUTING.md#plugin-and-model-maturity-policy) for tier definitions, release gates, and promotion rules:

1. **First Citizen (Mainline / Flagship):** Top priority for kernels, recipes, full release gates, and multi-card serving.
2. **Second Lane (Strong Support):** Actively maintained models with recipes, live RDNA 4 parity, and regular serving gates.
3. **Good Support:** Solid KTQ support without bespoke per-release kernel churn once stabilized.
4. **WIP (Incubator):** New or unfinished models ("it works", on-demand support) incubating toward Tier 3 or higher.

### Tier 1: First Citizen (Mainline / Flagship)

| Model Family | Models and Hugging Face | Status Today / 1.0 Aim | Plugins Used |
|---|---|---|---|
| **Core KTQ Runtime** | All KTQ / legacy EXL3-V3 containers (`ktqi` dense + MoE, `ktqi_rerank`, `embed_ktqi`/`embed_tq`, `ktqquant`) | Tier 1 -> Tier 1 | `ktqi.so`, `ktqquant.so` |
| **Qwen 4 MoE (`Qwen4-35B-A3B` + DFlash2)** | `Qwen/Qwen4-35B-A3B` (live RDNA 4 TP1/TP2/TP4 with DFlash2, native MTP, FP8 or 4-bit per-group affine PLE in RAM, BF16 Vision/Video, `libr4d_qwen4_prefill.so`, and `libr4d_qwen4moe.so`) | Tier 1 (HF release in progress) -> Tier 1 | `qwen4_ktq.so` (`qwen4moe`), `libr4d_qwen4_prefill.so`, `libr4d_qwen4moe.so`, `ktqi.so` |
| **Qwen 3.8 Dense / 27B / Ornith 9B** | [Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad), [keptn/ornith-1.5-9b-exl3](https://huggingface.co/keptn/ornith-1.5-9b-exl3), Qwen 3.5 / 3.6 / 3.8 dense | Tier 1 (Published) -> Tier 1 | `qwen35_ktq.so` (`qwen35`), `ktqi.so` |
| **Gemma 4 Dense / Edge** | [keptn/gemma4-31b-exl3](https://huggingface.co/keptn/gemma4-31b-exl3), [keptn/gemma4-12b-exl3](https://huggingface.co/keptn/gemma4-12b-exl3), Gemma 4 E4B, [keptn/nemotron-3.5-bolt-e4b-exl3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) | Tier 1 (Published) -> Tier 1 | `gemma4_ktq.so` (dense/edge), `ktqi.so` |

### Tier 2: Second Lane (Strong Support)

| Model Family | Models and Hugging Face | Status Today / 1.0 Aim | Plugins Used |
|---|---|---|---|
| **Ling / Bailing MoE** | [keptn/ling-3.0-flash-sante-exl3](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3), Ling 3.1 Air VL, Ling 3.2 (BF16 WMMA MLA prefill + `a8g128` + MTP) | Tier 2 (Published) -> Tier 2 | `bailing_ktq.so`, `libr4d_bailing.so`, `ktqi.so` |
| **Gemma 4 `26B-A4B` MoE (+ DFlash)** | [keptn/gemma-4-26b-a4b-exl3](https://huggingface.co/keptn/gemma-4-26b-a4b-exl3) with BF16 Vision/Video and DFlash | Tier 2 (Published) -> Tier 2 | `gemma4_ktq.so` (MoE), `ktqi.so` |
| **MedGemma 2 (`26B-A4B`, `E4B`)** | MedGemma 2 `26B-A4B` MoE and `E4B` on the Gemma 4 architecture | Tier 2 -> Tier 2 | `gemma4_ktq.so`, `ktqi.so` |
| **Gemma 4 `E2B`** | Gemma 4 `E2B` edge model | Tier 2 -> Tier 2 | `gemma4_ktq.so`, `ktqi.so` |

### Tier 3 & Tier 4: Good Support and WIP Incubator

New or unfinished models incubate in **Tier 4 (WIP)** ("it works", on-demand support) before promoting to **Tier 3 (Good Support)** for `r1.0.0`:

| Model Family | Models and Hugging Face | Status Today / 1.0 Aim | Plugins Used |
|---|---|---|---|
| **Tencent Hy4-flash (+ Dragonfly-2)** | [keptn/hy4-flash-exl3](https://huggingface.co/keptn/hy4-flash-exl3) with BF16 Vision/Video and Dragonfly-2 | Tier 4 (WIP) -> Tier 3 (Good Support) | `hyv4flash.so`, `libr4d_hy4flash.so`, `ktqi.so` |
| **Ricursive / Ripple 65B** | Ricursive Ripple 65B Preview (verified on stock `v2.9.0` TP2/TP4 with DFlash2, 64K needle, and prefill ladder) | Tier 3 (Good Support) -> Tier 3 | `ricursive_ktq.so`, `libr4d_ricursive.so`, `ktqi.so` |
| **Nemotron-H (Bolt 74B-A9B)** | Nemotron 3.5 Bolt 74B-A9B (note: Bolt E4B is Gemma 4 edge under Tier 1) | Tier 4 (WIP) -> Tier 3 (Good Support; optional Tier 2 if a clear long-context Mamba use case emerges) | `nemotronh_ktq.so`, `ktqi.so` |
| **Qwen 4 Exp / Dense** | Qwen3.8-Flash-Next (`qwen4exp`), Qwen 4 dense (`qwen4`) | Tier 4 (WIP, no public KTQ checkpoint yet) -> Tier 4 | `qwen4_ktq.so` (`qwen4exp`, `qwen4`), `libr4d_qwen4moe.so`, `ktqi.so` |
| **DeepSeek-V4.1-Flash** | DeepSeek-V4.1-Flash KTQ + `iq4_nl` Engram + `mxfp4` DSpark (community-contributed TP8 support by `@Nunze`) | Tier 4 (WIP) -> Tier 4 | `deepseek41_ktq.so`, `ktqi.so` |

### Outside the 4 Model Tiers

- **Maintenance / Legacy:** `qwen35moe` (Qwen 3.5 MoE / Ornith 1.5 35B-A3B inside `qwen35_ktq.so`) stays buildable in passive maintenance only, with no active quantization or release-gate lane.
- **Experimental Engine Features:** Opt-in or incubating engine capabilities (`PP2xTP2` pipeline-parallelism tracks, protected BF16 outlier experts in `MoeQKTQ`, and `moe-h-a8: on` / `KTQI_MOE_H_A8=1`) are tracked separately from model tiers.
- **Out of Scope:** Standalone embedding and cross-encoder reranker models remain on stock Radiance BF16/FP8 (`ktqi_rerank` and `embed_ktqi` exist strictly for LLM token embeddings and speculative reranking).

## Quick Start

> **Release note:** `main` targets stock Radiance `v2.9.0` (Plugin ABI 50, `radiance-ktq-*` tarballs and `kernels/ktqi.so`).
> If you stay on Radiance `v2.8.0`, see the [README at tag `ktq-2.8.0-r0.6.5`](https://codeberg.org/keptn42/radiance-ktq/src/tag/ktq-2.8.0-r0.6.5/README.md).

### Option A: Prebuilt release tarball (`gfx1201`) with stock Docker or local Radiance

Download the latest release tarball (`radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz`) from the [Releases](https://codeberg.org/keptn42/radiance-ktq/releases) page and match `<radiance-version>` to the Radiance release noted there:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz \
  --strip-components=1 -C ./oot-plugins
```

Mount `./oot-plugins` directly into unmodified `stilldeadcode/radiance:<radiance-version>` and prepend `/plugins` to `RADIANCE_HOME`:

```bash
# Verify all OOT + stock plugins load cleanly
docker run --rm --entrypoint rad-info \
  -v "$(pwd)/oot-plugins:/plugins:ro" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  stilldeadcode/radiance:<radiance-version> --plugins
```

For a local Radiance installation, prepend `./oot-plugins` to your stock `RADIANCE_HOME`:

```bash
RADIANCE_HOME="$(pwd)/oot-plugins:/opt/radiance/share/radiance" \
  radiance --config examples/gemma4-31b-tp2.yaml
```

### Option B: Docker overlay image on `stilldeadcode/radiance`

The stock `stilldeadcode/radiance` image is a minimal runtime-only container (no CMake, bash, or ROCm/HIP SDK).
`Dockerfile.overlay` layers the prebuilt release tarball (or an unpacked plugin directory) onto `stilldeadcode/radiance:<radiance-version>` and sets `RADIANCE_HOME=/opt/radiance-ktq-home:/opt/radiance/share/radiance`:

```bash
# Build directly from the downloaded release tarball
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=radiance-ktq-<release-tag>-linux-x86_64-gfx1201.tar.gz \
  -t radiance-ktq:latest .

# Or build from an unpacked ./oot-plugins directory
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=oot-plugins \
  -t radiance-ktq:latest .

# Verify all plugins in the overlay image
docker run --rm --entrypoint rad-info radiance-ktq:latest --plugins
```

To compile from source inside a Radiance SDK builder image instead, use [`Dockerfile.build`](Dockerfile.build) (see [`docs/BUILD.md`](docs/BUILD.md)).

### Option C: One-command build from source (local Radiance SDK)

```bash
./install.sh --prefix <radiance-sdk-prefix> --home ~/.local/share/radiance
```

`install.sh` verifies the installed Radiance Plugin ABI, detects ROCm `gfx12` targets, builds and tests all plugins, installs them into `RADIANCE_HOME`, links missing stock plugins, and runs `rad-info --plugins`.

Copy a serving config from [`examples/`](examples/README.md) and launch stock `radiance`:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-31b-tp2.yaml
```

## Plugins

| Plugin | Role | Models and Tier |
|---|---|---|
| `kernels/ktqi.so` | RDNA 4 (`gfx12`) KTQ dense (129-row A8/AQ v10 with `psplit`, `JOIN`/`JOIN3` fractional loads, 8 KiB LDS `mad_gemv`, fused `swiglu_clamped` and Gemma 4 sandwich norm, KS slab, INT8 VERIFY per model, 0-spill `gemmd` `(6,6)`), MoE (`moe_ktq_gate_up` / `up` / `down`, `moe_ktq_down_gather`, 4-class `_mod4` ETP ops, smooth decode K-split, `MT=1 DBUF`, density-aware 128/512-expert tuning, ABI 50 `plugin-options:`, optional protected BF16 outlier experts), GPU kernel chaining, rerank, embeddings, and dual-read support for legacy `exl3i` containers | Core Runtime (Tier 1) |
| `kernels/libr4d_bailing.so` | RDNA 4 (`gfx12`) Bailing / Ling delta kernel plugin: BF16 WMMA `mla_expand_paged` and `mla_expand_rows` (`0` spills, `0` scratch), lifting long-context MLA prefill by up to `2.38x` at `116k` context | Ling / Bailing MoE (Tier 2) |
| `kernels/libr4d_hy4flash.so` | Pure RDNA 4 (`gfx12`) Hy4-flash delta kernel plugin (`12` schemas / `19` kernel rows, `0` stock overrides, `11 MiB` uncompressed; stock `v2.9.0` `libr4d.so` + `libavx.so` serve MLA sink, Engram, iHC, DFly2, vision, and disk-backed per-row `embed_lookup_q`) | Hy4-flash (Tier 4 -> Tier 3) |
| `kernels/libr4d_ricursive.so` | Minimal RDNA 4 (`gfx12`) Ripple-65B delta kernel plugin (`attn_paged` / `attn_paged_qrow` `h128_gqa10` with SWA interior fast path, `dflash_conv` `t4_g16_bf16` + fused MXFP4 conv/actq, `valres_lerp`, chained vectorized `swiglu_clamped_bf16`, chain cap 64) | Ripple 65B Preview (Tier 3) |
| `kernels/libr4d_qwen4moe.so` | Pure RDNA 4 (`gfx12`) Qwen4 delta kernel plugin (`5` schemas / `7` kernel rows, `0` stock overrides: `qsa_score_bf16_h16` for `9..16` indexer heads and chained TP1/TP2 BF16 HyperConn MoE-gather/AR junctions; stock `v2.9.0` `libr4d.so` serves base QSA, `qsa_work_bkey_tail`, DFlash2 fused convs, and `hc_write`/`hc_read`/`hc_write_read`) | Qwen4-35B-A3B (Tier 1), Qwen4 dense/exp (Tier 4) |
| `kernels/libr4d_qwen4_prefill.so` | RDNA 4 (`gfx12`) Qwen4 prefill delta kernel plugin: zero-LDS `BQ=2` (`gqa=8`, TP1/TP2) and `BQ=4` (`gqa=4`, TP4) sparse QSA `attn_paged_gate_had_quant` with symmetric lockstep block-table merge, `global_load_tr_b128` int8 V loads, and fused sigmoid gate + FWHT128 + int8 quant epilogue (`0` spills, `0` scratch, `0` waterfalls) | Qwen4-35B-A3B (Tier 1) |
| `quantizers/ktqquant.so` | `ktqi` (plus legacy `exl3i` alias) importer for `rad-convert`, codebook stamp checks, and model recipes | Core Runtime (Tier 1) |
| `architectures/qwen35_ktq.so` | Multi-claim Qwen3.5 / 3.6 / 3.8 dense (`qwen35`) and routed MoE (`qwen35moe`) KTQ plugin with MTP / DFlash / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, control vectors, and vision tower | Qwen 3.5-3.8 dense, Ornith 1.5 9B (Tier 1); `qwen35moe` (Maintenance / Legacy) |
| `architectures/gemma4_ktq.so` | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE (width-sharded TP + `SideOps`) KTQ with control vectors, vision, and audio towers | Gemma 4 31B / 12B / E4B, Bolt E4B (Tier 1); 26B-A4B, MedGemma 2, E2B (Tier 2) |
| `architectures/bailing_ktq.so` | Ling-3.0 / LingSante / Ling-3.2 hybrid KDA + MLA + MoE KTQ with fused KDA qkv/f/g, `moe_ktq_down_gather`, `kv_only` MTP prefill skip, KTQ shared experts, TP2 fusion, MTP, control vectors, and vision tower | Ling / Bailing MoE (Tier 2) |
| `architectures/nemotronh_ktq.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_ktq_up`) KTQ with control vectors | Nemotron 3.5 Bolt 74B-A9B (Tier 4 -> Tier 3) |
| `architectures/nemotron35_embed_ktq.so` | Nemotron-3.5-Embed / Rerank (`mistral3`) bidirectional KTQ retrieval (`TP1`, zero KV cache, `a8g128` AQ prefill, BF16 Pixtral vision tower) | Nemotron-3.5-Embed & Rerank 1B/8B (Tier 4 / WIP) |
| `architectures/hyv4flash.so` | Tencent Hy4-flash KTQ MoE (`shared_side` overlap), sparse MLA, Engram (RAM + disk), Dragonfly-2, control vectors, and vision tower | Hy4-flash (Tier 4 -> Tier 3) |
| `architectures/ricursive_ktq.so` | Ricursive Ripple-65B-Preview KTQ dense (80-layer 4:1 hybrid sliding/full NoPE gated attention, PeriNorm, `valres_lerp`, clamped SwiGLU, DFlash2, TP2/TP4 rerank, control vectors) | Ripple 65B Preview (Tier 3) |
| `architectures/qwen4_ktq.so` | Multi-claim Qwen4 MoE (`qwen4moe`), Qwen4-Exp (`qwen4exp`), and Qwen4 dense (`qwen4`) KTQ plugin (hybrid GDN/QSA, HyperConn, `--prefill-span`, FP8 or 4-bit per-group affine PLE in RAM, native MTP and DFlash2 with `ktqi_rerank`, BF16 vision/video tower, control vectors) | Qwen4-35B-A3B (Tier 1); Qwen3.8-Flash-Next, Qwen4 dense (Tier 4) |
| `architectures/deepseek41_ktq.so` | DeepSeek-V4.1-Flash KTQ architecture plugin (4-class `_mod4` ETP MoE, mixed GGUF + KTQ container support, native `mxfp4a8` DSpark drafter, Engram, BF16 vision tower) | DeepSeek-V4.1-Flash (Tier 4 WIP, community) |

> **Hy4-flash on stock Radiance `v2.9.0`:** `hyv4flash.so` and `libr4d_hy4flash.so` run Hy4-flash KTQ and legacy EXL3-V3 weights out of the box on unmodified stock Radiance `v2.9.0`, including BF16 vision, native Jinja chat template (`str.format()`, thinking, and tool calls), DFly2 speculation, and both `ngram-placement: ram` and `ngram-placement: disk` (stock `libavx.so` per-row `RowScale` direct I/O). See [`plugins/hyv4flash_ktq/README.md`](plugins/hyv4flash_ktq/README.md) and [`examples/hy4-flash-tp2.yaml`](examples/hy4-flash-tp2.yaml).

## Documentation

- [Build, CMake Options, Tests, and Packaging (`docs/BUILD.md`)](docs/BUILD.md)
- [Runtime and Tuning Environment Variables (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)
- [Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [Security Policy (`SECURITY.md`)](SECURITY.md)
- [Conversion Recipe Index (`plugins/ktqquant/recipes/README.md`)](plugins/ktqquant/recipes/README.md)
- [Historical KTQ Dense Kernel Performance Notes (PR #53, `docs/PERFORMANCE.md`)](docs/PERFORMANCE.md)
- [Stock Radiance Feature Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md)
- [Legacy Debt Cleanup and Ownership Plan (`docs/CLEANUP_AND_OWNERSHIP.md`)](docs/CLEANUP_AND_OWNERSHIP.md)
- [Ready-to-Use Serving Examples (`examples/README.md`)](examples/README.md)
- Plugin guides: [`ktqi`](plugins/ktqi/README.md), [`ktqquant`](plugins/ktqquant/README.md), [`libr4d_bailing`](plugins/libr4d_bailing/README.md), [`hyv4flash`](plugins/hyv4flash_ktq/README.md), [`libr4d_hy4flash`](plugins/libr4d_hy4flash/README.md), [`ricursive_ktq`](plugins/ricursive_ktq/README.md), [`libr4d_ricursive`](plugins/libr4d_ricursive/README.md), [`qwen4_ktq`](plugins/qwen4_ktq/README.md), [`libr4d_qwen4moe`](plugins/libr4d_qwen4moe/README.md), [`libr4d_qwen4_prefill`](plugins/libr4d_qwen4_prefill/README.md), [`qwen35_ktq`](plugins/qwen35_ktq/README.md), [`gemma4_ktq`](plugins/gemma4_ktq/README.md), [`bailing_ktq`](plugins/bailing_ktq/README.md), [`nemotronh_ktq`](plugins/nemotronh_ktq/README.md), [`nemotron35_embed_ktq`](plugins/nemotron35_embed_ktq/README.md), [`deepseek41_ktq`](plugins/deepseek41_ktq/README.md)

## Credits and Acknowledgments

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance inference engine, plugin ABI, out-of-tree SDK, and stock model architectures.
- **[Deadcode](https://codeberg.org/StillDeadcode) (`mad` codebook and `iqr_gemv_kernel`)**: Solo author of the computed `mad` codebook and byte-sum `iqr_gemv_kernel` decode form designed for Radiance IQR.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Dylan Johnston](https://github.com/Dyluhn) ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0)**: Foundational EXL3 MoE op contract, host reference, device kernel design, and `MoeQ` wiring.
- **[Hero422](https://codeberg.org/Hero422) ([Hugging Face](https://huggingface.co/Hero422), [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: EXL3-V3 `mad` quantization stack (`rad-exl3-mix`), foundational RDNA 4 dense kernels and performance optimizations, initial `exl3i`/`mad` MoE port, `exl3quant` importer base, and Qwen 3.5 dense plugin.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: External Hy4-flash plugin and HIP kernel foundation (adapted to OOT and KTQ by keptn42), initial `qwen35_exl3` skeleton, and upstream draft-coupling and GPU kernel-chaining foundations.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn))**: Out-of-tree plugin monorepo and KTQ architecture, RDNA 4 MoE kernel extensions and optimizations, and multi-architecture MoE plugins (Qwen 4, Qwen 3.5 MoE, Gemma 4, Hy4-flash, Ling, Nemotron-H).

For the complete project contributor list (maintainers, code/review contributors, bug reporters, and upstream foundations), see [CONTRIBUTORS.md](CONTRIBUTORS.md). For individual fixes, kernel optimizations, and bug reports per release, see [CHANGELOG.md](CHANGELOG.md).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
