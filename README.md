# radiance-exl3-oot

Out-of-tree EXL3 plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) on RDNA 4 (`gfx12`) GPUs.
Load prebuilt `.so` plugins directly on top of stock `stilldeadcode/radiance`, or build from source against an installed Radiance SDK prefix with zero core patches.
See the [Releases](https://codeberg.org/keptn42/radiance-exl3-oot/releases) page for the exact stock Radiance version and Plugin ABI targeted by each release.

## Goal and Policy

This repository provides out-of-tree EXL3 kernels, quantizer support, and architecture plugins for stock Radiance on consumer RDNA 4 hardware (R9700 / RX 9070):

- **EXL3-V3 (`mad`) first:** High BF16 logit accuracy per byte with 1/8-step fractional bitrates, verified with full-vocabulary KL divergence and top-1 agreement against BF16.
- **Complete models:** Every published model keeps all available multimodal towers (vision, video, audio) in BF16 and keeps the best available speculation (native MTP/NextN, DFlash/DFlash2, Dragonfly-2, or N-gram).
- **100% upstream compatibility:** All plugins run cleanly alongside unmodified stock Radiance with fused RDNA 4 kernels and GPU kernel chaining. Every other model supported by mainline Radiance continues to work in its existing quantizations.
- **Stability and focus over feature creep:** Stability, performance for a curated set of supported model families, and upstream compatibility come first. We do not aim to support every model family out there. If you want to request a new model family, open an issue describing the concrete use case and what gap EXL3 quantization and plugin support solve.
- **Next up (QAT and EXL3-V4):** Active development covers hardening MoE kernels and models, plus testing and building support for QAT and EXL3-V4.

## Maintainers

- **[Hero422](https://huggingface.co/Hero422):** `rad-exl3-mix`, `exl3i` kernels, QAT and EXL3-V4 development and testing.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn)):** Out-of-tree monorepo, quantization pipelines, multi-architecture EXL3 plugins, and releases.

## Model Support and Roadmap

See the [Plugin and Model Maturity Policy](CONTRIBUTING.md#plugin-and-model-maturity-policy) for full entry, promotion, and demotion criteria:

- **Early Preview:** Compiles and loads cleanly on stock Radiance ABI 46 (`verify_oot.sh`, `smoke_docker_oot.sh`, `chain_scalar_audit_oot.py`); synthetic host test weights allowed.
- **Beta / WIP:** Checked-in recipe (`exl3_recipe_check.py`, `mad` stamp), live RDNA 4 parity, full-vocab KL and `c1`/`c8` speed numbers, complete towers and speculation (or documented core limit), and verified `examples/` YAML.
- **Stable:** Full release gate passed on unmodified stock `stilldeadcode/radiance` (model-card KL, near-full-context needle, thinking, tool calls, system role, media, draft on/off consistency, TP1/2/4 up to `c=8`, zero open P0/P1 regressions).

### Stable

| Model Line | Models and Hugging Face | Status | Plugins Used |
|---|---|---|---|
| **Qwen dense line** | [Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad), [keptn/ornith-1.5-9b-exl3](https://huggingface.co/keptn/ornith-1.5-9b-exl3), Qwen 3.5 / 3.6 / 3.8 dense | Stable | `qwen35_exl3.so`, `exl3i.so` (dense path) |
| **Gemma 4 dense / edge** | [keptn/gemma4-31b-exl3](https://huggingface.co/keptn/gemma4-31b-exl3), [keptn/gemma4-12b-exl3](https://huggingface.co/keptn/gemma4-12b-exl3), [keptn/nemotron-3.5-bolt-e4b-exl3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) (Gemma 4 arch; excludes 26B-A4B MoE) | Stable | `gemma4_exl3.so` (dense path), `exl3i.so` (dense path) |

### Beta / WIP and Early Preview

| Model Line | Models and Hugging Face | Status | Plugins Used |
|---|---|---|---|
| **Qwen 3.5 MoE / Ornith MoE** | Qwen 3.5 MoE, Ornith 1.5 35B-A3B (in progress) | Beta / WIP | `qwen35moe_exl3.so`, `exl3i.so` (MoE path) |
| **Gemma 4 26B-A4B MoE (+ DFlash)** | [keptn/gemma-4-26b-a4b-exl3](https://huggingface.co/keptn/gemma-4-26b-a4b-exl3) with BF16 Vision/Video and DFlash | Beta / WIP | `gemma4_exl3.so` (MoE path), `exl3i.so` (MoE path) |
| **Tencent Hy4-flash (+ Dragonfly-2)** | [keptn/hy4-flash-exl3](https://huggingface.co/keptn/hy4-flash-exl3) with BF16 Vision/Video and Dragonfly-2 | Beta / WIP | `hyv4flash.so`, `libr4d_hy4flash.so`, `exl3i.so` (MoE path) |
| **Ling / Bailing MoE** | [keptn/ling-3.0-flash-sante-exl3](https://huggingface.co/keptn/ling-3.0-flash-sante-exl3) (live) | Beta / WIP | `bailing_exl3.so`, `exl3i.so` (MoE path) |
| **Nemotron (Bolt 74B-A9B)** | Nemotron 3.5 Bolt 74B-A9B (in quantization; note: Bolt E4B is Gemma 4 dense/edge arch under Stable above) | Beta / WIP | `nemotronh_exl3.so`, `exl3i.so` (MoE path) |
| **Ricursive / Ripple 65B** | Ricursive Ripple 65B Preview (model in work) | Early Preview | `ricursive_exl3.so`, `libr4d_ricursive.so`, `exl3i.so` (dense path) |
| **Qwen 4 MoE / Dense** | `Qwen/Qwen4-35B-A3B` (in quantization), Qwen3.8-Flash-Next, Qwen 4 dense | Early Preview | `qwen4moe_exl3.so`, `qwen4exp_exl3.so`, `qwen4_exl3.so`, `libr4d_qwen4moe.so`, `exl3i.so` |

## Quick Start

### Option A: Prebuilt release tarball (`gfx1201`) with stock Docker or local Radiance

Download the latest release tarball (`radiance-exl3-oot-<release-tag>-linux-x86_64-gfx1201.tar.gz`) from the [Releases](https://codeberg.org/keptn42/radiance-exl3-oot/releases) page and match `<radiance-version>` to the Radiance release noted there:

```bash
mkdir -p ./oot-plugins
tar -xzf radiance-exl3-oot-<release-tag>-linux-x86_64-gfx1201.tar.gz \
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
  radiance --config examples/gemma4-tp2.yaml
```

### Option B: Docker overlay image on `stilldeadcode/radiance`

The stock `stilldeadcode/radiance` image is a minimal runtime-only container (no CMake, bash, or ROCm/HIP SDK).
`Dockerfile.overlay` layers the prebuilt release tarball (or an unpacked plugin directory) onto `stilldeadcode/radiance:<radiance-version>` and sets `RADIANCE_HOME=/opt/radiance-exl3-home:/opt/radiance/share/radiance`:

```bash
# Build directly from the downloaded release tarball
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=radiance-exl3-oot-<release-tag>-linux-x86_64-gfx1201.tar.gz \
  -t radiance-exl3:latest .

# Or build from an unpacked ./oot-plugins directory
docker build -f Dockerfile.overlay \
  --build-arg PLUGIN_SRC=oot-plugins \
  -t radiance-exl3:latest .

# Verify all plugins in the overlay image
docker run --rm --entrypoint rad-info radiance-exl3:latest --plugins
```

To compile from source inside a Radiance SDK builder image instead, use [`Dockerfile.build`](Dockerfile.build) (see [`docs/BUILD.md`](docs/BUILD.md)).

### Option C: One-command build from source (local Radiance SDK)

```bash
./install.sh --prefix <radiance-sdk-prefix> --home ~/.local/share/radiance
```

`install.sh` verifies the installed Radiance Plugin ABI, detects ROCm `gfx12` targets, builds and tests all plugins, installs them into `RADIANCE_HOME`, links missing stock plugins, and runs `rad-info --plugins`.

Copy a serving config from [`examples/`](examples/README.md) and launch stock `radiance`:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-tp2.yaml
```

## Plugins

| Plugin | Role | Models and Status |
|---|---|---|
<<<<<<< HEAD
| `kernels/exl3i.so` | RDNA 4 (`gfx12`) EXL3-V3 dense (**Stable**), MoE (`moe_exl3_gate_up` / `up` / `down`, **WIP**), GPU kernel chaining, AQ v6, rerank, and embeddings | Dense (Stable), MoE (WIP) |
| `kernels/libr4d_hy4flash.so` | RDNA 4 (`gfx12`) Hy4-flash delta kernel plugin (`29 MB` / `9.16 MiB` gz; MLA sink, sparse QSA/DSA, Engram, iHC, DFly2, host disk-backed `embed_lookup_q` with per-row scales) | Hy4-flash (WIP) |
| `kernels/libr4d_ricursive.so` | **Experimental / Early Preview (model in work):** minimal RDNA 4 (`gfx12`) Ripple-65B delta kernel plugin (`moe_top2_route`, `srelu_mul`, `qkv_qk_norm`, `add_rmsnorm` `eps_out`, `rope_gptj` `f32`) | Ripple 65B Preview (Early Preview / WIP) |
| `kernels/libr4d_qwen4moe.so` | **Experimental:** minimal RDNA 4 (`gfx12`) Qwen4 delta kernel plugin (`attn_paged` `head_dim 256`, `block_size 4`, `gqa 8` and `gqa 4` across `bf16`/`i8`/`i4r`/`i6r`, plus `qsa_score_bf16_h16`) | Qwen4-35B-A3B, Qwen4 dense (Experimental) |
| `quantizers/exl3quant.so` | `exl3i` importer for `rad-convert`, codebook stamp checks, and model recipes | All EXL3 models |
| `architectures/qwen35_exl3.so` | Dense Qwen3.5 / 3.6 / 3.8 EXL3 with DFlash / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, and control vectors | Qwen3.5 to 3.8 dense, Ornith 1.5 9B (Stable) |
| `architectures/qwen35moe_exl3.so` | Qwen3.5 MoE EXL3 with routed experts, MTP / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, control vectors, and vision tower | Qwen3.5 MoE, Ornith 1.5 35B-A3B (WIP) |
| `architectures/gemma4_exl3.so` | Gemma 4 dense, E2B/E4B (Stable), and 26B-A4B MoE (WIP, width-sharded TP + `SideOps`) EXL3 with control vectors, vision, and audio towers | Gemma 4 dense / E2B / E4B, Bolt E4B (Stable); 26B-A4B MoE (WIP) |
| `architectures/bailing_exl3.so` | Ling-3.0 / LingSante hybrid KDA + MLA + MoE EXL3 with fused KDA qkv/f/g, EXL3 shared experts, TP2 fusion, MTP, control vectors, and vision tower | Ling 3.0 Flash Sante (WIP) |
| `architectures/nemotronh_exl3.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_exl3_up`) EXL3 with control vectors | Nemotron 3.5 Bolt 74B-A9B (WIP) |
| `architectures/hyv4flash.so` | Tencent Hy4-flash EXL3-V3 MoE (`shared_side` overlap), sparse MLA, Engram (RAM + disk), Dragonfly-2, control vectors, and vision tower | Hy4-flash (WIP) |
| `architectures/ricursive_exl3.so` | **Experimental / Early Preview (model in work):** Ricursive Ripple-65B-Preview EXL3-V3 MoE (72-layer hybrid sliding/full attention, top-2 softmax MoE, TP2/TP4 rerank, control vectors) | Ripple 65B Preview (Early Preview / WIP) |
| `architectures/qwen4moe_exl3.so`, `qwen4exp_exl3.so`, `qwen4_exl3.so` | **Experimental:** Qwen4 MoE (`qwen4_moe`), Qwen4-Exp (`qwen4_exp`), and Qwen4 dense (`qwen4`) EXL3-V3 plugins (hybrid GDN/QSA, HyperConn, PLE n-gram table, MTP draft head, BF16 vision/video tower, control vectors) | Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen4 dense (Experimental) |
=======
| `kernels/exl3i.so` | RDNA 4 (`gfx12`) EXL3-V3 dense (**Stable**), MoE (`moe_exl3_gate_up` / `up` / `down`, **Beta / WIP**), GPU kernel chaining, AQ v6, rerank, and embeddings | Dense (Stable), MoE (Beta / WIP) |
| `kernels/libr4d_hy4flash.so` | RDNA 4 (`gfx12`) Hy4-flash delta kernel plugin (`29 MB` / `9.16 MiB` gz; MLA sink, sparse QSA/DSA, Engram, iHC, DFly2, host disk-backed `embed_lookup_q` with per-row scales) | Hy4-flash (Beta / WIP) |
| `kernels/libr4d_ricursive.so` | **Early Preview (model in work):** minimal RDNA 4 (`gfx12`) Ripple-65B delta kernel plugin (`attn_paged` / `attn_paged_qrow` `h128_gqa10`, `dflash_conv` `t4_g16_bf16`, `valres_lerp`) | Ripple 65B Preview (Early Preview) |
| `quantizers/exl3quant.so` | `exl3i` importer for `rad-convert`, codebook stamp checks, and model recipes | All EXL3 models |
| `architectures/qwen35_exl3.so` | Dense Qwen3.5 / 3.6 / 3.8 EXL3 with DFlash / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, and control vectors | Qwen3.5 to 3.8 dense, Ornith 1.5 9B (Stable) |
| `architectures/qwen35moe_exl3.so` | Qwen3.5 MoE EXL3 with routed experts, MTP / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, control vectors, and vision tower | Qwen3.5 MoE, Ornith 1.5 35B-A3B (Beta / WIP) |
| `architectures/gemma4_exl3.so` | Gemma 4 dense, E2B/E4B (Stable), and 26B-A4B MoE (Beta / WIP, width-sharded TP + `SideOps`) EXL3 with control vectors, vision, and audio towers | Gemma 4 dense / E2B / E4B, Bolt E4B (Stable); 26B-A4B MoE (Beta / WIP) |
| `architectures/bailing_exl3.so` | Ling-3.0 / LingSante hybrid KDA + MLA + MoE EXL3 with fused KDA qkv/f/g, EXL3 shared experts, TP2 fusion, MTP, control vectors, and vision tower | Ling 3.0 Flash Sante (Beta / WIP) |
| `architectures/nemotronh_exl3.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_exl3_up`) EXL3 with control vectors | Nemotron 3.5 Bolt 74B-A9B (Beta / WIP) |
| `architectures/hyv4flash.so` | Tencent Hy4-flash EXL3-V3 MoE (`shared_side` overlap), sparse MLA, Engram (RAM + disk), Dragonfly-2, control vectors, and vision tower | Hy4-flash (Beta / WIP) |
| `architectures/ricursive_exl3.so` | **Early Preview (model in work):** Ricursive Ripple-65B-Preview EXL3-V3 dense (80-layer 4:1 hybrid sliding/full NoPE gated attention, PeriNorm, `valres_lerp`, clamped SwiGLU, DFlash2, TP2/TP4 rerank, control vectors) | Ripple 65B Preview (Early Preview) |
>>>>>>> origin/main

> **Hy4-flash on stock Radiance:** `hyv4flash.so` and `libr4d_hy4flash.so` load and run Hy4-flash EXL3-V3 weights cleanly on stock Radiance, including both `ngram-placement: ram` and `ngram-placement: disk` (per-row `RowScale` direct I/O). While stock Radiance core does not yet include the Hy4 vision processor or Jinja `str.format()`, use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` (see [`plugins/hyv4flash_exl3/README.md`](plugins/hyv4flash_exl3/README.md)). Full Hy4 image and video serving requires upstream Hy4 processor support in Radiance core (or Code000's `RadianceHy4Flash` binary).

## Documentation

- [Build, CMake Options, Tests, and Packaging (`docs/BUILD.md`)](docs/BUILD.md)
- [Stock Radiance Feature Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md)
- [Legacy Debt Cleanup and Ownership Plan (`docs/CLEANUP_AND_OWNERSHIP.md`)](docs/CLEANUP_AND_OWNERSHIP.md)
- [Ready-to-Use Serving Examples (`examples/README.md`)](examples/README.md)
- Plugin guides: [`exl3i`](plugins/exl3i/README.md), [`exl3quant`](plugins/exl3quant/README.md), [`hyv4flash`](plugins/hyv4flash_exl3/README.md), [`libr4d_hy4flash`](plugins/libr4d_hy4flash/README.md), [`ricursive_exl3`](plugins/ricursive_exl3/README.md), [`libr4d_ricursive`](plugins/libr4d_ricursive/README.md), [`qwen4exp_exl3`](plugins/qwen4exp_exl3/README.md), [`libr4d_qwen4moe`](plugins/libr4d_qwen4moe/README.md), [`qwen35_exl3`](plugins/qwen35_exl3/README.md), [`gemma4_exl3`](plugins/gemma4_exl3/README.md), [`bailing_exl3`](plugins/bailing_exl3/README.md), [`nemotronh_exl3`](plugins/nemotronh_exl3/README.md)

## Credits and Acknowledgments

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance core, Plugin ABI, out-of-tree SDK, and stock architectures.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Hero422](https://huggingface.co/Hero422) ([rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: Foundational `exl3i` RDNA 4 dense kernels, `exl3quant` base, and `qwen35_exl3` dense plugin.
- **[Dylan Johnston](https://github.com/Dyluhn) ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0)**: Foundational EXL3 MoE contract, reference, device kernels, and `MoeQ` wiring.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: Original Hy4-flash architecture and kernel foundation (`hyv4flash`, `libr4d_hy4flash`) and initial `qwen35_exl3` skeleton.
- **[rkcth](https://codeberg.org/rkcth)**: Ripple-65B / DFlash2 fixes (padded vocab masking, split hybrid drafter KV pools, `<think>` chat format, `r4d_valres` FP32 contract, and `ripple-65b-preview` recipe cleanup).
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn))**: Out-of-tree monorepo packaging, `exl3i` ABI v6 extensions, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `qwen35moe_exl3` fixes and optimizations, and Hy4-flash EXL3-V3 integration.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
