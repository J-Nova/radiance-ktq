# radiance-exl3-oot

Out-of-tree EXL3-V3 (`mad` codebook) plugins for unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance) `v2.4.1` (**Plugin ABI 46**).
Build directly against an installed Radiance SDK prefix or drop prebuilt `.so` plugins into `RADIANCE_HOME`, with zero core patches required.

## EXL3 Models on Hugging Face

Published EXL3-V3 `.rad` quantizations ready for this plugin pack:

| Model | Hugging Face | Plugins Used |
|---|---|---|
| **Tencent Hy4-flash** | [keptn/hy4-flash-exl3](https://huggingface.co/keptn/hy4-flash-exl3) | `hyv4flash.so`, `libr4d_hy4flash.so`, `exl3i.so` |
| **Qwen 3.8 27B** | [Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad) | `qwen35_exl3.so`, `exl3i.so` |
| **Gemma 4 31B** | [keptn/gemma4-31b-exl3](https://huggingface.co/keptn/gemma4-31b-exl3) | `gemma4_exl3.so`, `exl3i.so` |
| **Gemma 4 12B** | [keptn/gemma4-12b-exl3](https://huggingface.co/keptn/gemma4-12b-exl3) | `gemma4_exl3.so`, `exl3i.so` |
| **Nemotron 3.5 Bolt E4B** | [keptn/nemotron-3.5-bolt-e4b-exl3](https://huggingface.co/keptn/nemotron-3.5-bolt-e4b-exl3) | `gemma4_exl3.so`, `exl3i.so` |
| **Gemma 4 26B-A4B** | soon | `gemma4_exl3.so`, `exl3i.so` |
| **Ornith 1.5 35B-A3B** | soon | `qwen35moe_exl3.so`, `exl3i.so` |
| **Ornith 1.5 9B** | soon | `qwen35_exl3.so`, `exl3i.so` |
| **Ling 3.0 Flash Sante** | soon | `bailing_exl3.so`, `exl3i.so` |
| **LingSante 3.1 Air VL** | soon | `bailing_exl3.so`, `exl3i.so` |
| **Nemotron 3.5 Bolt 74B-A9B** | soon | `nemotronh_exl3.so`, `exl3i.so` |
| **Ripple 65B Preview** | soon | `ricursive_exl3.so`, `libr4d_ricursive.so`, `exl3i.so` |

## Quick Start

### Option A: One-command build and install

```bash
./install.sh --prefix <radiance-sdk-prefix> --home ~/.local/share/radiance
```

`install.sh` checks ABI 46, detects ROCm `gfx12` targets, builds and tests all plugins, installs them into `RADIANCE_HOME`, links missing stock plugins, and runs `rad-info --plugins`.

### Option B: Prebuilt release tarball (`gfx1201`)

Download `radiance-exl3-oot-exl3-2.4.1-r3-linux-x86_64-gfx1201.tar.gz` from the Codeberg Release page and unpack it into your `RADIANCE_HOME`:

```bash
tar -xzf radiance-exl3-oot-exl3-2.4.1-r3-linux-x86_64-gfx1201.tar.gz \
  --strip-components=1 -C "$RADIANCE_HOME"
```

### Option C: Docker overlay

```bash
docker build -f Dockerfile.overlay \
  --build-arg RADIANCE_IMAGE=<stock-radiance-v2.4.1-image> \
  --build-arg GPU_TARGETS=gfx1201 \
  -t radiance-exl3:2.4.1 .
```

Copy a serving config from [`examples/`](examples/README.md) and launch stock `radiance`:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-tp2.yaml
```

## Plugins

| Plugin | Role | Models |
|---|---|---|
| `kernels/exl3i.so` | RDNA 4 (`gfx12`) EXL3-V3 dense, MoE (`moe_exl3_gate_up` / `up` / `down`), ABI 46 kernel chaining, AQ v6, rerank, and embeddings | All EXL3 models |
| `kernels/libr4d_hy4flash.so` | RDNA 4 (`gfx12`) Hy4-flash kernel plugin (MLA sink, sparse QSA/DSA, Engram, iHC, DFly2, host disk-backed `embed_lookup_q` with per-row scales) | Hy4-flash |
| `kernels/libr4d_ricursive.so` | Minimal RDNA 4 (`gfx12`) Ripple-65B delta kernel plugin (`moe_top2_route`, `srelu_mul`, `qkv_qk_norm`, `add_rmsnorm` `eps_out`, `rope_gptj` `f32`) | Ripple 65B Preview |
| `quantizers/exl3quant.so` | `exl3i` importer for `rad-convert`, codebook stamp checks, and model recipes | All EXL3 models |
| `architectures/qwen35_exl3.so` | Dense Qwen3.5 / 3.6 / 3.8 EXL3 with DFlash / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, and control vectors | Qwen3.5 to 3.8 dense |
| `architectures/qwen35moe_exl3.so` | Qwen3.5 MoE EXL3 with routed experts, MTP / DFlash2, F16 GDN state, tree verify, TP2/TP4 rerank, control vectors, and vision tower | Qwen3.5 MoE, Ornith 35B-A3B |
| `architectures/gemma4_exl3.so` | Gemma 4 dense, E2B/E4B, and 26B-A4B MoE EXL3 with control vectors, vision, and audio towers | Gemma 4, Bolt E4B |
| `architectures/bailing_exl3.so` | Ling-3.0 / LingSante hybrid KDA + MLA + MoE EXL3 with fused KDA qkv/f/g, EXL3 shared experts, TP2 fusion, MTP, control vectors, and Air VL vision tower | Ling 3.0 Flash, LingSante 3.1 Air VL |
| `architectures/nemotronh_exl3.so` | Nemotron-H hybrid Mamba2 + Attention + MoE (`moe_exl3_up`) EXL3 with control vectors | Nemotron 3.5 Bolt 74B-A9B |
| `architectures/hyv4flash.so` | Tencent Hy4-flash EXL3-V3 MoE (`shared_side` overlap), sparse MLA, Engram (RAM + disk), DFly2, control vectors, and vision tower | Hy4-flash |
| `architectures/ricursive_exl3.so` | Ricursive Ripple-65B-Preview EXL3-V3 MoE (72-layer hybrid sliding/full attention, top-2 softmax MoE, TP2/TP4 rerank, control vectors) | Ripple 65B Preview |

> **Hy4-flash on stock Radiance `v2.4.1`:** `hyv4flash.so` and `libr4d_hy4flash.so` load and run Hy4-flash EXL3-V3 weights cleanly on stock `v2.4.1`, including both `ngram-placement: ram` and `ngram-placement: disk` (per-row `RowScale` direct I/O). Because stock `v2.4.1` core does not yet include the Hy4 vision processor or Jinja `str.format()`, use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on stock `v2.4.1` (see [`plugins/hyv4flash_exl3/README.md`](plugins/hyv4flash_exl3/README.md)). Full Hy4 image and video serving requires upstream Hy4 processor support in Radiance core (or Code000's `RadianceHy4Flash` binary).

## Documentation

- [Build, CMake Options, Tests, and Packaging (`docs/BUILD.md`)](docs/BUILD.md)
- [Stock Radiance v2.4.1 Feature Parity Matrix (`docs/FEATURE_PARITY.md`)](docs/FEATURE_PARITY.md)
- [Legacy Debt Cleanup and Ownership Plan (`docs/CLEANUP_AND_OWNERSHIP.md`)](docs/CLEANUP_AND_OWNERSHIP.md)
- [Ready-to-Use Serving Examples (`examples/README.md`)](examples/README.md)
- Plugin guides: [`exl3i`](plugins/exl3i/README.md), [`exl3quant`](plugins/exl3quant/README.md), [`hyv4flash`](plugins/hyv4flash_exl3/README.md), [`libr4d_hy4flash`](plugins/libr4d_hy4flash/README.md), [`ricursive_exl3`](plugins/ricursive_exl3/README.md), [`libr4d_ricursive`](plugins/libr4d_ricursive/README.md), [`qwen35_exl3`](plugins/qwen35_exl3/README.md), [`gemma4_exl3`](plugins/gemma4_exl3/README.md), [`bailing_exl3`](plugins/bailing_exl3/README.md), [`nemotronh_exl3`](plugins/nemotronh_exl3/README.md)

## Credits and Acknowledgments

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance core, Plugin ABI 46, out-of-tree SDK, and stock architectures.
- **[Turboderp](https://github.com/turboderp-org) ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT)**: EXL3 trellis wire format and Hadamard reference decoding specification.
- **[Hero422](https://huggingface.co/Hero422) ([rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix))**: Foundational `exl3i` RDNA 4 dense kernels, `exl3quant` base, and `qwen35_exl3` dense plugin.
- **[Dylan Johnston](https://github.com/Dyluhn) ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0) via [Mikael Koskinen](https://github.com/mikoskinen) ([r9700-exact-serving](https://github.com/mikoskinen/r9700-exact-serving), Apache-2.0)**: Foundational EXL3 MoE contract, reference, device kernels, and `MoeQ` wiring.
- **[Code000](https://github.com/Code000-211) ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash))**: Original Hy4-flash architecture and kernel foundation (`hyv4flash`, `libr4d_hy4flash`) and initial `qwen35_exl3` skeleton.
- **[keptn42](https://codeberg.org/keptn42) ([Hugging Face](https://huggingface.co/keptn))**: Out-of-tree ABI 46 monorepo packaging, `exl3i` ABI v6 extensions, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `qwen35moe_exl3` fixes and optimizations, and Hy4-flash EXL3-V3 integration.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
