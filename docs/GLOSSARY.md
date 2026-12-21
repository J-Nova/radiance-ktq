# Glossary

Definitions of quantization, kernel, and architecture terms used in `radiance-ktq`.

## Quantization Format and Tooling

- **KTQ (Knapsack Trellis Quant):** Trellis quantization format using 128-point Hadamard rotations, 16x16 trellis tiles, the computed `mad` codebook, 1/8-bit fractional rates, and knapsack dynamic-programming bitrate allocation. `ktq-v1` identifies the current `mad` wire format.
- **EXL3-V3:** Former name for `ktq-v1` (`exl3i` / `exl3quant` before `r0.6.0`). Legacy `.rad` containers with `exl3` / `exl3i` tags or `exl3.act.*` metadata are refused at load; re-convert from level directories (`quant_method` `"exl3"` or `"ktq"`) with `rad-convert` using `ktqi` recipes.
- **`mad` codebook:** Computed 16-bit trellis state hash (`ktqi_mad_hash`) decoded in ALU registers with zero lookup tables, designed for RDNA 4 (`gfx12`) WMMA and `sudot4`.
- **K-notation (`K2.5`, `K4.125`, `K6.5`):** Trellis rate in bits per weight (`bpw`) in 1/8-bit steps (`m / 16`, even `m` in `2..128`). Mixed-precision DP tiers use `m`-tiers (for example `m464` = `4.64 bpw` average routed expert rate).
- **`ourq` / `rxq`:** Quantizer driver and scale-polish library in `Hero422/radiance-ktq-research` (LDLQ + Viterbi trellis encoding, Gram capture, scale refits, and knapsack mixing).

## RDNA 4 (`gfx12`) Kernel and Activation Terms

- **`a8g128`:** Symmetric per-group-128 INT8 activation quantization (`128` elements per `f32` scale, Hadamard-rotated) for RDNA 4 `wmma_i32_16x16x16_iu8` and `sudot4`.
- **`AQ` (`ktqi_actq`):** Shared activation quantizer (`KTQI_IFACE_VERSION = 10`). Runs RMSNorm (or sandwich norm / clamped SwiGLU pre-op), 128-point Hadamard rotation, and `a8g128` quantization once into up to 3 planes shared by sibling projections.
- **`KS slab` (K-split slab):** Scratch buffer for FP32 partial sums when a GEMM or GEMV splits `K` across multiple workgroups (`blockIdx.z`) to boost occupancy at low batch sizes (`M = 1..8`).
- **`R16`:** 16-row interleaved tile layout (`r16` flag) for replicated `output.weight` heads so `ktqi` GEMV and `ktqi_rerank` read contiguous 16-row blocks.
- **ABI 52 / `rad_kernel_chain` / `plugin-options:`:** Radiance `v2.11.0` plugin ABI supporting GPU AQL kernel chaining (`r4d_chain_wait()` / `r4d_chain_done()`) and per-model YAML `plugin-options:`.

## Model Architecture and Speculation Terms

- **`DFly2`:** Dragonfly-2 sparse speculative drafter used by `hyv4flash_ktq` (`libr4d_hy4flash` `dfly_sel`).
- **`DFlash` / `DFlash2`:** Block-parallel speculative drafters conditioned on trunk hidden-state taps. `DFlash2` adds grouped depthwise convolution and QSA/attention blocks.
- **`LiLiCorr`:** Lightweight Linear Correction drafter extension paired with `DFlash2` on Nemotron-H (`nemotronh_ktq`).
- **`PLE` (Per-Layer Embeddings):** Token-indexed n-gram or per-layer embedding tables (Gemma 4 E-series, Qwen 4 MoE). `ngram-placement: ram` pins FP8 or 4-bit affine PLE tables in host RAM.
- **`QSA` (Query-Sparse Attention):** Block-sparse full attention in Qwen 4 (`qwen4_ktq`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`) that attends to top-scored compressed key blocks for 1M-token context.
- **`iHC` / `HyperConn`:** Multi-stream residual mixing (`hc_down`, `hc_up`, `hc_mix`) used in Hy4-flash and Qwen 4 with fused BF16 junctions.
- **`SideOps`:** Asynchronous overlap in `MoeQKTQ` that runs shared-expert or residual work alongside routed MoE dispatch and collectives.

## See Also

- [docs/BUILD.md](BUILD.md) | [docs/ENVIRONMENT.md](ENVIRONMENT.md) | [docs/FEATURE_PARITY.md](FEATURE_PARITY.md) | [plugins/ktquant/recipes/README.md](../plugins/ktquant/recipes/README.md)
