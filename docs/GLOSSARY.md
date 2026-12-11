# Glossary

Definitions of quantization, kernel, and architecture terms used across `radiance-ktq`.

## Quantization Format and Tooling

- **KTQ (Knapsack Trellis Quant):** The trellis quantization format and plugin family maintained in this repository. Uses 128-point Hadamard rotations, 16x16 trellis tiles, the computed `mad` codebook, 1/8-bit fractional rates, and knapsack / dynamic-programming mixed-precision allocation. `ktq-v1` identifies the current wire format (`mad` codebook).
- **EXL3-V3:** Historical name for `ktq-v1` (`exl3i` / `exl3quant` plugins before the `r0.6.0` KTQ rename). Existing `.rad` containers written with legacy `exl3i` encoding tags load transparently through `ktqi` and `ktqquant`.
- **`mad` (multiply-add-divide / computed hash codebook):** Lookup-table-free 16-bit trellis state hash (`ktqi_mad_hash`) that decodes weights directly in ALU registers without LDS or memory table lookups, enabling high-throughput RDNA 4 (`gfx12`) WMMA and `sudot4` decode.
- **K-notation (`K2.5`, `K4.125`, `K6.5`):** Trellis rate in bits per weight (`bpw`) in 1/8-bit steps (`m / 16` where `m` is an even integer in `2..128`). For example, `K4.25` has `m = 68` (`4.25 bpw`). Mixed-precision DP tiers are written as `m`-tiers (for example `m464` = `4.64 bpw` average routed expert rate).
- **`ourq`:** Quantizer driver script in `Hero422/radiance-ktq-research` (formerly `rad-exl3-mix`) that wraps patched `exllamav3` LDLQ + Viterbi trellis encoding with fractional rates and `mad` codebook support.
- **`rxq`:** Python quantization and scale-polish library in `Hero422/radiance-ktq-research` (shared Gram capture, `C9` / `swj` post-quantization scale refits, knapsack mixing, and container assembly).

## RDNA 4 (`gfx12`) Kernel and Activation Terms

- **`a8g128`:** Per-group-128 symmetric INT8 activation quantization (`128` elements per `f32` scale, Hadamard-rotated). Used on prefill and INT8 verify paths so `ktqi` executes native RDNA 4 `wmma_i32_16x16x16_iu8` and `sudot4` instructions.
- **`AQ` (`ktqi_actq`):** Shared activation-quantization producer interface in `ktqi` (`KtqiAq`, ABI `KTQI_IFACE_VERSION = 10`). Performs RMSNorm (or Gemma 4 sandwich norm / clamped SwiGLU pre-op) + 128-point Hadamard rotation + `a8g128` quantization once into up to 3 output planes so sibling projections (such as Q/K/V or gate/up) reuse the rotated codes without redundant reads.
- **`KS slab` (K-split slab):** Scratch buffer holding FP32 partial sums when a GEMM or GEMV splits its reduction dimension (`K`) across multiple workgroups (`blockIdx.z`) to increase CU occupancy at low batch sizes (`M = 1..8`).
- **`R16`:** 16-row interleaved tile layout (`r16` encoding flag) used for replicated vocabulary `lm_head` weights (`output.weight`) so `ktqi` GEMV and `ktqi_rerank` read contiguous 16-row blocks without strided gather overhead.
- **ABI 50 / `rad_kernel_chain` / `plugin-options:`:** Stock Radiance `v2.9.0` plugin ABI (version `50`) supporting GPU-side AQL kernel chaining (`r4d_chain_wait()` / `r4d_chain_done()`, removing host round-trips between consecutive decode and verify launches) and declarative per-model YAML `plugin-options:` (`rad_plugin_option_count` / `rad_plugin_option_at`).

## Model Architecture and Speculation Terms

- **`DFly2`:** Dragonfly-2 sparse speculative draft architecture used by `hyv4flash_ktq` (`libr4d_hy4flash` `dfly_sel` kernels).
- **`DFlash` / `DFlash2`:** Block-parallel speculative drafters that propose `K` draft tokens in a single forward pass conditioned on trunk hidden-state taps (`DFlash` v1 and improved `DFlash2` with grouped depthwise conv and QSA/attention blocks).
- **`LiLiCorr`:** Lightweight Linear Correction drafter extension paired with `DFlash2` on Nemotron-H (`nemotronh_ktq`).
- **`PLE` (Per-Layer Embeddings):** Token-indexed n-gram or per-layer embedding tables (used in Gemma 4 E2B/E4B and Qwen 4 MoE) that inject high-capacity lexical features per layer while keeping GPU weight footprint compact (`ngram-placement: ram` keeps FP8 E4M3 or 4-bit per-group affine PLE tables resident in pinned host RAM).
- **`QSA` (Query-Sparse Attention):** Block-sparse full-attention layers in Qwen 4 (`qwen4_ktq`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`) that score compressed block keys (`kv_qsa_bkey`) and attend only to top-selected context blocks, enabling 1M-token context windows.
- **`iHC` / `HyperConn` (Hyper-Connections):** Multi-stream residual mixing architecture (`hc_down` / `hc_up` / `hc_mix`) used in Hy4-flash (`hyv4flash_ktq`) and Qwen 4 (`qwen4_ktq`), served with fused BF16 junction kernels in `libr4d_hy4flash` and `libr4d_qwen4moe`.
- **`SideOps`:** Multi-stage asynchronous overlap pattern in `MoeQKTQ` (`qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash`) that runs shared-expert or residual work alongside routed MoE dispatch and all-reduce collectives.

## See Also

- [docs/BUILD.md](BUILD.md)
- [docs/ENVIRONMENT.md](ENVIRONMENT.md)
- [docs/FEATURE_PARITY.md](FEATURE_PARITY.md)
- [plugins/ktqquant/recipes/README.md](../plugins/ktqquant/recipes/README.md)
