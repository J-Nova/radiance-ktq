# Contributors

Thank you to everyone who contributes code, kernels, reviews, bug reports, and foundational work to `radiance-ktq`.

## Maintainers

- **[@Hero422](https://codeberg.org/Hero422)** ([Hugging Face](https://huggingface.co/Hero422), [rad-exl3-mix](https://github.com/TheHeroBrine422/rad-exl3-mix)): EXL3-V3 `mad` quantization stack (`rad-exl3-mix`), foundational RDNA 4 dense kernels and `ktqi` performance optimizations (PRs #53, #150, #166, #456), initial `ktqi`/`mad` MoE port, NemoChonk TP2 prefill and MXFP4/MoE decode speedups (PR #456), `ktqquant` importer base, Qwen 3.5 dense plugin with per-tensor rotated INT8 (`i8a8h`) records, QAT / next-generation codebook research, and reporting the multi-model unload and 4096-token prefill `KtqiMoe` byte-504 graph-replay mismatches (PRs #438, #478), stacked-weight shared-scale int8 stride bug (Issue #466 / PR #467), and single-GPU multi-rank spin-wait test hangs (Issue #474 / PR #475).
- **[@keptn42](https://codeberg.org/keptn42)** ([Hugging Face](https://huggingface.co/keptn)): Out-of-tree monorepo and KTQ architecture, multi-architecture KTQ plugins (`qwen4_ktq`, `qwen35_ktq`, `gemma4_ktq`, `bailing_ktq`, `hyv4flash`, `ricursive_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `museglimmer_ktq`, `nemochonk_ktq`), RDNA 4 delta kernel plugins (`libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_gemma4`, `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_deepseek41`), `ktqi` MoE extensions, quantization pipelines, CI/verification tooling, and releases.

## Code and Review Contributors

- **[@C_Tamas](https://codeberg.org/C_Tamas)**: Authored RDNA 4 `verify_had_rows`, `dsp8_merge`, and `proposal_wave` kernels (upstream `StillDeadcode/radiance` PR #1455 and #1456) ported into `libr4d_nemochonk` (PR #385).
- **[@eddie168](https://codeberg.org/eddie168)**: Opt-in f32 Qwen 4 MoE router kernels (`r4d_router_f32.hip`: `router_topk_f32`, `router_topk_scatter_f32`, `router_gemm_topk_scatter_f32`, level-2 chained) and `f32-router` plugin option (PR #330), plus opt-in FP32 HyperConn residual stream kernels (`hc_enter_f32`, `hc_read_f32`, `hc_write_f32`, `ple_gate_f32`, `add_f32_bf16`, `gather_rows_f32`) and `f32-residual` option in `qwen4_ktq` and `libr4d_qwen4moe` (PR #331).
- **[@Nunze](https://codeberg.org/Nunze)**: DeepSeek-V4.1-Flash KTQ architecture plugin (`deepseek41_ktq.so`, 4-class `_mod4` ETP, mixed GGUF + KTQ, native `mxfp4a8` DSpark, `#999`/`#1000` parity, PR #238), `ktqi` 4-class `_mod4` expert-tensor-parallel MoE ops (`KTQI_MOE_IFACE_VERSION = 7`), zero-spill kernarg `planes_of`, `RateFrac` JOIN 3-load path, and `gfx1201` performance improvements (PR #217 / #228).
- **[@rkcth](https://codeberg.org/rkcth)**: `ktqi` RDNA 4 MoE decode and prefill optimizations (PR #167: fused decode `rotate128` via double-buffered XOR-swizzled LDS, 16 KiB LDS 8-waves/SIMD occupancy, sparse F16 WMMA with deterministic K-split, zero-`ds_bpermute` `moe_i8_pass`, and bit-exact trellis load reductions), Ripple-65B / DFlash2 fixes and `libr4d_ricursive` RDNA 4 fusions (PRs #3, #58), multi-architecture hardening patches (PRs #121, #122, #124, #125, #126), and Qwen 4 DFlash2 review catches (`34a576e`).
- **[@Sergey7210](https://codeberg.org/Sergey7210)**: Reported and fixed the missing LDS tile store for rotated-only INT8 HyperConn outputs in `libr4d_qwen4moe` `hc_read_f32` (`if (q || rq)`), including the 35-token reproducer and GPU regression test in `libr4d_qwen4moe_gpu_test.hip` (Issue #362, PR #363), reported and reproduced the RDNA 4 shared-memory race condition in NemoChonk SDSA prefill normalization (Issues #418, #419, fixed in PR #421), and reported and live-verified the BF16 sigmoid router expert-prefetch dtype mismatch in `MoeQKTQ` (Issue #481, fixed in PR #482).

## Bug Reports and Testing

- **[@aex90832](https://codeberg.org/aex90832)**: `ERNIE-5.5-Flash` (`ernie55`) `dsa_query` band collision report and cross-release reproduction matrix against `libr4d_hy4flash` (Issue #244).
- **[@corndog2000](https://codeberg.org/corndog2000)**: Stock `stilldeadcode/radiance:2.4.1` schema-compatibility and `Dockerfile.overlay` build reports (Issues #1, #2).
- **[@devmilan](https://codeberg.org/devmilan)**: Analyzed the BF16 MTP SDSA KV cache capacity reduction on NemoChonk and requested the opt-in `mtp-kv-fp8` override (Issue #455 / PR #476).
- **[GlowsourceAI](https://huggingface.co/GlowsourceAI)**: Reported the TP2 non-P2P startup failure (`enable_peer: invalid device ordinal`) on Hugging Face, leading to the `RAD_FACT_P2P` host-mailbox `_host` AR twin fix across `libr4d_nemochonk` and `libr4d_museglimmer` (PR #389).
- **[@jintakhan](https://codeberg.org/jintakhan)**: Reported the 3D operand shape refusal in `libr4d_nemochonk` `nemo_verify_had_quant_i8g128` (`had_quant_act_i8g` with `bf16[64, 24, 128]` on Qwen3.8-Flash-Next, Issue #404).
- **[@krisf](https://codeberg.org/krisf)**: Hy4-flash X-07 `i8` latent KV cache ABI 46 row-sizing report and diagnosis (Issue #4).

## Upstream and Ecosystem Foundations

- **[Deadcode](https://codeberg.org/StillDeadcode) and the [Radiance](https://codeberg.org/StillDeadcode/radiance) contributors**: Radiance inference engine, plugin ABI, out-of-tree SDK, stock model architectures, and solo authorship of the computed `mad` codebook and byte-sum `iqr_gemv_kernel` decode form designed for Radiance IQR.
- **[Code000](https://github.com/Code000-211)** ([Codeberg](https://codeberg.org/Code000), [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)): External Hy4-flash plugin and HIP kernel foundation (adapted to OOT and KTQ by keptn42), initial `qwen35_exl3` skeleton, upstream draft-coupling and GPU kernel-chaining foundations, `radiance-rdna4-isa-suite` (`radisa` gfx1201 ISA checks, #274 / PR #275), R9700 `ktqi` decode/prefill and 2048-wave scheduling cliff optimization reports (#287 / PR #289, #309 / PR #315), `s_wait_dscnt 0` `lds_barrier` fixes, `ktqi_mad` dynamic LDS `s_arrived`, and `libr4d_hy4flash` IHC/AR register de-spills (#297 / PR #299), and `libr4d_qwen4moe` BF16 WMMA HyperConn Form G/S, `hc_up_w_bf16`, `kPipe` de-spill, and QSA `h16` WMMA kernels (hardened for OOT GFX12 chain K$ coherence and 58 KiB LDS bounds in #301 / PR #303).
- **[@hazyumps](https://codeberg.org/hazyumps)**: Upstream Mistral Large 5 (`mistrallarge5`) architecture, GDP linear-attention anchor verification, SDSA sparse attention, Pixtral vision integration, and scalable RDNA 4 DSA lightning-indexer kernels (`StillDeadcode/radiance#1394`), adapted for hybrid KTQ-v1 serving in `nemochonk_ktq`.
- **[@Hermsi1337](https://codeberg.org/Hermsi1337)**: Upstream BF16 sigmoid router expert-prefetch fix (`StillDeadcode/radiance#1730`), ported into `MoeQKTQ` (PR #482).
- **[@1337hero](https://huggingface.co/1337Hero)**: Initial rotated `int8` (`IQ8R`) trunk quantization recipe (`nemochonk-nano-iq8r.recipe`) for `NemoChonk-Nano-95B-A7B-Preview`.
- **[@hugypufy](https://codeberg.org/hugypufy) and [@CyberMonkey](https://codeberg.org/CyberMonkey)**: Upstream `hugypufy/radiance` (`pp2xtp2`) pipeline-parallelism relay prototype adapted as opt-in `PP2xTP2` support in `radiance-ktq` (PR #284).
- **[Dylan Johnston](https://github.com/Dyluhn)** ([radiance-exl3](https://github.com/Dyluhn/radiance-exl3), Apache-2.0): Foundational EXL3 MoE op contract, host reference, device kernel design, and `MoeQ` wiring.
- **[Turboderp](https://github.com/turboderp-org)** ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT): EXL3 trellis wire format and Hadamard reference decoding specification.

---

For per-release contributor summaries and commit ranges, see [CHANGELOG.md](CHANGELOG.md). For licensing and third-party notices, see [NOTICE](NOTICE) and [LICENSE](LICENSE).
