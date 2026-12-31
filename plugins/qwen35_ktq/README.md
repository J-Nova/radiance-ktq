# qwen35_ktq

Output plugin: `architectures/qwen35_ktq.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

Multi-claim KTQ architecture plugin (`mad` codebook) for Qwen 3.5 / 3.6 / 3.8 dense models and legacy Qwen 3.5 / Ornith 1.5 routed MoE models:

- `("qwen35", "ktq")` / `("qwen35", "exl3")`: Qwen 3.5 / 3.6 / 3.8 dense (`27B`, `9B`) and Ornith 1.5 `9B` (Tier 1 First Citizen).
- `("qwen35moe", "ktq")` / `("qwen35moe", "exl3")`: Qwen 3.5 MoE and Ornith 1.5 `35B-A3B` / `122B` (Maintenance / Legacy).

This plugin declares the model graph, weight map, and step ops. It runs linear projections via `ktqi_dense`, routed experts via `moe_ktq_*`, and trellis token tables via `embed_ktqi` in `kernels/ktqi.so`.

## Dense Claim (`qwen35`)

- **Trunk:** Gated attention layers (`bf16`, `i8`, `i4r`, and `i6r` KV cache), Gated DeltaNet (`state_f16_ok = 1`, `ckpt_snap_ok = 1`), gated MLP, RMSNorm, and RoPE. Supports optional `relay_after_layer` (`f32` affine residual relay matching stock `v2.13.0`).
- **KTQ linears:** Serves KTQ weights at any 1/8-bit rate with codebook `mad` (`f16`, `a8t`, `a8g<N>`). Unknown modes fail load by name; V1/V2 containers are refused.
- **Stock int8 records:** Runs Radiance rotated int8 (`i8*bf16[1x128]/fwht128`) trunk weights per tensor via `gemm_nt_q` (`i8a8h`). Shared-input groups (`attn_qg/k/v` and `ssm_qkv/z/ab`) must be all int8 or all non-int8; mixed groups and int8 `output.weight` fail load by name. `attn_output`, `ssm_out`, `ffn_gate_up`, and `ffn_down` select int8 independently.
- **Token embedding and head:** Serves `token_embd.weight` as `embed_ktqi`, `embed_tq`, host-packed tables (`ktq_hpack` or per-row `i8` via `embed_lookup_packed`), or BF16. Serves `output.weight` replicated (R16) or row-sharded (natural), and rescores DFlash2 candidates via `ktqi_rerank` across TP1/TP2/TP4.
- **Speculation and media:** Supports native MTP, DFlash (`rad_block_dflash1_ktq.h`), and DFlash2 (with `tree_pays = 1` on dense models), plus the vision/video tower. Each tower linear runs as the container stores it: BF16 through stock `gemm_nt_bias`, or weight-only int8 (`rtn codes=i8 scale=bf16`, per row or per group) through `ktq_gemm_nt_w8_bias`. An int8 tower takes half the memory and computes the same bits as a BF16 tower with the dequantized weights.
- **Fusions and engine contracts:** Fuses decode ops (`addnorm`, `gdn`, `qk`, `gate`) via `ktq_fuse.h` and runs `ktqi_actq` down into decode. Sets `chain_pays = RAD_CHAIN_ALWAYS`, `shape_probe_ok = 1`, `control_vector_ok = 1`, and `RAD_ARCH_MULTI_INSTANCE`.
- **Tensor parallelism (TP2 / TP4):** Row-shards `q|k|v`, `z`, `gate|up`, and `qg`, and column-shards `o`, `ssm_out`, and `down`. Replicates `ssm_ab` and R16 `output.weight`, and zeroes non-media rows on ranks `> 0` before all-reducing scattered media embeddings.

## Routed Claim (`qwen35moe`, Maintenance / Legacy)

Compiled from the same `qwen35_ktq.cpp` source (`QWEN35_KTQ_MOE`) inside `qwen35_ktq.so`:

- **Routed and shared experts:** Runs KTQ routed experts through `MoeQKTQ` (`moe_ktq_gate_up` / `moe_ktq_down`) and serves the shared expert in plain BF16 or KTQ.
- **Tensor parallelism:** Width-shards experts when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`), or assigns whole experts per rank (`n_expert / world` even). Replicates KV projections via `rad_weight_shard_span` when `world > num_key_value_heads`.
- **Speculation and media:** Supports native MTP (with its own routed leg), DFlash/DFlash2 (`tree_pays = 0` on MoE; `--draft-tree` still enables trees), and the vision tower (BF16 or int8 linears, as on the dense claim).
- **Refusals:** Refuses dense containers on the MoE claim, plain BF16 routed experts, uneven expert splits, and non-128-aligned shared widths by name.

## Files

- `qwen35_ktq_plugin.cpp`: Multi-claim ABI 53 entry points for `qwen35` and `qwen35moe` (`ktq` + legacy `exl3`).
- `qwen35_ktq.cpp`: Weight map, graph declaration, and step execution (compiled twice for dense and routed claims).
- `rad_block_attn_gated_ktq.h`, `rad_block_gdn_ktq.h`, `rad_block_mtp_ktq.h`, `rad_block_dflash1_ktq.h`: Architecture-specific blocks.
- Shared helpers in `common/ktq_arch/`: `ktq_dense_op.h`, `ktq_fuse.h`, `rad_block_mlp_ktq.h`, `ktqi_moe_bank.h`, and `rad_block_moe_q_ktq.h`.

## Build and Test

See the [Build Guide](../../docs/BUILD.md) for SDK setup and CMake commands.

- Targets: `qwen35_ktq`, `qwen35_ktq_test`, `qwen35_ktq_claim_test`
- CTest filter: `-R '^qwen35_ktq' -L host`

The host suite runs `qwen35_ktq_test` (graph declaration, TP2/TP4 sharding, step lint, refusals) and `qwen35_ktq_claim_test` (`dlopen` ABI verification).

## See Also

- [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
