# qwen35_ktq -- the Qwen3.5 / 3.6 / 3.8 dense and routed architectures with KTQ weights

Output plugin: `architectures/qwen35_ktq.so` (multi-claim Plugin ABI 48: `(qwen35, ktq)` and `(qwen35moe, ktq)`).

One codebook for the ktqi weights: **mad**.

The radiance architecture plugin for the dense text models of the Qwen3.5 / 3.6 / 3.8 family whose linear layers are
KTQ weights (plugin `ktqi`). Radiance at plugin ABI 48. It declares the model's graph (the names map, the
blocks, the ops) and does not run kernels itself; the linears are `ktqi_dense` and the token table is `embed_ktqi`.

## What it serves

- **The trunk**: the decoder layers of the family: gated attention layers, gated delta-net (GDN, linear-attention)
  layers, the gated MLP, rmsnorm, rope. The blocks are `rad_block_attn_gated_ktq.h`, `rad_block_gdn_ktq.h`,
  `rad_block_mlp_ktq.h`.
- **The linears**: each KTQ weight is served through `ktqi_dense` at the rate its container carries (any rate in
  1/8 steps), with codebook mad (the one codebook), and the activation mode of its `ktq.act.<weight>` key (f16, a8t, a8g<N>).
  `ktq_dense_op.h` checks each weight's encoding and picks its mode; a mode no kernel serves fails the load by name.
- **The token embedding**: `token_embd.weight` as a ktqi trellis table (`embed_ktqi`, codebook mad, rows
  natural or R16), as a table-quantised fwht128 table (`embed_tq`), or as a plain bf16 table.
- **The head**: `output.weight` as a ktqi head in R16 row order (the rows of the head are stored permuted), and the
  drafter's candidates rescored against it by `ktqi_rerank` (at TP1, TP2, and TP4).
- **The drafter**: DFlash (`rad_block_dflash1_ktq.h`) or DFlash2 (Radiance SDK `rad_block_dflash2.h`) when the
  container carries a `draft.` block, fed by the trunk's taps. DFlash2 logits are rescored against the trunk's head
  directly via `ktqi_rerank` (or against `dflash.rerank_head` if present).
- **The decode step**: small ops fused where a kernel serves them (`ktq_fuse.h`: `addnorm`, `gdn`, `qk`, `gate`). The A8
  activation quantiser (AQ) feeds the linears its rows directly, also in the decode band for the mad GEMV. The test
  compares each with the chain it replaces through test pins (`KtqTestPins`, `ktq_dense_op.h`) that nothing in a
  served engine sets.
- **Multi-instance** (`rad_arch_multi_instance`), as `qwen35_fp8` and `gemma4_ktq`: every per-instance state is
  indexed by slot, so two engines in one process (a fleet with two Qwen3.5 / 3.8 KTQ models) serve their own.

Not served: the V1 / V2 `ktq` containers (no importer for them in this tree).

**Tensor parallel (TP2 / TP4).** The trunk's ktqi weights serve sharded: the loader cuts each plane in its own
elements (the record by 16-row groups, suh / suh.1 along K, svh along the rows), so the rank owns its rows of a
row-parallel projection (q|k|v, z, gate|up, qg) or its K of a column-parallel one (o, ssm_out, down); the row-parallel
outputs carry an `all_reduce`. The fused GDN a | b (`ssm_ab`) serves whole on every rank -- its a / b rows are not a
slice of the trellis record -- and the block reads the rank's own value heads' gate and beta as column views of the
full output. The R16 head (the rows stored permuted) likewise serves whole on every rank, over the whole vocabulary
(the engine reads rank 0); a natural-order ktqi head row-shards with the vocabulary. The trellis token table is read
whole on every rank, as at one rank (and when media is active at TP2/TP4, rank > 0 zeros non-media rows and
all-reduces after scattering media embeddings). `ktqi_rerank` rescores DFlash2 candidates against the trunk's head at
TP1, TP2, and TP4.

## The routed claim (`qwen35moe`)

The same `qwen35_ktq.so` multi-claim plugin compiles a second translation unit (`qwen35_ktq_plugin.cpp` dispatching
both `qwen35_ktq` and `qwen35moe_ktq`, plus legacy `exl3` compat claims) that serves the routed
family -- Ornith-1.5-35B-A3B and Qwen 3.5 MoE: arch `qwen35moe`, quant `ktq`.

- **The trunk**: the dense claim's trunk as above (gated attention with `bf16`/`i8`/`i4r`/`i6r` KV cache, GDN with optional `state-cache-dtype: f16`, `ktqi_dense` linears, `embed_ktqi`, the R16 head, and `control_vector_ok`). The dense MLP is not served.
- **The routed experts**: the checkpoint's experts arrive as ktqi records (any rate in 1/8
  steps, codebook mad; `plugins/ktqquant` writes them as
  `blk.<L>.ffn_{gate_up,down}_exps.<E>.weight`) and the shared MoE block
  (`common/ktq_arch/rad_block_moe_q_ktq.h`, `MoeQKTQ`) runs them through `moe_ktq_gate_up` /
  `moe_ktq_down` (the interface of `common/ktqimport/include/ktqi_moe_abi.h`): the stock op
  names and schema, the format's rate in the `dtype` slot, `codebook` mad, `a_rot` = 0.
- **The shared expert**: supports plain bf16 or `ktqi` weights (`blk.<L>.ffn_{gate_up,down}_shexp.weight`), running on the block's parallel dense arm.
- **Tensor parallelism: width-sharded or expert-parallel.** When `moe_intermediate_size` divides `world * 128`
  (unless `RADIANCE_EXPERTS_WHOLE=1`), each rank shards every expert by width (`N / world`); otherwise each rank owns a
  contiguous run of whole experts (`n_expert` must divide by `W`, and the per-rank count must be even for the parity
  tables). The router stays replicated and the per-layer collective adds the partials; the shared expert's width slices
  by columns. When `world > num_key_value_heads`, KV projections replicate across rank pairs via `rad_weight_shard_span`.
- **The MTP head**: the container's own head, with its own routed leg (its own experts and
  shared arm) under the same block.
- **DFlash / DFlash2**: the container's `draft.` drafter (`DFlashDraftModel` or `DFlash2DraftModel`)
  beside the experts when `--num-speculative-tokens` is positive, replacing the MTP head. On MoE, `probe()` sets
  `tree_pays = 0` so linear verification is the default; passing explicit `--draft-tree` enables tree verification.
- **Media**: the stock vision tower beside the experts when the container carries one and the
  deployment asked for media.
- **Refused by name**: a dense container (that is `qwen35`), experts in a form the ktqi rows
  do not serve (plain bf16), an uneven expert split, and a shared width that does not divide into
  128-blocks over the ranks.

## Files

- `qwen35_ktq_plugin.cpp`: multi-claim ABI 48 entry points for `qwen35` and `qwen35moe` (`ktq` + legacy `exl3`).
- `qwen35_ktq.cpp`: the architecture: the names map, the declaration of the graph, the step's ops (compiled twice via `QWEN35_KTQ_MOE` for dense and routed claims).
- `qwen35_ktq.h`: internal declarations between `qwen35_ktq.cpp` and `qwen35_ktq_plugin.cpp`.
- `rad_block_attn_gated_ktq.h`, `rad_block_gdn_ktq.h`, `rad_block_mtp_ktq.h`, `rad_block_dflash1_ktq.h`: Qwen3.5 attention, GDN, MTP, and DFlash1 blocks.
- Shared helpers in `common/ktq_arch/`: `ktq_dense_op.h`, `ktq_fuse.h`, `rad_block_mlp_ktq.h`, `ktqi_moe_bank.h`, and `rad_block_moe_q_ktq.h` (`MoeQKTQ`).

## Build and test

```bash
cmake -S . -B build-qwen35 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance install, plugin ABI 48> \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=ON -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_BAILING=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF
cmake --build build-qwen35 -j
ctest --test-dir build-qwen35 -L host --output-on-failure
```

The host suite runs `qwen35_ktq_test` and `qwen35_ktq_claim_test` (`dlopen(RTLD_NOW)` ABI check for `qwen35_ktq.so`
across both dense and routed claims). `tests/qwen35_ktq_test.cpp` declares the architecture on fake containers (a mixed
container whose weights answer ktqi encodings) and checks the refusals (an unknown act value, a shared-input group
given two act modes, a 256-row ssm_ab) and the tensor-parallel split: the ktqi planes declared at the rank's extents
(TP2, row and column shards), the whole container at TP2 / TP4 (sharded trunk, whole R16 head with the whole-vocab
logits, whole ssm_ab and trellis table, one all_reduce a row-parallel output, the step lint clean at both edge
ranks). It needs no GPU; the device rows are checked by the ktqi tests (which cover the sliced planes through the
layout hooks and a launch).

The routed build is in the same test (`test_moe_ktqi`): the second translation unit on a fake
routed container -- the two builds' mutual refusals, plain bf16 experts, a codebook the ktqi
read refuses, an uneven expert-parallel split, a shared width that does not divide over the
ranks, the full 64-layer declaration (64 routed expert pairs, 48 GDN, 16 full attention) and
the step (the plugin's norm leg, the routed ops, the shared gate).

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
