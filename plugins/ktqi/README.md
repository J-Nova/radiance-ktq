# ktqi -- KTQ linears and token embeddings on RDNA4 (gfx12)

Output plugin: `kernels/ktqi.so` (Plugin ABI 46, interface version 6, `common/ktqimport/include/ktqi_abi.h`).

One codebook: **mad**.

The radiance kernel plugin for KTQ weights: a trellis-coded weight at any rate in 1/8 steps (K = m/16, from 0.125
to 8 bits a weight), decoded on the GPU in the GEMM itself. Device code targets gfx12 (`gfx1201`, `gfx1200`, or
`gfx12-generic`; the loader prefers an exact-chip object first). Host code and host unit tests build and run without a GPU.

## What it serves

Rows of the op `ktqi_dense` (radiance picks the path by the launch's real rows and the act mode):

| row | act | what it does |
|-----|-----|--------------|
| `ktqi_gemm_nt` | f16 / bf16 | the f16 WMMA kernel. Below 512 rows it is the whole linear; from 512 rows a two-pass prefill (T2: the decoded plane once per launch). |
| `ktqi_gemm_nt_a8` | `a8t`, `a8g128`, `a8g256`, `a8g512`, `a8g1024` | the A8 path from 129 real rows: rows rotated and quantised to int8 once (actq), the trellis decoded once per column chunk into an int8 plane (wdec8), then radiance's i8a8 GEMM. Below 129 rows it falls back to the f16 row. mad at `a8g128` with 1 to 8 rows takes the byte-sum GEMV (`ktqi_mad.hip.h`). |
| `ktqi_actq` | (producer side) | the A8 quantiser for up to six consumers of one x (AQ, interface version 6): optional pre stage (rmsnorm, silu_mul, gelu_mul, mul, sigmoid_mul), residual add, packed rows. |
| `ktqi_rerank` | (head) | logit rerank against an ktqi head for the drafter's candidates (up to 256 a row). |
| `embed_ktqi_gather` / `ref_embed_ktqi` | (token table) | the token embedding gathered from an ktqi trellis table: device row and host row (the reference). |
| `embed_tq_gather` / `ref_embed_tq` | (token table) | the token embedding from a table-quantised fwht128 table: device and host rows. |

INT8 VERIFY (opt-in, default off; tuning notes and measurements: `docs/PERFORMANCE.md`): with `KTQI_INT8_VERIFY=1` in the environment a mad `a8g128` launch of 17 to 128 rows
(the speculative verify at 3..16 sequences, short prompts) runs on the A8 path's int8 rows (`nt_pass_i8`: iu8 WMMA, the A8
path's int sums, folded exactly a 128-feature block; the producers' AQ planes from 17 rows) instead of the f16 row -- int8
activations, so another output. Unset, nothing changes (`test_ks` checks both).

Codebook: **mad** (IQR's computed code on the int8 grid, byte-sum form; the linears, the A8 path and the token table). Any other
codebook name is refused by name (`RAD_E_DTYPE` at the op's parse, `RAD_E_FORMAT` at the encoding
read), so a container that names one fails at load.

Per-weight activation modes come from the container's `ktq.act.<weight>` key (`common/ktqimport/include/ktq_act.h`): `f16`, `a8t`,
`a8g<N>` (N a multiple of 128). A value the parser does not know is refused, never read as f16.

Not in this plugin: the int4-activation (A4) path and the V1 / V2 f16 kernels.

ABI 46 kernel chaining: `ktqi` exports `rad_kernel_chain` (returning 2 for all 9 device rows) with `r4dchain` decode/verify kernel forms for `M <= 64`, wave-uniform buffer descriptors (`ktqi_uniform_ptr`), and `TH_LOAD_NT` non-temporal loads for streaming MoE weights. Prefill paths (`M > 64`, T2, A8) remain unchained.

## MoE: routed experts (`moe_ktq_gate_up`, `moe_ktq_down`)

The gate/up and the down projection of a routed mixture of experts whose weights are ktqi records -- the same record,
`suh` / `suh.1` / `svh` planes and rates as a trunk weight, so `ktqquant` / `ktqimport` make an expert exactly as they
make a trunk linear (gate_up stacked: gate rows then up rows with `suh.1`; down plain). The contract is
`common/ktqimport/include/ktqi_moe_abi.h` (interface version 5): radiance-exl3's two ops (routing by `sorted_tok` /
`expert_offset`, one weight TABLE a plane a parity class, `h_rot`) on the STOCK op names and schema
(ktq/include/ktq_abi.h) -- the `dtype` slot carries the format's rate (ktqi_rate_parse; a stock value is refused),
`codebook` is `mad`, `a_rot` = 0, `bi` / `xring` 0 only -- so the stock and the ktqi libraries load into one registry.

| row | domain | what it does |
|-----|--------|--------------|
| `ktqi_moe_gate_up` | device | units pass, then a workgroup a (unit, 128 output columns): token rows gathered, x `suh` / `suh.1`, rotated; both halves decoded in registers; f16 WMMA; output rotation x `svh`; `h = f16(glu(gate) * up)` (`silu` default or `gelu_tanh` via `glu`), both sides clipped to `limit` with `limit > 0`; with `h_rot = 1` rotated by down's `suh` |
| `ktqi_moe_down` | device | the same over the sorted `h` rows (read as given with `h_rot = 1`), bf16 `y` |
| `ref_moe_ktqi_gate_up`, `ref_moe_ktqi_down` | host | the references (`moe_ref.c`): the contract step for step, the oracle's decode |

- **Forms.** DECODE (a pass of at most 16 tokens: one 16-row tile a workgroup, the workgroup rotates its own rows, two
  dispatches an op) and PREFILL (4 tiles = 64 rows a workgroup, a prep dispatch rotates the rows, three dispatches). Both
  give the same bits for a row (`test_moe` B). `KTQI_MOE_FORM=decode|prefill` forces one (tests, benches).
- **Units.** `ktqi_moe_units_kernel` turns `expert_offset` into (expert, row range) units once a launch and zeroes the
  rows no expert owns; an empty expert costs nothing, a long run is several units. The scratch holds the unit table and
  the rotated rows; nothing persists between launches (no counters).
- **Activations: f16** (the input rotated to fp16, f16 WMMA) -- the shared stock schema carries no activation key; the
  dense op's A8 path starts at 129 real rows of ONE weight; a routed run is rarely that long, so an A8 form for experts
  is its own design (open).
- **Numerics.** A row's arithmetic is the dense linear's (`rotate128`, one WMMA a 16 k ascending, `epilogue_block`).
  Against the host reference the device is within rounding, not byte-identical (the rotation's single rounding, WMMA sum
  order): `test_moe` bounds `h` at max |ref| / 256 and `y` at one bf16 ulp of the largest output (max |ref| / 128).
- **Not carried over from the ktqr4d MoE library** (each would be its own port): the `a_rot = 1` form
  (`moe_ktq_prep_gu` writes it; the rows refuse `a_rot = 1`), the fused `moe_ktq_gate_up_down`, the `_mod4` four-class
  forms and classes of different width (the intra-expert width split for TP2 / TP4), the persistent / counter launches,
  the staged K loops, and the T2 two-pass form for long runs. `bi` and `xring` exist in the shared schema; the rows refuse a nonzero value.
- **Tensor parallelism: experts whole on their rank.** At W ranks the routed block gives rank r the experts
  `[r E / W, (r + 1) E / W)` whole (expert parallel; E / W must be even for the two parity tables), each rank runs these
  ops over its own tables, and the block's all-reduce sums the ranks' gathered outputs; no rank holds a slice of an
  expert. Declared and stepped under the test fakes at TP1 and TP2 (`arch_test`); TP4 is the same split (32 of 128 a
  rank) and has not been run. An architecture that slices every expert
  (qwen4exp's parity split) is refused for ktqi experts until the two-width / `_mod4` forms exist.
- **Architecture.** `common/ktq_arch/rad_block_moe_q_ktq.h` (the shared `MoeQKTQ` block) reads an expert in the `ktqi` scheme as format 15
  (`Config::expert_ktqi`) and declares / issues these ops (`declare_ktqi`, `issue_ktqi`): two parity tables a plane,
  `h_rot = 1`, `a_rot = 0`, each projection at its own rate (the `dtype` slot), the block's `swiglu_limit` as the op's
  `limit`. The op names and the schema match the core-KTQ family's, so the stock and the ktqi kernel libraries load
  together; the rows are separated by their constraints (codebook `mad`, `a_rot` = 0) and refuse a `dtype` value they do
  not decode, by name. Both `qwen35moe_ktq` and `bailing_ktq` build on `MoeQKTQ`; `gemma4_ktq` issues the same ops
  directly in `Gemma4Moe`.

### The codebook hook

Everything above sits on ONE decode on each side; nothing else in the MoE files names a codebook:

- **Host:** `ktqi_decode_what_rows()` (`common/ktqimport/common/ktqi_decode.h`), which `moe_ref.c` calls once an expert.
  Its codebook is `ktqi_codebook_value(state, cb)`.
- **Device:** the rate policy `R` of `ktqi_rate.hip.h`, a template parameter of every kernel in `ktqi_moe.hip.h` (used
  in exactly one line, `plan.decode(w)` in `moe_pass`). The mad-only shortcuts of the dense decode form (DQ: grid indices
  into the WMMA, the byte-sum GEMV) are deliberately not used by the MoE kernels.

A new codebook `X` implements:

1. `ktqi_decode.h` / `.c`: an `KTQI_CB_X` id, its name in `ktqi_codebook_name` / `_from_name`, and
   `ktqi_codebook_value(state, KTQI_CB_X)` -> the fp16 bits of a 16-bit state's value (the oracle; the encoding's
   transform then reads `X/h128/k<rate>`).
2. `ktqi_rate.hip.h`: rate policies with `R::NW`, `R::words(m)`, `R(lane, m)` (the lane plan: `woff[2][NW]`) and
   `v8h decode(const unsigned (&w)[2][NW])` returning the lane's WMMA A fragment of fp16 values -- for the existing
   `RateInt` / `RateFrac` that is one more arm of `ktqi_fin16<CB>` / `ktqi_hash4<CB>` (the state extraction, the lane
   plans and the fractional rates are codebook-free).
3. Split translation units `ktqi_moe_X_{int,frac}.hip` (as `ktqi_moe_mad_{int,frac}.hip`) exporting `ktqi_launch_moe_X`, one more
   case in `moe.c`'s `op_launch`, and `X` in the rows' `RAD_CIN("codebook", ...)` (`rows.c`).

`tests/ktqi_gpu_test.hip` section A checks a policy's decode against the oracle bit for bit at every rate; `test_moe`
then needs no change (its cases name the codebook once, in `moe_fixture.h`).

## Files

- `rows.c`: the rows, their constraints (codebook, act, K and N in 128s), and the shape hook.
- `nt.c`: the host side of `ktqi_gemm_nt` and `_a8`: operands, dispatch, the scratch arenas, the record's layout hooks.
- `ktqi_nt.hip.h`, `ktqi_nt_mad_int.hip`, `ktqi_nt_mad_frac.hip`: the f16 kernel (mad). `ktqi_rate.hip.h`: the decode
  policies (integer and fractional rates, the lane plans in `ktqi_plan*.h`).
- `ktqi_a8*.hip`, `ktqi_8a8.hip.h`, `ktqi_a8.h`, `ktqi_a8_dev.h`: the A8 path. `ktqi_mad.hip.h`: the mad GEMV.
- `ktqi_rerank.hip`, `rerank.c`, `rerank_ref.c`: the rerank row and its host reference.
- `embed_ktqi.*`, `embed_tq.*`: the two token-embedding gathers.
- `moe.c`, `moe_ref.c`, `ktqi_moe.hip.h`, `ktqi_moe_mad_int.hip`, `ktqi_moe_mad_frac.hip`, `ktqi_moe_dev.h`, `ktqi_moe.h`: the routed-expert rows
  (host side and layout hooks, host reference, kernels; the imported parts are named in the root NOTICE).
- The oracle (every decoder is checked against it) is `common/ktqimport/common/ktqi_decode.c`; the record's encoding is
  `common/ktqimport/include/ktqi_encoding.h` (transform `<codebook>/h128/k<rate>`, `/r16` for the head's row order).

## Build

```
cmake -S . -B build-ktqi -G Ninja -DCMAKE_PREFIX_PATH=<radiance install, plugin ABI 46> -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_BAILING=OFF
cmake --build build-ktqi -j
```

With HIP and `RAD_GPU_TARGETS` including gfx1201, gfx1200 or gfx12-generic the library and the device tests build; without it the library is
left out and the host tests still build. `KTQI_BUILD_ID` sets the build id the plugin reports.

## Test

- Host (no device): `ctest --test-dir build-ktqi -L host --output-on-failure` -- `ktqi_plan_test`, `ktqi_plan_tab_test`,
  `ktqi_slot_test`, `ktqi_twopass_host_test` (the A8 arithmetic, the arena, dispatch and refusals with the launchers
  stubbed), `ktqi_rerank_host_test`, `embed_ktqi_test` (the embedding host rows against the oracle, bit for bit, mad),
  `ktqi_moe_host_test` (the routed-expert reference against the oracle's whole-weight decode in double; table forms,
  classes, the `h_rot` pair, the zero rule; the limit; the refusals), and `ktqi_moe_schema_test` (built automatically
  when the installed SDK prefix provides `ref-headers/ktq_abi.h`).
- Device (a gfx12 card): `ctest --test-dir build-ktqi -L gpu --output-on-failure` -- `ktqi_gpu_test`, `ktqi_twopass`
  (and `ktqi_twopass_nofuse`, the A8 path's two passes), `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`,
  `embed_ktqi_gpu_test`, `ktqi_moe` (the routed-expert rows against the host reference on synthetic experts:
  K 2 .. 6, 2.5, 4.125, 0.5, 7.625; 1 .. 64 experts; top_k 1 / 2 / 8; 1 .. 700 tokens; empty experts, protected rows,
  dropped slots; the bit-exact invariants; the refusals).
- Timing: `bench_twopass <path/to/ktqi.so> --rate 4 --codebook mad --modes f16,a8,a8x,phases` (a driver, not a test).
- Timing of the routed rows beside the dense row: `test_moe <path/to/ktqi.so> --bench` (a driver, not a test).

`cmake --install build-ktqi` installs the kernel plugin as `${RAD_PLUGIN_INSTALL_HOME}/kernels/ktqi.so`.

The path a launch takes follows from its shape and act mode alone. The device tests and the bench compare each fast
form with the form it replaces through test pins (`ktqi_pin.h`, `ktqi_test_pin`, reached by `dlsym`): the A8
threshold and chunk, the decode form's K split, the mad GEMV, the one-row DOT form, the two-pass prefill form, the
residual rmsnorm's split and the fused A8 GEMM. A served engine never sets them.
