# Ready-to-Use Serving Examples

Copy the YAML file for your model family, update `model:` (and `tp:` / `max-model-len:` for your GPUs), and run unmodified stock Radiance `v2.9.0`.

For an unpacked release tarball, set a dual-path `RADIANCE_HOME` so stock Radiance loads your OOT plugins ahead of the stock plugins:

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/gemma4-31b-tp2.yaml
```

If you built from source with `./install.sh` (which links stock plugins into one directory), pass that single directory in `RADIANCE_HOME`:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-31b-tp2.yaml
```

## Serving Configs

Only models that require an OOT delta kernel plugin (`libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4_prefill`, `libr4d_qwen4moe`) set `server.kernels:` (always placing the delta plugin ahead of stock `libr4d,libgeneric,libavx,ktqi,spechub`). Pure `ktqi` models omit `server.kernels:` so stock Radiance auto-loads `ktqi` alongside all stock libraries (`libr4d`, `libgeneric`, `glm`, `libavx`, `spechub`) without hiding any library in multi-model servers. All `*_ktq.so` architecture plugins and `ktqi.so` serve both new KTQ containers and existing published EXL3-V3 containers.

| File | Model Family | Kernel Order | Defaults and Notes |
|---|---|---|---|
| [`hy4-flash-tp2.yaml`](hy4-flash-tp2.yaml) | Tencent Hy4-flash KTQ (TP2) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-window: fixed`, `draft-coupling: on`, `draft-verify: traversal`), native `v2.9.0` vision and chat template, `expert-profile`; `RADIANCE_HY4_ENGRAM_EPS` defaults to `f32` |
| [`hy4-flash-tp4.yaml`](hy4-flash-tp4.yaml) | Tencent Hy4-flash KTQ (TP4) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 4`, `p2p: on`, `tp-wire: wht6`, `placement: all_vram`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-window: fixed`, `draft-coupling: on`, `draft-verify: traversal`), native `v2.9.0` vision and chat template; `RADIANCE_HY4_ENGRAM_EPS` defaults to `f32` |
| [`qwen35-dense-tp2.yaml`](qwen35-dense-tp2.yaml) | Qwen 3.5 / 3.8 Dense (27B, 9B) / Ornith 1.5 9B KTQ | auto-load (`server.kernels` omitted) | `tp: 2` (or `tp: 1` for 9B / 27B on 32 GiB R9700), `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, optional MTP or DFlash2 speculation hints, BF16 vision/video tower |
| [`qwen35-moe-tp2.yaml`](qwen35-moe-tp2.yaml) | Qwen3.5 MoE / Ornith KTQ | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, optional MTP or DFlash2 speculation hints (`draft-coupling: on` refused on DFlash1), BF16 vision tower |
| [`qwen4-35b-a3b-tp2.yaml`](qwen4-35b-a3b-tp2.yaml) | Qwen4-35B-A3B KTQ (Tier 1) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2` (or `tp: 1` on 32 GiB R9700), `p2p: on`, `tp-wire: exact`, `max-model-len: 1048576` (full 1M), `max-num-batched-tokens: 4096`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, `ngram-placement: ram` (FP8 E4M3 `19.07 GiB` or 4-bit per-group affine `~10.7 GiB` PLE; use Docker `--ulimit memlock=-1 --security-opt seccomp=unconfined`), DFlash2 (`num-speculative-tokens: 7`, `draft-coupling: on`, `draft-short-from: 4`, `draft-window: adaptive`, `draft-verify: traversal`, `draft-depth0: on`, replicated drafter layers on by default for TP > 1 via `RADIANCE_DF2_REPL`; INT8 VERIFY on by default) or native 1-layer QSA MTP (`num-speculative-tokens: 1`), optional `state-cache-dtype: f16` (`state_f16`) and `kv-resident` / `kv-host-tokens` (`kv_stream_ok`), supports `qwen4-35b-a3b-ktq-hybrid-df2.recipe` (`i8a8h` trunk + 100% BF16 HyperConn + KTQ routed experts), 27-block BF16 vision/video tower |
| [`gemma4-31b-tp2.yaml`](gemma4-31b-tp2.yaml) | Gemma 4 31B Dense KTQ / EXL3-V3 | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-model-len: 262144`, `max-num-seqs: 8`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: i8`, assistant/MTP head (`num-speculative-tokens: 6`, `draft-window: adaptive`, omit `draft-coupling`), `vision-tower-placement: ram`, Google sampling defaults (`temp: 1.0`, `top-p: 0.95`, `top-k: 64`) |
| [`gemma4-26b-a4b-tp2.yaml`](gemma4-26b-a4b-tp2.yaml) | Gemma 4 26B-A4B MoE KTQ / EXL3-V3 | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-model-len: 262144`, `max-num-seqs: 8`, `max-num-batched-tokens: 4096`, `kv-cache-dtype: i8`, optional DFlash speculation (`draft-coupling: on` refused on DFlash1), BF16 vision/video tower |
| [`ling-air-vl-tp2.yaml`](ling-air-vl-tp2.yaml) | Ling-3.0 / LingSante Air VL / Ling-3.2-air KTQ | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on`, `tp-wire: exact` (TP2 fused `ar_rmsnorm` with `a8g128` coexistence), `max-num-batched-tokens: 2048`, `max-num-seqs: 8`, `kv-cache-dtype: bf16`, serial MTP hints, Air VL vision tower; stock `v2.9.0` `libr4d.so` serves BF16 WMMA MLA expansion natively |
| [`nemotronh-tp2.yaml`](nemotronh-tp2.yaml) | Nemotron-H / Bolt 74B-A9B KTQ | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: bf16` (or `i8` for NoPE attention KV), uncoupled LiLiCorr hints (`draft-coupling: on` refused), optional C-RADIO vision tower |
| [`ripple-65b-tp2.yaml`](ripple-65b-tp2.yaml) | Ricursive Ripple-65B-Preview KTQ | `libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: exact` (or `wht6`), `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`, `draft-window: adaptive`, depth 15), `<think>` reasoning (stock `v2.9.0` lacks Hermes `TAG_WITH_JSON` OpenAI `tools=[...]` parsing) |

## Hy4-flash Chat Template (`hy4-chat-template.jinja`, Legacy)

Stock Radiance `v2.9.0` supports Python `str.format()` natively in `core/text/minja` and includes the native Hy4 vision processor, so `hy4-flash-tp2.yaml` and `hy4-flash-tp4.yaml` no longer need `override-chat-template` or `mm-max-patches: 0`. [`hy4-chat-template.jinja`](hy4-chat-template.jinja) remains in `examples/` as an optional legacy fallback for pre-`v2.9.0` binaries or custom template overrides.

## Example Launch (Hy4-flash KTQ, Unpacked Release Tarball)

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/hy4-flash-tp2.yaml
```
