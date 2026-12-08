# Ready-to-Use Serving Examples

Copy the YAML file for your model family, update `model:` (and `tp:` / `max-model-len:` for your GPUs), and run unmodified stock Radiance `v2.6.0`.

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

Delta kernel plugins (`libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`) always come first in `server.kernels`, ahead of stock `libr4d`, `libavx`, `ktqi`, and `spechub`. All `*_ktq.so` architecture plugins and `ktqi.so` serve both new KTQ containers and existing published EXL3-V3 containers.

| File | Model Family | Kernel Order | Defaults and Notes |
|---|---|---|---|
| [`hy4-flash-tp2.yaml`](hy4-flash-tp2.yaml) | Tencent Hy4-flash KTQ (TP2) | `libr4d_hy4flash,libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-window: fixed`, `draft-coupling: on`, `draft-verify: traversal`), `mm-max-patches: 0`, `override-chat-template`, `expert-profile`; `RADIANCE_HY4_ENGRAM_EPS` defaults to `f32` |
| [`hy4-flash-tp4.yaml`](hy4-flash-tp4.yaml) | Tencent Hy4-flash KTQ (TP4) | `libr4d_hy4flash,libr4d,libavx,ktqi,spechub` | `tp: 4`, `p2p: on`, `tp-wire: wht6`, `placement: all_vram`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-window: fixed`, `draft-coupling: on`, `draft-verify: traversal`), `mm-max-patches: 0`, `override-chat-template`; `RADIANCE_HY4_ENGRAM_EPS` defaults to `f32` |
| [`qwen35-dense-tp2.yaml`](qwen35-dense-tp2.yaml) | Qwen 3.5 / 3.8 Dense (27B, 9B) / Ornith 1.5 9B KTQ | `libr4d,libavx,ktqi,spechub` | `tp: 2` (or `tp: 1` for 9B / 27B on 32 GiB R9700), `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, optional MTP or DFlash2 speculation hints, BF16 vision/video tower |
| [`qwen35-moe-tp2.yaml`](qwen35-moe-tp2.yaml) | Qwen3.5 MoE / Ornith KTQ | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, optional MTP or DFlash2 speculation hints (`draft-coupling: on` refused on DFlash1), BF16 vision tower |
| [`qwen4-35b-a3b-tp2.yaml`](qwen4-35b-a3b-tp2.yaml) | Qwen4-35B-A3B KTQ (Beta / WIP) | `libr4d_qwen4moe,libr4d,libavx,ktqi,spechub` | `tp: 2` (or `tp: 1` on 32 GiB R9700), `p2p: on`, `tp-wire: exact`, `max-model-len: 1048576` (full 1M), `max-num-batched-tokens: 4096`, `max-num-seqs: 8`, `kv-cache-dtype: i8`, `ngram-placement: ram` (lossless FP8 E4M3 PLE `19.07 GiB`; use Docker `--ulimit memlock=-1 --security-opt seccomp=unconfined`), DFlash2 (`num-speculative-tokens: 7`, `draft-coupling: on`, `draft-short-from: 4`, `draft-window: adaptive`, `draft-verify: traversal`, `draft-depth0: on`, replicated drafter layers on by default for TP > 1 via `RADIANCE_DF2_REPL`; INT8 VERIFY on by default) or native 1-layer QSA MTP (`num-speculative-tokens: 1`), optional `state-cache-dtype: f16` (`state_f16`) and `kv-resident` / `kv-host-tokens` (`kv_stream_ok`), supports `qwen4-35b-a3b-ktq-hybrid-df2.recipe` (`i8a8h` trunk + 100% BF16 HyperConn + KTQ routed experts), 27-block BF16 vision/video tower |
| [`gemma4-31b-tp2.yaml`](gemma4-31b-tp2.yaml) | Gemma 4 31B Dense KTQ / EXL3-V3 | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-model-len: 262144`, `max-num-seqs: 8`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: i8`, assistant/MTP head (`num-speculative-tokens: 6`, `draft-window: adaptive`, omit `draft-coupling`), `vision-tower-placement: ram`, Google sampling defaults (`temp: 1.0`, `top-p: 0.95`, `top-k: 64`) |
| [`gemma4-26b-a4b-tp2.yaml`](gemma4-26b-a4b-tp2.yaml) | Gemma 4 26B-A4B MoE KTQ / EXL3-V3 | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-model-len: 262144`, `max-num-seqs: 8`, `max-num-batched-tokens: 4096`, `kv-cache-dtype: i8`, optional DFlash speculation (`draft-coupling: on` refused on DFlash1), BF16 vision/video tower |
| [`ling-air-vl-tp2.yaml`](ling-air-vl-tp2.yaml) | Ling-3.0 / LingSante Air VL / Ling-3.2-air KTQ | `libr4d_bailing,libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: exact` (TP2 fused `ar_rmsnorm` with `a8g128` coexistence), `max-num-batched-tokens: 2048`, `max-num-seqs: 8`, `kv-cache-dtype: bf16`, serial MTP hints, Air VL vision tower |
| [`nemotronh-tp2.yaml`](nemotronh-tp2.yaml) | Nemotron-H / Bolt 74B-A9B KTQ | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: wht6`, `max-num-seqs: 8`, `kv-cache-dtype: bf16` (or `i8` for NoPE attention KV), uncoupled LiLiCorr hints (`draft-coupling: on` refused), optional C-RADIO vision tower |
| [`ripple-65b-tp2.yaml`](ripple-65b-tp2.yaml) | Ricursive Ripple-65B-Preview KTQ | `libr4d_ricursive,libr4d,libavx,ktqi,spechub` | `tp: 2`, `p2p: on`, `tp-wire: exact` (or `wht6`), `max-num-seqs: 8`, `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`, `draft-window: adaptive`, depth 15), `<think>` reasoning (stock `v2.6.0` lacks Hermes `TAG_WITH_JSON` OpenAI `tools=[...]` parsing) |

## Hy4-flash Chat Template (`hy4-chat-template.jinja`)

Stock Radiance (`core/text/minja`) does not implement Python `str.format()`, which the default Hy4-flash checkpoint chat template uses. [`hy4-chat-template.jinja`](hy4-chat-template.jinja) reproduces the same prompt format with Jinja `~` concatenation so `/v1/chat/completions`, thinking, and tool calls work on stock Radiance `v2.6.0`.

`hy4-flash-tp2.yaml` and `hy4-flash-tp4.yaml` set `override-chat-template: examples/hy4-chat-template.jinja`, which resolves relative to the repository root or an unpacked release tarball root. If you launch `radiance` from another working directory, update `override-chat-template` to `/path/to/hy4-chat-template.jinja`.

## Example Launch (Hy4-flash KTQ, Unpacked Release Tarball)

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/hy4-flash-tp2.yaml
```
