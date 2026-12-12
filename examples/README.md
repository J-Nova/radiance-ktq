# Ready-to-Use Serving Examples

Copy the YAML file for your model family, update `model:` (and `tp:` / `max-model-len:` for your GPUs), and run unmodified stock Radiance `v2.9.0`.

With an unpacked release tarball, prepend your OOT plugin directory to `RADIANCE_HOME`:

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/gemma4-31b-tp2.yaml
```

With a local `./install.sh` build (stock plugins already linked), pass that single directory:

```bash
RADIANCE_HOME=~/.local/share/radiance radiance --config examples/gemma4-31b-tp2.yaml
```

## Serving Configs

Delta kernel plugins (`libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4_prefill`, `libr4d_qwen4moe`) must precede stock `libr4d` in `server.kernels`. All `*_ktq.so` plugins serve both KTQ and legacy EXL3-V3 containers.

| File | Model Family | Kernel Order | Key Defaults |
|---|---|---|---|
| [`hy4-flash-tp2.yaml`](hy4-flash-tp2.yaml) | Tencent Hy4-flash KTQ (TP2) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-coupling: on`), native `v2.9.0` vision/chat, `expert-profile` |
| [`hy4-flash-tp4.yaml`](hy4-flash-tp4.yaml) | Tencent Hy4-flash KTQ (TP4) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 4`, `placement: all_vram`, `tp-wire: wht6`, `kv-cache-dtype: i8`, DFly2 depth 5, native `v2.9.0` vision/chat |
| [`qwen35-dense-tp2.yaml`](qwen35-dense-tp2.yaml) | Qwen 3.5-3.8 Dense / Ornith 9B | `libr4d,libavx,ktqi,spechub` | `tp: 2` (or `tp: 1` on 32 GiB), `tp-wire: wht6`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen35-moe-tp2.yaml`](qwen35-moe-tp2.yaml) | Qwen 3.5 MoE / Ornith (Legacy) | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen4-35b-a3b-tp2.yaml`](qwen4-35b-a3b-tp2.yaml) | Qwen4-35B-A3B KTQ (Tier 1) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libavx,ktqi,spechub` | `tp: 2` (or `tp: 1`), `tp-wire: exact`, `max-model-len: 1048576`, `kv-cache-dtype: i8`, `ngram-placement: ram` (FP8/4-bit PLE), DFlash2 (`draft-coupling: on`, `draft-short-from: 4`) or MTP, BF16 vision |
| [`gemma4-31b-tp2.yaml`](gemma4-31b-tp2.yaml) | Gemma 4 31B Dense | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `max-model-len: 262144`, `kv-cache-dtype: i8`, assistant head (`num-speculative-tokens: 6`), `vision-tower-placement: ram`, Google sampling defaults |
| [`gemma4-26b-a4b-tp2.yaml`](gemma4-26b-a4b-tp2.yaml) | Gemma 4 26B-A4B MoE | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `max-model-len: 262144`, `kv-cache-dtype: i8`, optional DFlash (no `draft-coupling`), BF16 vision |
| [`ling-air-vl-tp2.yaml`](ling-air-vl-tp2.yaml) | Ling 3.0 / 3.1 Air VL / 3.2 | `libr4d_bailing,libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: exact`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: bf16`, serial MTP hints, Air VL vision |
| [`nemotronh-tp2.yaml`](nemotronh-tp2.yaml) | Nemotron-H / Bolt 74B-A9B | `libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: bf16` (or `i8`), uncoupled LiLiCorr hints, optional C-RADIO vision |
| [`ripple-65b-tp2.yaml`](ripple-65b-tp2.yaml) | Ripple-65B-Preview KTQ | `libr4d_ricursive,libr4d,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: exact` (or `wht6`), `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`), `<think>` reasoning |

Notes:
- For Qwen4 PLE in Docker, pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host RAM and `io_uring` work cleanly.
- Stock Radiance `v2.9.0` natively handles Hy4 vision and Jinja `str.format()`. [`hy4-chat-template.jinja`](hy4-chat-template.jinja) stays only as a legacy fallback.
