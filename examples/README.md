# Ready-to-Use Serving Examples

Copy the YAML file for your model family, update `model:` (and `tp:` / `max-model-len:` for your GPUs), and run unmodified stock Radiance `v2.10.1`.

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

Only models that need an OOT delta kernel plugin (`libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4_prefill`, `libr4d_qwen4moe`, `libr4d_nemochonk`) set `server.kernels:` (always placing the delta plugin ahead of stock `libr4d,libgeneric,libavx,ktqi,spechub`). Pure `ktqi` models omit `server.kernels:` so stock Radiance auto-loads `ktqi` alongside all stock libraries without hiding any library in multi-model servers. All `*_ktq.so` plugins serve both KTQ and legacy EXL3-V3 containers.

| File | Model Family | Kernel Order | Key Defaults |
|---|---|---|---|
| [`hy4-flash-tp2.yaml`](hy4-flash-tp2.yaml) | Tencent Hy4-flash KTQ (TP2) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-coupling: on`), native `v2.9.0` vision/chat, `expert-profile` |
| [`hy4-flash-tp4.yaml`](hy4-flash-tp4.yaml) | Tencent Hy4-flash KTQ (TP4) | `libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 4`, `placement: all_vram`, `tp-wire: wht6`, `kv-cache-dtype: i8`, DFly2 depth 5, native `v2.9.0` vision/chat |
| [`qwen35-dense-tp2.yaml`](qwen35-dense-tp2.yaml) | Qwen 3.5-3.8 Dense / Ornith 9B | auto-load (`server.kernels` omitted) | `tp: 2` (or `tp: 1` on 32 GiB), `tp-wire: wht6`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen35-moe-tp2.yaml`](qwen35-moe-tp2.yaml) | Qwen 3.5 MoE / Ornith (Legacy) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen4-35b-a3b-tp2.yaml`](qwen4-35b-a3b-tp2.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP2 Lossless Default) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: exact`, `prefill-span: 2`, `embedding-placement: vram`, `max-model-len: 1048576`, `kv-cache-dtype: i8`, `ngram-placement: ram`, native MTP `k=6` (or DFlash2), BF16 vision |
| [`qwen4-35b-a3b-tp2-fast.yaml`](qwen4-35b-a3b-tp2-fast.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP2 Max-Speed) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `prefill-span: 2`, `state-cache-dtype: f16`, `embedding-placement: vram`, native MTP `k=6` (+ `RADIANCE_HC_QUANT_E4M3=1`: `404.5 t/s` @ `300 W`, `378.5 t/s` @ `210 W`) |
| [`qwen4-35b-a3b-tp1.yaml`](qwen4-35b-a3b-tp1.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP1 32 GiB) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 1`, `prefill-span: 2`, `max-model-len: 262144`, `kv-cache-dtype: i8`, `ngram-placement: ram`, `vision-tower-placement: ram` (fits `m575-bf16lite` at `256k`), native MTP `k=6` (or DFlash2) |
| [`gemma4-31b-tp2.yaml`](gemma4-31b-tp2.yaml) | Gemma 4 31B Dense (Tier 1) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: wht6`, `max-model-len: 262144`, `kv-cache-dtype: i8`, assistant head (`num-speculative-tokens: 6`), `vision-tower-placement: ram`, Google sampling defaults |
| [`gemma4-26b-a4b-tp2.yaml`](gemma4-26b-a4b-tp2.yaml) | Gemma 4 26B-A4B MoE (Tier 1) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: wht6`, `max-model-len: 262144`, `kv-cache-dtype: i8`, optional DFlash (no `draft-coupling`), BF16 vision |
| [`ling-air-vl-tp2.yaml`](ling-air-vl-tp2.yaml) | Ling 3.0 / 3.1 Air VL / 3.2 | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: bf16`, serial MTP hints, Air VL vision |
| [`nemotronh-tp2.yaml`](nemotronh-tp2.yaml) | Nemotron-H / Bolt 74B-A9B | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: bf16` (or `i8`), uncoupled LiLiCorr hints, optional C-RADIO vision |
| [`nemotron35-embed-8b-tp1.yaml`](nemotron35-embed-8b-tp1.yaml) | Nemotron-3.5-Embed 8B KTQ (Tier 4) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional embedding, zero KV cache, BF16 Pixtral vision |
| [`nemotron35-rerank-8b-tp1.yaml`](nemotron35-rerank-8b-tp1.yaml) | Nemotron-3.5-Rerank 8B KTQ (Tier 4) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional reranking, zero KV cache, BF16 Pixtral vision |
| [`nemotron35-decision-8b-tp1.yaml`](nemotron35-decision-8b-tp1.yaml) | Nemotron-3.5-Decision 8B KTQ (Tier 4) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional single-pass logits, zero KV cache, `no-prefix-cache: true`, optional `tools/decision_proxy.py` for `/v1/systemone` |
| [`ripple-65b-tp2.yaml`](ripple-65b-tp2.yaml) | Ripple-65B-Preview KTQ (Tier 4) | `libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: exact` (or `wht6`), `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`), `<think>` reasoning |
| [`museglimmer-1.5-30b-tp1.yaml`](museglimmer-1.5-30b-tp1.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, TP1 32 GiB) | auto-load (`server.kernels` omitted) | `tp: 1`, `max-model-len: 1048576`, `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`), `vision-tower-placement: ram` |
| [`museglimmer-1.5-30b-tp2.yaml`](museglimmer-1.5-30b-tp2.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, TP2 64 GiB) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: wht6`, `max-model-len: 1048576`, `kv-cache-dtype: bf16`, DFlash2 (`num-speculative-tokens: auto`), BF16 vision |
| [`nemochonk-nano-tp2-1m.yaml`](nemochonk-nano-tp2-1m.yaml) | NemoChonk-Nano-95B Hybrid KTQ-v1 (Tier 1, `h385-iq8r-mtp2b-s98k`, Full 1M) | `libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: fp8`, **Full `1M` All-VRAM** (`1,109,824` KV tokens, `max-num-batched-tokens: 2048`), `vision-tower-placement: ram`, coupled 98K 2-bit MTP |
| [`nemochonk-nano-tp2-640k.yaml`](nemochonk-nano-tp2-640k.yaml) | NemoChonk-Nano-95B Hybrid KTQ-v1 (Tier 1, `h385-iq8r-mtp2b-s98k`, Fast Prefill 640K) | `libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: fp8`, `640K` All-VRAM (`976,544` KV tokens, `max-num-batched-tokens: 4096`), `vision-tower-placement: ram`, coupled 98K 2-bit MTP (`235.3 t/s` b=1, `621.2 t/s` c=8, `8,889` 8K PP @ 230 W) |
| [`nemochonk-nano-tp2-fast.yaml`](nemochonk-nano-tp2-fast.yaml) | NemoChonk-Nano-95B Hybrid KTQ-v1 (Tier 1, `h385-iq8r-mtp2b-s98k`, TP2 256K Fast) | `libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub` | `tp: 2`, `tp-wire: wht6`, `kv-cache-dtype: fp8`, `256K` All-VRAM, `max-num-batched-tokens: 8192`, `embedding-placement: ram`, `vision-tower-placement: ram`, coupled 98K 2-bit MTP (`adapt3` + `dload` + `suffix`, `draft-hybrid: off`) |
| [`pp2xtp2/README.md`](pp2xtp2/README.md) | Experimental PP2xTP2 Stage 0/1 configs | per-model stage configs | 4-GPU pipeline-parallel examples (`RADIANCE_KTQ_PP2XTP2=1`) |

Notes:
- For Qwen4 PLE in Docker, pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host RAM and `io_uring` work cleanly.
- Stock Radiance `v2.9.0+` natively handles Hy4 vision and Jinja `str.format()` with zero template workarounds.

## Qwen4-35B-A3B Speed & Efficiency Profiles (TP2, 2x R9700)

Measured on `v2 qwen4-35b-a3b-ktq-v1-m464-mtp.rad` (`42.28 GiB`, `1M` ctx, `i8` KV, MTP `k=6`, BF16 Vision/Video, `ktq-2.9.0-r0.6.12`, BetterBench `0.6.1`, `temp=1.0`, `6 passes/cat`, `24 req/c`, `96/96` ok):

| Profile | Key Flags / Env | Power | Combined (`b=1`) | Upd p99 | `c=8` Agg | PP `16k` | PP `64k` | KLD Note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Lossless Tuned (`BF16-HC`)** | `prefill-span: 2`, `embedding-placement: vram`, `tp-wire: wht6`, `state-cache-dtype: f16` | `300 W` | `389.2 t/s` | `10.7 ms` | `968.5 t/s` | `12,237` | `12,067` | Lossless BF16-HC (`f16` state lossy vs `f32`; omit for strict `f32`) |
| **Max-Speed (`E4M3-HC`)** | Same + `RADIANCE_HC_QUANT_E4M3=1` | `300 W` | **`404.5 t/s`** | **`10.1 ms`** | **`991.8 t/s`** | **`12,272`** | **`12,092`** | `+0.00078` nats `eval160_v2` (`-0.12 pp` Top-1) |
| **Quiet / Efficient (`210 W`)** | Same + `RADIANCE_HC_QUANT_E4M3=1` | **`210 W`** | `378.5 t/s` (`93.6%`) | `10.9 ms` | `954.2 t/s` (`96.2%`) | `10,927` | `10,755` | `-30%` GPU power (`2.27 tok/s/W` at `c=8`) |
