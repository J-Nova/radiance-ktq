# Ready-to-Use Serving Examples

Copy the YAML file for your model family and set `model:` for your container. Run it on unmodified stock Radiance `v2.14.0` (`stilldeadcode/radiance:2.14.0`) with `radiance-ktq` (`ktq-2.14.0-r0.7.15+` / latest release).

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

All examples omit `server.kernels:` so Radiance auto-loads every installed OOT kernel plugin ahead of stock `libr4d.so` under `RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance`. Because `--kernels` / `server.kernels:` acts as an exclusive whitelist in Radiance, omitting it keeps both single-model servers and multi-model fleets safe without hiding other OOT or stock kernel libraries. Only set `server.kernels:` if you install all `.so` files into one flat directory or need a custom override order (in a multi-model fleet, include every `libr4d_*` library your configured models need ahead of `libr4d`). All `*_ktq.so` plugins serve both KTQ and legacy EXL3-V3 containers.

| File | Model Family | Kernel Order | Key Defaults |
|---|---|---|---|
| [`hy4-flash-tp2.yaml`](hy4-flash-tp2.yaml) | Tencent Hy4-flash KTQ (Tier 3, TP2) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: i8`, DFly2 depth 5 (`draft-coupling: on`), native vision and chat, `expert-profile` |
| [`hy4-flash-tp4.yaml`](hy4-flash-tp4.yaml) | Tencent Hy4-flash KTQ (Tier 3, TP4) | auto-load (`server.kernels` omitted) | `tp: 4`, `placement: all_vram`, `tp-wire: exact`, `kv-cache-dtype: i8`, DFly2 depth 5, native vision and chat |
| [`hy4.1-flash-tp4.yaml`](hy4.1-flash-tp4.yaml) | Tencent Hy4.1-flash KTQ (Tier 3, TP4) | auto-load (`server.kernels` omitted) | `tp: 4`, `placement: all_vram`, `tp-wire: exact`, `kv-cache-dtype: i8`, `ktq_eblock` Engram (`engram-placement: ram`/`disk`), DFly2.1 depth 7 (`draft-coupling: on`), BF16 SigLIP2 vision |
| [`qwen35-dense-tp2.yaml`](qwen35-dense-tp2.yaml) | Qwen 3.5-3.8 Dense / Ornith 9B (Tier 1) | auto-load (`server.kernels` omitted) | `tp: 2` (or `tp: 1` on 32 GiB), `tp-wire: exact`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen35-moe-tp2.yaml`](qwen35-moe-tp2.yaml) | Qwen 3.5 MoE / Ornith (Legacy) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: i8`, optional `state-cache-dtype: f16`, MTP/DFlash2, BF16 vision |
| [`qwen4-35b-a3b-tp2.yaml`](qwen4-35b-a3b-tp2.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP2 Lossless Default) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `prefill-span: 2`, `embedding-placement: vram`, `max-model-len: 1048576`, `kv-cache-dtype: i8`, `ngram-placement: ram`, native MTP `k=6` (or DFlash2), BF16 vision |
| [`qwen4-35b-a3b-tp2-fast.yaml`](qwen4-35b-a3b-tp2-fast.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP2 Max-Speed) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `prefill-span: 2`, `state-cache-dtype: f16`, `embedding-placement: vram`, native MTP `k=6` (+ `RADIANCE_HC_QUANT_E4M3=1`: `404.5 t/s` @ `300 W`, `378.5 t/s` @ `210 W`) |
| [`qwen4-35b-a3b-tp1.yaml`](qwen4-35b-a3b-tp1.yaml) | Qwen4-35B-A3B KTQ (Tier 1, TP1 32 GiB) | auto-load (`server.kernels` omitted) | `tp: 1`, `prefill-span: 2`, `max-model-len: 262144`, `kv-cache-dtype: i8`, `ngram-placement: ram`, `vision-tower-placement: ram` (fits `m575-bf16lite` at `256k`), native MTP `k=6` (or DFlash2) |
| [`gemma4-31b-tp2.yaml`](gemma4-31b-tp2.yaml) | Gemma 4 31B Dense (Tier 1) | auto-load (`server.kernels` omitted) | `tp: 2` (or `tp: 1` on 32 GiB), `tp-wire: exact`, `max-model-len: 262144`, `kv-cache-dtype: i8`, assistant head (`num-speculative-tokens: 6`), `vision-tower-placement: ram`, Google sampling defaults |
| [`gemma4-12b-tp1.yaml`](gemma4-12b-tp1.yaml) | Gemma 4 12B Dense (Tier 1, TP1 16/32 GiB) | auto-load (`server.kernels` omitted) | `tp: 1`, `max-model-len: 262144`, `kv-cache-dtype: i8`, assistant head (`num-speculative-tokens: 6`, `draft-window: adaptive`), `vision-tower-placement: ram`, BF16 vision/video/audio |
| [`gemma4-26b-a4b-tp2.yaml`](gemma4-26b-a4b-tp2.yaml) | Gemma 4 26B-A4B MoE / MedGemma 2 26B-A4B (Tier 2) | auto-load (`server.kernels` omitted) | `tp: 2` (or `tp: 1` on 16/24/32 GiB), `tp-wire: exact`, `max-model-len: 262144`, `kv-cache-dtype: i8`, DFlash (`num-speculative-tokens: auto`, `draft-window: adaptive`, no `draft-coupling` for DFlash1), BF16 vision |
| [`ling-air-vl-tp2.yaml`](ling-air-vl-tp2.yaml) | Ling 3.0 / 3.1 Air VL / 3.2 (Tier 2) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `max-num-batched-tokens: 2048`, `kv-cache-dtype: bf16`, serial MTP hints, Air VL vision |
| [`nemotronh-tp2.yaml`](nemotronh-tp2.yaml) | Nemotron-H / Bolt 74B-A9B (Tier 3) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: bf16` (or `i8`), uncoupled LiLiCorr hints, optional C-RADIO vision |
| [`nemotron35-embed-8b-tp1.yaml`](nemotron35-embed-8b-tp1.yaml) | Nemotron-3.5-Embed 8B KTQ (Specialized, TP1 Prefill) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional embedding, zero KV cache, `max-num-seqs: 16`, BF16 Pixtral vision |
| [`nemotron35-rerank-8b-tp1.yaml`](nemotron35-rerank-8b-tp1.yaml) | Nemotron-3.5-Rerank 8B KTQ (Specialized, TP1 Prefill) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional reranking, zero KV cache, `max-num-seqs: 16`, BF16 Pixtral vision |
| [`nemotron35-decision-8b-tp1.yaml`](nemotron35-decision-8b-tp1.yaml) | Nemotron-3.5-Decision 8B KTQ (Specialized, TP1 Prefill) | auto-load (`server.kernels` omitted) | `tp: 1`, bidirectional single-pass logits, zero KV cache, `no-prefix-cache: true`, optional `tools/decision_proxy.py` for `/v1/systemone` |
| [`ripple-65b-tp2.yaml`](ripple-65b-tp2.yaml) | Ripple-65B-Preview KTQ (Tier 3) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact` (or `wht6`), `kv-cache-dtype: i8`, DFlash2 (`num-speculative-tokens: auto`), `<think>` reasoning |
| [`deepseek-v4.1-flash-tp8.yaml`](deepseek-v4.1-flash-tp8.yaml) | DeepSeek-V4.1-Flash KTQ-v1 (Tier 4, TP8 Fast) | auto-load (`server.kernels` omitted) | `tp: 8`, `p2p: on`, `tp-wire: exact`, `kv-cache-dtype: fp8`, DSpark (`num-speculative-tokens: 5`, `dspark-walk: on`, `checkpoint-draft-window: true`), BF16 Vision, Engram |
| [`museglimmer-1.5-30b-tp1.yaml`](museglimmer-1.5-30b-tp1.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, TP1 32 GiB) | auto-load (`server.kernels` omitted) | `tp: 1`, `max-model-len: 1048576`, `kv-cache-dtype: i8`, `checkpoint-policy: tip-only`, DFlash2 (`num-speculative-tokens: auto`, `draft-coupling: on`, `draft-verify: traversal`), `embedding-placement: ram`, `vision-tower-placement: ram` |
| [`museglimmer-1.5-30b-tp2.yaml`](museglimmer-1.5-30b-tp2.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, TP2 64 GiB) | auto-load (`server.kernels` omitted) | `tp: 2`, `p2p: on` (or `off`), `tp-wire: exact`, `tp-wire-min-kb: 1792` (guards `wht6` verify), `max-num-batched-tokens: 8192`, `checkpoint-policy: tip-only`, `max-model-len: 1048576`, `kv-cache-dtype: bf16` (or `i8`), DFlash2 (`auto`, `draft-coupling: on`, `draft-verify: traversal`), VRAM embed + BF16 vision |
| [`museglimmer-1.5-30b-tp4.yaml`](museglimmer-1.5-30b-tp4.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, pure TP4, calibrated) | auto-load (`server.kernels` omitted) | `tp: 4`, `max-num-seqs: 16`, `max-num-batched-tokens: 8192`, `kv-cache-dtype: bf16`, DFlash2 adaptive (`draft-depth: adaptive`, `draft-depth-load: on`, `draft-depth-stop: 0.20`, `draft-depth-load-from: 2`, `draft-depth-lawless: 6`), c1 median 206.2 / c4 405.7 / c8 567.8 / c16 710.5 tok/s |
| [`museglimmer-1.5-30b-2xtp2.yaml`](museglimmer-1.5-30b-2xtp2.yaml) | Meta Muse Glimmer 1.5 30B Dense KTQ (Tier 2, 2xTP2 Native Pool) | auto-load (`server.kernels` omitted) | two `tp: 2` replicas (`cards: [0, 1]` / `[2, 3]`, `max-num-seqs: 8` each) + `pool` (`balance: true`, `pool-spill: 8`), `kv-cache-dtype: bf16`, DFlash2 adaptive (same calibrated depth keys), c4 364.5 / c8 658.5 / c16 884.0 tok/s, `kv_max_tok` 10,090,816 (10.09M) |
| [`nemochonk-nano-tp1-allvram.yaml`](nemochonk-nano-tp1-allvram.yaml) | NemoChonk-Nano-95B Compact KTQ-v1 (Tier 1, TP1 32 GiB) | auto-load (`server.kernels` omitted) | `tp: 1`, `placement: all_vram` (for compact HEPH K2.0-2.25 + Trellis; `expert_tiered` fallback noted for 50-55 GiB tiers), `kv-cache-dtype: fp8`, `mtp-kv-fp8: true`, coupled adaptive MTP 1..4 (`draft-verify: traversal`, `draft-suffix-max: 5`), RAM embed and vision |
| [`nemochonk-nano-tp2-1m.yaml`](nemochonk-nano-tp2-1m.yaml) | NemoChonk-Nano-95B HEPH KTQ-v1 (Tier 1, `m357`, Lossless 1M) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: fp8`, `mtp-kv-fp8: true`, **Full `1M` All-VRAM** (`max-num-batched-tokens: 4096`), `embedding-placement: ram`, `vision-tower-placement: ram`, 98K 2-bit MTP (`draft-coupling: on`, coupled adaptive MTP 1..4, `draft-verify: traversal`, `draft-suffix-max: 5`) |
| [`nemochonk-nano-tp2-fast.yaml`](nemochonk-nano-tp2-fast.yaml) | NemoChonk-Nano-95B HEPH KTQ-v1 (Tier 1, `m357`, Max-Speed 1M) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: fp8`, `mtp-kv-fp8: true`, **Full `1M` All-VRAM** (`max-num-batched-tokens: 4096`), `embedding-placement: ram`, `vision-tower-placement: ram`, 98K 2-bit MTP (`draft-coupling: on`, coupled adaptive MTP 1..4, `draft-verify: traversal`, `draft-suffix-max: 5`) |
| [`nemochonk-nano-tp2-640k.yaml`](nemochonk-nano-tp2-640k.yaml) | NemoChonk-Nano-95B HEPH KTQ-v1 (Tier 1, `m382`, Max-Quality 1M) | auto-load (`server.kernels` omitted) | `tp: 2`, `tp-wire: exact`, `kv-cache-dtype: fp8`, `mtp-kv-fp8: true`, **Full `1M` All-VRAM** (`max-num-batched-tokens: 4096`), `embedding-placement: ram`, `vision-tower-placement: ram`, 98K 2-bit MTP (`draft-coupling: on`, coupled adaptive MTP 1..4, `draft-verify: traversal`, `draft-suffix-max: 5`) |
| [`nemochonk-nano-tp4-allvram.yaml`](nemochonk-nano-tp4-allvram.yaml) | NemoChonk-Nano-95B HEPH KTQ-v1 (Tier 1, TP4 All-VRAM 1M) | auto-load (`server.kernels` omitted) | `tp: 4`, `p2p: on`, `tp-wire: exact`, `placement: all_vram`, `expert-split: experts`, `kv-cache-dtype: fp8`, `mtp-kv-fp8: true`, **Full `1M` All-VRAM**, VRAM embed, RAM vision, coupled adaptive MTP 1..4 (`draft-verify: traversal`, `draft-suffix-max: 5`), `max-num-seqs: 8` |
| [`nemochonk-flash-422b-tp4-allvram.yaml`](nemochonk-flash-422b-tp4-allvram.yaml) | NemoChonk-Flash-422B-A24B KTQ-v1 (Tier 1, TP4 All-VRAM) | auto-load (`server.kernels` omitted) | `tp: 4`, `placement: all_vram`, `expert-split: width`, `prefill-span: 2`, `checkpoint-interval: 2048`, `kv-cache-dtype: fp8`, `state-cache-dtype: f32`, `mtp-kv-fp8: true`, `max-num-seqs: 8`, coupled adaptive MTP 1..5 (`draft-depth-load-from: 2`, `draft-verify: traversal`), RAM embed and vision |
| [`nemochonk-flash-422b-tp4-tiered.yaml`](nemochonk-flash-422b-tp4-tiered.yaml) | NemoChonk-Flash-422B-A24B KTQ-v1 (Tier 1, TP4 Expert-Tiered) | auto-load (`server.kernels` omitted) | `tp: 4`, `placement: expert_tiered`, `copyless-residents: true`, `prefill-staging: off`, `expert-split: width`, `prefill-span: 2`, `checkpoint-interval: 2048`, `kv-cache-dtype: fp8`, `state-cache-dtype: f32`, `mtp-kv-fp8: true`, `max-num-seqs: 8`, coupled adaptive MTP 1..5 (`draft-depth-load-from: 2`), RAM embed and vision |

Notes:
- For Qwen4 PLE in Docker, pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host RAM and `io_uring` work cleanly.
- Stock Radiance `v2.14.0` natively handles Hy4 vision, Hermes/Llama3/Qwen3 JSON-object tool call templates, and Jinja `str.format()` with zero template workarounds.

## Qwen4-35B-A3B Speed & Efficiency Profiles (TP2, 2x R9700)

Measured on `v2 qwen4-35b-a3b-ktq-v1-m464-mtp.rad` (`42.28 GiB`, `1M` ctx, `i8` KV, MTP `k=6`, BF16 Vision/Video, `ktq-2.9.0-r0.6.12`, BetterBench `0.6.1`, `temp=1.0`, `6 passes/cat`, `24 req/c`, `96/96` ok):

| Profile | Key Flags / Env | Power | Combined (`b=1`) | Upd p99 | `c=8` Agg | PP `16k` | PP `64k` | KLD Note |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Lossless Tuned (`BF16-HC`)** | `prefill-span: 2`, `embedding-placement: vram`, `tp-wire: wht6`, `state-cache-dtype: f16` | `300 W` | `389.2 t/s` | `10.7 ms` | `968.5 t/s` | `12,237` | `12,067` | Lossless BF16-HC (`f16` state lossy vs `f32`; omit for strict `f32`) |
| **Max-Speed (`E4M3-HC`)** | Same + `RADIANCE_HC_QUANT_E4M3=1` | `300 W` | **`404.5 t/s`** | **`10.1 ms`** | **`991.8 t/s`** | **`12,272`** | **`12,092`** | `+0.00078` nats `eval160_v2` (`-0.12 pp` Top-1) |
| **Quiet / Efficient (`210 W`)** | Same + `RADIANCE_HC_QUANT_E4M3=1` | **`210 W`** | `378.5 t/s` (`93.6%`) | `10.9 ms` | `954.2 t/s` (`96.2%`) | `10,927` | `10,755` | `-30%` GPU power (`2.27 tok/s/W` at `c=8`) |
