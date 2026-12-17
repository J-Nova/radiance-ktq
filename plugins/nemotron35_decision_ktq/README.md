# `nemotron35_decision_ktq`

Out-of-tree **Nemotron-3.5-Decision-8B** (`NemotronForDecision`, `model_type: "ministral3"`, `is_causal: false`) KTQ architecture plugin (`nemotron35_decision_ktq.so`) for unmodified stock Radiance `v2.10.1` (Plugin ABI 51).

Claims `("ministral3", "ktq")` and `("ministral3", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`. It shares the 34-layer bidirectional Ministral-3 KTQ backbone ([`rad_block_ministral3_ktq.h`](../../common/ktq_arch/rad_block_ministral3_ktq.h)) with [`nemotron35_embed_ktq`](../nemotron35_embed_ktq/README.md).

## Highlights

- **Zero KV cache, single-pass bidirectional inference:** Runs the full 34-layer bidirectional Ministral-3 trunk (`ministral_rope` YaRN + `llama_4_scaling_beta` position scaling, exact Ministral BF16 RMSNorm, `embed_attn` `causal=0`) up to 32,768 tokens per read and reads logits at the requested readout rows (`<SPECIAL_100>`, id `100`, or full rows under `--kld`).
- **KTQ + per-tensor stock rotated INT8 (`i8a8h`):** Supports `ktqi` (codebook `mad`, 1/8-bit steps, optional `a8g128` `KtqAq` prefill acceleration) and per-tensor stock rotated INT8 (`i8a8h`) trunk projections in the same `.rad` container, with BF16 embeddings, norms, and BF16 or `ktqi` `lm_head` (`output.weight`).
- **Strict bidirectional guard:** Refuses decode passes (`RAD_PHASE_DECODE`) and chunked-prefill continuations (`positions[cu_seqlens[s]] != 0`) instead of silently corrupting bidirectional attention.
- **Engine-neutral `/v1/systemone` and `/v1/decisions` proxy:** Pair with [`tools/decision_proxy.py`](../../tools/decision_proxy.py) to serve NVIDIA's `/v1/systemone` and `/v1/decisions` JSON protocol (`choice`, `noul`, `score`) over any OpenAI `/v1/completions` backend supporting `max_tokens=1` and `logprobs`.

## Quick Start

Serve the KTQ `.rad` container with stock Radiance (see [`examples/nemotron35-decision-8b-tp1.yaml`](../../examples/nemotron35-decision-8b-tp1.yaml)):

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/nemotron35-decision-8b-tp1.yaml
```

Start the engine-neutral Decision API proxy in front of Radiance (or any OpenAI `/v1/completions` backend):

```bash
python3 tools/decision_proxy.py \
  --backend http://127.0.0.1:8080 \
  --model nemotron35-decision-8b-ktq \
  --decision-json /path/to/NVIDIA-Nemotron-3.5-Decision-8B-BF16/decision.json \
  --listen 127.0.0.1:8090
```

Send a `/v1/systemone` request:

```bash
curl -s http://127.0.0.1:8090/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron35-decision-8b-ktq",
    "state": "The service is down and all users are affected.",
    "questions": {
      "urgent": {
        "type": "noul",
        "instructions": "Does the ticket need urgent attention?"
      }
    }
  }'
```

## Build and Test

Host-only build (`HIP=OFF`):

```bash
cmake -S . -B build-decision -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.10.1-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-decision --target nemotron35_decision_ktq nemotron35_decision_ktq_test nemotron35_decision_ktq_claim_test -j
ctest --test-dir build-decision -R '^nemotron35_decision_ktq' -L host --output-on-failure
```

## See Also

- [Build Guide](../../docs/BUILD.md)
- [Feature Parity Matrix](../../docs/FEATURE_PARITY.md)
- [`nemotron35_embed_ktq`](../nemotron35_embed_ktq/README.md)
- [Recipe](../ktquant/recipes/nemotron-3.5-decision-8b-ktq.recipe)
