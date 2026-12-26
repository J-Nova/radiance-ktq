# `nemotron35_decision_ktq`

Out-of-tree **Nemotron-3.5-Decision-8B** (`NemotronForDecision`, `model_type: "ministral3"`, `is_causal: false`) KTQ architecture plugin (`nemotron35_decision_ktq.so`) for stock Radiance `v2.13.0` (Plugin ABI 53).

Claims `("ministral3", "ktq")` and `("ministral3", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`. It shares the 34-layer bidirectional Ministral-3 KTQ backbone ([`rad_block_ministral3_ktq.h`](../../common/ktq_arch/rad_block_ministral3_ktq.h)) with [`nemotron35_embed_ktq`](../nemotron35_embed_ktq/README.md).

## Highlights

- **Single-pass bidirectional trunk:** Runs 34 Ministral-3 layers without KV cache up to 32,768 tokens per pass (`ministral_rope` YaRN, `llama_4_scaling_beta`, BF16 RMSNorm, `attn_dense` `causal=0`) and chunks FFN execution via plugin option `ffn-chunk` (default `8192`, `0` = whole step). Returns logits at requested readout rows (`<SPECIAL_100>`, id `100`, or full rows under `--kld`).
- **KTQ and stock rotated INT8 (`i8a8h`):** Serves `ktqi` (`mad`/`cub` codebooks, 1/8-bit steps, optional `a8g128`/`fp8g128`/`i8g128` prefill with `KtqAq`/`KtqNtPrep`) and per-tensor `i8a8h` trunk weights together. Keeps embeddings and norms in BF16, and serves `output.weight` in BF16 or `ktqi`.
- **Strict bidirectional guard:** Refuses decode passes (`RAD_PHASE_DECODE`) and chunked-prefill continuations instead of corrupting bidirectional attention.
- **Decision API proxy:** Use [`tools/decision_proxy.py`](../../tools/decision_proxy.py) to serve `/v1/systemone` and `/v1/decisions` (`choice`, `noul`, `score`). The proxy works with any OpenAI `/v1/completions` backend supporting `max_tokens=1` and `logprobs`.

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

See the [Build Guide](../../docs/BUILD.md) for SDK setup and CMake commands.

- Targets: `nemotron35_decision_ktq`, `nemotron35_decision_ktq_test`, `nemotron35_decision_ktq_claim_test`
- CTest filter: `-R '^nemotron35_decision_ktq' -L host`

## See Also

- [Build Guide](../../docs/BUILD.md)
- [Feature Parity Matrix](../../docs/FEATURE_PARITY.md)
- [`nemotron35_embed_ktq`](../nemotron35_embed_ktq/README.md)
- [Recipe](../ktquant/recipes/nemotron-3.5-decision-8b-ktq.recipe)
