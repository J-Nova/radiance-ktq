# libr4d_qwen4_prefill

RDNA 4 (`gfx1201`) out-of-tree prefill kernel plugin for Qwen4-35B-A3B on stock Radiance `v2.7.0` (plugin ABI 49).
This plugin incubates verified RDNA 4 prefill optimizations in `radiance-ktq` before upstreaming generic `libr4d` winners to `StillDeadcode/radiance`.

## Implemented Op

- `attn_paged_gate_had_quant` (`attn_qsa_pair_ghq_h256_gqa8_bs4_i8`, priority `250`):
  - Zero-LDS `BQ=2` paired-row sparse QSA prefill kernel for `num_seqs >= 32` (`head_dim=256`, `gqa=8`, `block_size=4`, `q_len=1`, `window=0`, `kv_dtype=i8`, `group=128`, `act=sigmoid`).
  - Pairs consecutive query rows across 8 GQA heads for 100% 16x16x16 WMMA fill (vs 50% in stock `M=1` split-KV decode).
  - Runs an inline wave32 register-cached symmetric lockstep merge (`__ballot` + `__ffs` across 32 cached block IDs per list, refilling once every 16 blocks with a single coalesced 128-byte load) over `block_table[r0]` and `block_table[r1]` to deduplicate shared 4-token KV pages for any physical page ID ordering with `0 B` LDS and `0` extra launches.
  - Unpacks `int8` K without per-dim scale multiplies (folding `k_scale` once per key in softmax) and loads transposed `int8` V directly with 8x `global_load_tr_b128` (`0` spills, `0` private scratch, `0` waterfalls), guarding masked slots against uninitialized NaN/Inf scales in partial tail pages.
  - Fuses the sigmoid output gate, unnormalized 128-wide FWHT, and symmetric int8 quantization into a single launch.
  - Falls back to a zero-LDS split-KV + single-wave combine path for `num_seqs < 32` so low-batch decode keeps all 64 CUs saturated while bounding scratch to at most 31 sequences.

Matches the stock ABI 49 `attn_paged_gate_had_quant` schema with `0` disagreements (`rad-schemas`).

## Usage

Load `libr4d_qwen4_prefill` ahead of `libr4d_qwen4moe`, stock `libr4d`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libavx,ktqi,spechub"
```

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
