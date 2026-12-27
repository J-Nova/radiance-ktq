#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Hero422
"""heph_source.py OUT --rate R4_UP,R4_DOWN | --alloc ALLOC.json  --ring UP,DOWN  [--lib libheph_record.so] SHARD.safetensors ...

Makes OUT a source directory for the `heph` importer (heph_quant.h) from the encoder's shards: links to them, config.json, the index and heph.json. Rates are r4 = 4 x rate.
ALLOC.json: {"<layer>": [[rate up, rate down] an expert, ...]} in bits a weight, as the encoder reads it; 4 = the release's own codes.
With --lib it prints the `--set` options for rad-convert that write each code's line into the container's metadata."""
import argparse, ctypes, json, os, re, struct


def header(path):
    with open(path, "rb") as f:
        return json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))


a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("shards", nargs="+"); a.add_argument("--rate"); a.add_argument("--alloc"); a.add_argument("--ring", required=True); a.add_argument("--lib")
a = a.parse_args(); os.makedirs(a.out, exist_ok=True); where, experts, size = {}, {}, 0
assert bool(a.rate) != bool(a.alloc), "one of --rate, --alloc"
for s in a.shards:
    n = os.path.basename(s); t = os.path.join(a.out, n)
    if os.path.lexists(t): os.unlink(t)
    os.symlink(os.path.abspath(s), t)
    for k, v in header(s).items():
        if k == "__metadata__": continue
        assert k not in where, f"{k} is in two shards"
        where[k] = n; size += v["data_offsets"][1] - v["data_offsets"][0]; m = re.fullmatch(r"layers\.(\d+)\.experts\.(\d+)\.(w[12])\.weight", k)
        if m: experts.setdefault(int(m[1]), set()).add((int(m[2]), m[3]))
layers = {}
for l, e in sorted(experts.items()):
    n = len(e) // 2; assert e == {(i, w) for i in range(n) for w in ("w1", "w2")}, f"layer {l}: experts are missing"
    if a.rate: r = [int(x) for x in a.rate.split(",")]
    else: r = [[round(4 * x) for x in p] for p in json.load(open(a.alloc))[str(l)]]; assert len(r) == n
    layers[str(l)] = r
used = sorted({x for r in layers.values() for p in (r if isinstance(r[0], list) else [r]) for x in p}); assert all(8 <= x <= 16 for x in used), used
dump = lambda f, x: open(os.path.join(a.out, f), "w").write(json.dumps(x) + "\n")
dump("config.json", {"num_hidden_layers": max(experts) + 1, "quantization_config": {"quant_method": "ktq"}})
dump("model.safetensors.index.json", {"metadata": {"total_size": size}, "weight_map": where})
dump("heph.json", {"ring": [int(x) for x in a.ring.split(",")], "layers": layers})
print(f"# {len(layers)} layers, {len(where)} tensors, rates {[x / 4 for x in used]}")
if a.lib:
    c = ctypes.CDLL(os.path.abspath(a.lib))
    for r4 in used:
        b = ctypes.create_string_buffer(512); tag = c.heph_lib_line(r4, b) & 0xFFFF
        if b.value: print(f"--set 'heph.code.{tag:04x}={b.value.decode()}'")
