#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Generate model-catalog.json strictly from the ktquant Hugging Face organization.

Fetches exact file sizes and LFS SHA-256 digests directly from the Hugging Face
API for public repositories under https://huggingface.co/ktquant and pairs them
with curated serving metadata matching examples/*.yaml for Radiance v2.14.0.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re
import sys
import urllib.request
from typing import Any

HF_ORG = "ktquant"
GPU_TARGETS = ["gfx1201", "gfx1200", "gfx12-generic"]

REPO_SPECS: dict[str, dict[str, Any]] = {
    "ktquant/gemma4-31b-ktq": {
        "order": 5,
        "family": "Gemma-4-31B",
        "architecture": "gemma4_ktq",
        "tier": "tier-1",
        "recommended_quants": {"m487", "m658"},
        "vram_overhead_gib": 3.0,
        "min_ram_gib": 2.5,
        "tp1_max_gib": 24.0,
        "summary_prefix": "Dense 31B VLM (BF16 vision/video/audio, Assistant MTP, Option-A hybrid)",
        "radiance_options": {
            "p2p": "on",
            "tp-wire": "exact",
            "tp-wire-min-kb": 640,
            "kv-cache-dtype": "i8",
            "checkpoint-policy": "tip-only",
            "num-speculative-tokens": 6,
            "draft-window": "adaptive",
            "vision-tower-placement": "ram",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 8192,
            "temp": 1.0,
            "top-p": 0.95,
            "top-k": 64,
        },
    },
    "ktquant/gemma4-12b-ktq": {
        "order": 7,
        "family": "Gemma-4-12B",
        "architecture": "gemma4_ktq",
        "tier": "tier-1",
        "recommended_quants": {"m487", "m644"},
        "vram_overhead_gib": 2.5,
        "min_ram_gib": 2.5,
        "forced_tp": 1,
        "summary_prefix": "Dense 12B VLM (BF16 vision/video/audio, Assistant MTP, Option-A hybrid)",
        "radiance_options": {
            "kv-cache-dtype": "i8",
            "checkpoint-policy": "tip-only",
            "num-speculative-tokens": 6,
            "draft-window": "adaptive",
            "vision-tower-placement": "ram",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 0.95,
            "top-k": 64,
        },
    },
    "ktquant/nemotron-3.5-bolt-e4b-ktq": {
        "order": 9,
        "family": "Nemotron-3.5-Bolt-E4B",
        "architecture": "gemma4_ktq",
        "tier": "tier-1",
        "recommended_quants": {"m630"},
        "vram_overhead_gib": 2.0,
        "min_ram_gib": 3.0,
        "forced_tp": 1,
        "summary_prefix": "Edge E4B VLM (BF16 vision/video/audio, host PLE, 5-layer DFlash, Option-A hybrid)",
        "radiance_options": {
            "kv-cache-dtype": "i8",
            "checkpoint-policy": "tip-only",
            "num-speculative-tokens": "auto",
            "vision-tower-placement": "ram",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 0.95,
            "top-k": 64,
        },
    },
    "ktquant/muse-glimmer-1.5-30b-ktq": {
        "order": 10,
        "family": "Muse-Glimmer-1.5-30B",
        "architecture": "museglimmer_ktq",
        "tier": "tier-2",
        "recommended_quants": {"m470-dflash2", "m545-dflash2", "m595-dflash2"},
        "vram_overhead_gib": 3.0,
        "min_ram_gib": 0.0,
        "tp1_max_gib": 24.0,
        "summary_prefix": "Dense 30B VLM (BF16 vision, DFlash-2)",
        "radiance_options": {
            "p2p": "on",
            "tp-wire": "exact",
            "tp-wire-min-kb": 1792,
            "kv-cache-dtype": "i8",
            "checkpoint-policy": "tip-only",
            "num-speculative-tokens": "auto",
            "draft-coupling": "on",
            "draft-verify": "traversal",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 0.95,
            "top-k": 64,
        },
    },
    "ktquant/muse-glimmer-1.5-30b-uncensored-ktq": {
        "order": 20,
        "family": "Muse-Glimmer-1.5-30B-Uncensored",
        "architecture": "museglimmer_ktq",
        "tier": "tier-2",
        "recommended_quants": {"m470-dflash2", "m595-dflash2"},
        "vram_overhead_gib": 3.0,
        "min_ram_gib": 0.0,
        "tp1_max_gib": 24.0,
        "summary_prefix": "Uncensored 30B VLM (BF16 vision, DFlash-2)",
        "radiance_options": {
            "p2p": "on",
            "tp-wire": "exact",
            "tp-wire-min-kb": 1792,
            "kv-cache-dtype": "i8",
            "checkpoint-policy": "tip-only",
            "num-speculative-tokens": "auto",
            "draft-coupling": "on",
            "draft-verify": "traversal",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 0.95,
            "top-k": 64,
        },
    },
    "ktquant/nemochonk-nano-95B-a7b-preview-ktq": {
        "order": 30,
        "family": "NemoChonk-Nano-95B",
        "architecture": "nemochonk_ktq",
        "tier": "tier-1",
        "recommended_quants": {"m357", "m382"},
        "vram_overhead_gib": 2.5,
        "min_ram_gib": 8.0,
        "forced_tp": 2,
        "summary_prefix": "95B-A7B HEPH MoE (1M ctx, BF16 Pixtral in RAM, 2-bit MTP)",
        "radiance_options": {
            "p2p": "on",
            "tp-wire": "exact",
            "placement": "all_vram",
            "host-pool-mib": 0,
            "kv-cache-dtype": "fp8",
            "state-cache-dtype": "f32",
            "embedding-placement": "ram",
            "vision-tower-placement": "ram",
            "draft-expert-placement": "auto",
            "num-speculative-tokens": 3,
            "draft-coupling": "on",
            "draft-verify": "traversal",
            "draft-depth": "adaptive",
            "draft-depth-max": 4,
            "draft-depth-min": 1,
            "draft-depth-stop": 0.30,
            "draft-depth-load": "on",
            "draft-suffix": "on",
            "draft-suffix-max": 5,
            "draft-hybrid": "off",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 1.0,
            "min-p": 0.005,
            "plugin-options": {"nemochonk_ktq": {"mtp-kv-fp8": True}},
        },
    },
    "ktquant/nemochonk-nano-95B-a7b-preview-uncensored-ktq": {
        "order": 40,
        "family": "NemoChonk-Nano-95B-Uncensored",
        "architecture": "nemochonk_ktq",
        "tier": "tier-1",
        "recommended_quants": {"m357", "m382"},
        "vram_overhead_gib": 2.5,
        "min_ram_gib": 8.0,
        "forced_tp": 2,
        "summary_prefix": "Uncensored 95B-A7B HEPH MoE (1M ctx, BF16 Pixtral in RAM, 2-bit MTP)",
        "radiance_options": {
            "p2p": "on",
            "tp-wire": "exact",
            "placement": "all_vram",
            "host-pool-mib": 0,
            "kv-cache-dtype": "fp8",
            "state-cache-dtype": "f32",
            "embedding-placement": "ram",
            "vision-tower-placement": "ram",
            "draft-expert-placement": "auto",
            "num-speculative-tokens": 3,
            "draft-coupling": "on",
            "draft-verify": "traversal",
            "draft-depth": "adaptive",
            "draft-depth-max": 4,
            "draft-depth-min": 1,
            "draft-depth-stop": 0.30,
            "draft-depth-load": "on",
            "draft-suffix": "on",
            "draft-suffix-max": 5,
            "draft-hybrid": "off",
            "max-num-seqs": 8,
            "max-num-batched-tokens": 4096,
            "temp": 1.0,
            "top-p": 1.0,
            "min-p": 0.005,
            "plugin-options": {"nemochonk_ktq": {"mtp-kv-fp8": True}},
        },
    },
    "ktquant/nemotron-3.5-embed-8b-ktq": {
        "order": 50,
        "family": "Nemotron-3.5-Embed-8B",
        "architecture": "nemotron35_embed_ktq",
        "tier": "tier-4",
        "recommended_quants": {"m588"},
        "vram_overhead_gib": 2.0,
        "min_ram_gib": 0.0,
        "forced_tp": 1,
        "summary_prefix": "Multimodal 8B embedding model (BF16 Pixtral vision)",
        "radiance_options": {
            "max-num-seqs": 8,
        },
    },
    "ktquant/nemotron-3.5-rerank-8b-ktq": {
        "order": 60,
        "family": "Nemotron-3.5-Rerank-8B",
        "architecture": "nemotron35_embed_ktq",
        "tier": "tier-4",
        "recommended_quants": {"m600"},
        "vram_overhead_gib": 2.0,
        "min_ram_gib": 0.0,
        "forced_tp": 1,
        "summary_prefix": "Multimodal 8B cross-encoder reranker (BF16 Pixtral vision)",
        "radiance_options": {
            "max-num-seqs": 8,
        },
    },
    "ktquant/nemotron-3.5-decision-8b-ktq": {
        "order": 70,
        "family": "Nemotron-3.5-Decision-8B",
        "architecture": "nemotron35_decision_ktq",
        "tier": "tier-4",
        "recommended_quants": {"m612"},
        "vram_overhead_gib": 2.0,
        "min_ram_gib": 0.0,
        "forced_tp": 1,
        "summary_prefix": "8B classification and SystemOne decision model",
        "radiance_options": {
            "max-num-seqs": 8,
        },
    },
}


def fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "radiance-ktq-catalog/1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_quant_label(filename: str) -> str:
    stem = filename[:-4] if filename.endswith(".rad") else filename
    m = re.search(r"ktq-v1-(.+)$", stem)
    if m:
        return m.group(1)
    return stem


def build_entry(repo: str, item: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    path = item["path"]
    filename = pathlib.Path(path).name
    size_bytes = int(item.get("size", 0))
    sha256 = str((item.get("lfs") or {}).get("oid", "")).lower().strip()
    if len(sha256) != 64:
        raise RuntimeError(f"{repo}/{path}: missing 64-hex LFS sha256")

    quant = extract_quant_label(filename)
    model_id = filename[:-4] if filename.endswith(".rad") else filename
    size_gib = size_bytes / float(1024**3)
    min_vram = round(size_gib + float(spec.get("vram_overhead_gib", 2.5)), 1)

    if "forced_tp" in spec:
        rec_tp = int(spec["forced_tp"])
    else:
        rec_tp = 1 if size_gib <= float(spec.get("tp1_max_gib", 24.0)) else 2

    # Account for RAM-offloaded towers/embeddings in VRAM requirement for NemoChonk.
    if spec.get("architecture") == "nemochonk_ktq":
        # Vision + embeddings (~4.5 GiB) live in host RAM; remaining weights + KV fit 2x 32 GiB.
        min_vram = round(max(size_gib - 3.5, 42.0), 1)

    entry: dict[str, Any] = {
        "id": model_id,
        "family": spec["family"],
        "quant": quant,
        "name": f"{spec['family']} ({quant})",
        "architecture": spec["architecture"],
        "tier": spec["tier"],
        "summary": f"{spec['summary_prefix']}, {quant}",
        "size_bytes": size_bytes,
        "min_vram_gib": min_vram,
        "recommended_tp": rec_tp,
        "recommended": quant in spec.get("recommended_quants", set()),
        "gpu_targets": list(GPU_TARGETS),
        "filename": filename,
        "hf_repo": repo,
        "sha256": sha256,
        "radiance_options": dict(spec.get("radiance_options", {})),
    }
    min_ram = float(spec.get("min_ram_gib", 0.0))
    if min_ram > 0:
        entry["min_ram_gib"] = min_ram
    return entry


def generate_catalog(org: str = HF_ORG) -> dict[str, Any]:
    repos_raw = fetch_json(f"https://huggingface.co/api/models?author={org}&limit=100")
    public_repos = [
        r["id"]
        for r in repos_raw
        if not r.get("private", False) and str(r.get("id", "")).startswith(f"{org}/")
    ]
    public_repos.sort(key=lambda r: (REPO_SPECS.get(r, {}).get("order", 999), r.lower()))

    models: list[dict[str, Any]] = []
    for repo in public_repos:
        spec = REPO_SPECS.get(repo)
        if spec is None:
            print(f"note: skipping uncurated repo {repo} (add to REPO_SPECS to include)", file=sys.stderr)
            continue
        tree = fetch_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
        rads = [x for x in tree if str(x.get("path", "")).endswith(".rad")]
        rads.sort(key=lambda x: int(x.get("size", 0)), reverse=True)
        for item in rads:
            models.append(build_entry(repo, item, spec))

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": 1,
        "plugin": "radiance-ktq",
        "updated_at": now,
        "models": models,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate model-catalog.json from the ktquant HF org.")
    ap.add_argument("--org", default=HF_ORG, help="Hugging Face organization (default: ktquant)")
    ap.add_argument("--out", default="model-catalog.json", help="Output JSON path")
    args = ap.parse_args()

    cat = generate_catalog(args.org)
    out_path = pathlib.Path(args.out)
    out_path.write_text(json.dumps(cat, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(cat['models'])} models from huggingface.co/{args.org})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
