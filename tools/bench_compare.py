#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""bench_compare.py -- A/B comparator and regression detector for bench_oot.py JSON reports.

Diffs candidate JSON against baseline JSON (microbench or serving/KL), flags speed
regressions and KL/parity drift against explicit thresholds, and emits a clean ASCII
Markdown table ready for PR descriptions and release notes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSION = 1


def _validate_report(data: Any, label: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{label}: expected JSON object")
    sv = data.get("schema_version")
    if sv != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(f"{label}: unsupported schema_version={sv!r} (expected {SUPPORTED_SCHEMA_VERSION})")
    kind = data.get("kind")
    if kind not in ("micro", "serving"):
        raise ValueError(f"{label}: unsupported kind={kind!r} (expected 'micro' or 'serving')")
    return data


def _pct_delta(base: float, cand: float) -> float | None:
    if base == 0.0:
        return None
    return (cand - base) / base * 100.0


def _fmt_num(val: float | None, fmt: str = ".2f") -> str:
    if val is None:
        return "n/a"
    return format(val, fmt)


def _fmt_pct(pct: float | None) -> str:
    if pct is None:
        return "n/a"
    return f"{pct:+.2f}%"


def compare_micro(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    max_speed_regress_pct: float = 3.0,
) -> dict[str, Any]:
    """Compare dense and MoE microbench rows between baseline and candidate reports."""
    base_dense = {
        (r["shape"], r["N"], r["K"], r["M"], r["mode"], r.get("rate", "")): r
        for r in base.get("dense_rows", [])
    }
    cand_dense = {
        (r["shape"], r["N"], r["K"], r["M"], r["mode"], r.get("rate", "")): r
        for r in cand.get("dense_rows", [])
    }

    dense_diffs: list[dict[str, Any]] = []
    regressions: list[str] = []

    for key in sorted(set(base_dense) & set(cand_dense)):
        br = base_dense[key]
        cr = cand_dense[key]
        b_us = float(br["us_median"])
        c_us = float(cr["us_median"])
        pct = _pct_delta(b_us, c_us)
        # Lower latency is better; positive pct above threshold is a regression.
        is_reg = pct is not None and pct > max_speed_regress_pct
        is_imp = pct is not None and pct < -max_speed_regress_pct
        status = "REGRESS" if is_reg else ("FASTER" if is_imp else "OK")
        name = f"{key[0]} M={key[3]} {key[4]}" + (f" K{key[5]}" if key[5] else "")
        if is_reg:
            regressions.append(f"dense {name}: latency {b_us:.2f} -> {c_us:.2f} us ({pct:+.2f}%)")
        dense_diffs.append(
            {
                "name": name,
                "metric": "us_median",
                "baseline": b_us,
                "candidate": c_us,
                "delta": c_us - b_us,
                "delta_pct": pct,
                "status": status,
            }
        )

    base_moe = {
        (r["shape"], r["M"], r.get("rate_gu", ""), r.get("rate_dn", ""), r.get("moe_mode", "auto")): r
        for r in base.get("moe_rows", [])
    }
    cand_moe = {
        (r["shape"], r["M"], r.get("rate_gu", ""), r.get("rate_dn", ""), r.get("moe_mode", "auto")): r
        for r in cand.get("moe_rows", [])
    }

    moe_diffs: list[dict[str, Any]] = []
    for key in sorted(set(base_moe) & set(cand_moe)):
        br = base_moe[key]
        cr = cand_moe[key]
        # Prefer chained pair latency (ch1_pair_us) when present in both, else ch0_pair_us.
        if br.get("ch1_pair_us") is not None and cr.get("ch1_pair_us") is not None:
            mfield = "ch1_pair_us"
        else:
            mfield = "ch0_pair_us"
        b_us = float(br[mfield])
        c_us = float(cr[mfield])
        pct = _pct_delta(b_us, c_us)
        is_reg = pct is not None and pct > max_speed_regress_pct
        is_imp = pct is not None and pct < -max_speed_regress_pct
        status = "REGRESS" if is_reg else ("FASTER" if is_imp else "OK")
        name = f"{key[0]} M={key[1]} ({mfield})"
        if is_reg:
            regressions.append(f"moe {name}: {b_us:.1f} -> {c_us:.1f} us ({pct:+.2f}%)")
        moe_diffs.append(
            {
                "name": name,
                "metric": mfield,
                "baseline": b_us,
                "candidate": c_us,
                "delta": c_us - b_us,
                "delta_pct": pct,
                "status": status,
            }
        )

    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "kind": "micro",
        "baseline_label": base.get("label", "baseline"),
        "candidate_label": cand.get("label", "candidate"),
        "status": "REGRESSION" if regressions else "PASS",
        "regressions": regressions,
        "dense_diffs": dense_diffs,
        "moe_diffs": moe_diffs,
        "thresholds": {"max_speed_regress_pct": max_speed_regress_pct},
    }


def compare_serving(
    base: dict[str, Any],
    cand: dict[str, Any],
    *,
    max_speed_regress_pct: float = 3.0,
    max_kl_mean_regress_pct: float = 2.0,
    max_kl_p99_regress_pct: float = 5.0,
    max_top1_drop_pp: float = 0.25,
    max_ppl_ratio_delta: float = 0.005,
) -> dict[str, Any]:
    """Compare serving speed (c1, c8, pp8k), KL quantiles, top-1, PPL ratio, and .rad size."""
    bs = base.get("serving") or {}
    cs = cand.get("serving") or {}
    bk = base.get("kl") or {}
    ck = cand.get("kl") or {}
    bm = base.get("model") or {}
    cm = cand.get("model") or {}

    rows: list[dict[str, Any]] = []
    regressions: list[str] = []

    def add_speed_row(label: str, bval: float | None, cval: float | None) -> None:
        if bval is None and cval is None:
            return
        pct = _pct_delta(bval, cval) if (bval is not None and cval is not None) else None
        # Higher tok/s is better; negative pct worse than -max_speed_regress_pct is a regression.
        is_reg = pct is not None and pct < -max_speed_regress_pct
        is_imp = pct is not None and pct > max_speed_regress_pct
        status = "REGRESS" if is_reg else ("FASTER" if is_imp else "OK")
        if is_reg:
            regressions.append(f"{label}: {bval:.2f} -> {cval:.2f} tok/s ({pct:+.2f}%)")
        rows.append(
            {
                "section": "serving",
                "metric": label,
                "unit": "tok/s",
                "baseline": bval,
                "candidate": cval,
                "delta": (cval - bval) if (bval is not None and cval is not None) else None,
                "delta_pct": pct,
                "status": status,
            }
        )

    add_speed_row("decode c1", bs.get("c1_tok_s"), cs.get("c1_tok_s"))
    add_speed_row("decode c8", bs.get("c8_tok_s"), cs.get("c8_tok_s"))
    add_speed_row("prefill pp8k", bs.get("pp8k_tok_s"), cs.get("pp8k_tok_s"))
    b_pref = bs.get("prefill") if isinstance(bs.get("prefill"), dict) else {}
    c_pref = cs.get("prefill") if isinstance(cs.get("prefill"), dict) else {}
    extra_plens = sorted(
        {k for k in set(b_pref.keys()) | set(c_pref.keys()) if str(k) != "8192"},
        key=lambda x: (int(x) if str(x).isdigit() else 0, str(x)),
    )
    for plen in extra_plens:
        add_speed_row(f"prefill pp{plen}", b_pref.get(plen), c_pref.get(plen))

    # Greedy parity check
    bg = bs.get("greedy_match")
    cg = cs.get("greedy_match")
    if cg is False:
        regressions.append("greedy_match: candidate failed greedy parity check (false)")
    if bg is not None or cg is not None:
        rows.append(
            {
                "section": "serving",
                "metric": "greedy_match",
                "unit": "bool",
                "baseline": bg,
                "candidate": cg,
                "delta": None,
                "delta_pct": None,
                "status": "REGRESS" if cg is False else "OK",
            }
        )

    # Exact on-disk .rad size (GiB)
    b_gib = bm.get("rad_gib")
    c_gib = cm.get("rad_gib")
    if b_gib is not None or c_gib is not None:
        pct = _pct_delta(b_gib, c_gib) if (b_gib is not None and c_gib is not None) else None
        rows.append(
            {
                "section": "size",
                "metric": "on-disk .rad",
                "unit": "GiB",
                "baseline": b_gib,
                "candidate": c_gib,
                "delta": (c_gib - b_gib) if (b_gib is not None and c_gib is not None) else None,
                "delta_pct": pct,
                "status": "INFO",
            }
        )

    # KL metrics (lower is better for mean/median/p99/p99.9/max/ppl_ratio; higher is better for top1_pct)
    kl_specs = [
        ("KL mean", "mean", max_kl_mean_regress_pct, "rel_lower"),
        ("KL median", "median", None, "rel_lower"),
        ("KL p99", "p99", max_kl_p99_regress_pct, "rel_lower"),
        ("KL p99.9", "p99_9", None, "rel_lower"),
        ("KL max", "max", None, "rel_lower"),
        ("top-1 agree (%)", "top1_pct", max_top1_drop_pp, "abs_higher"),
        ("PPL ratio", "ppl_ratio", max_ppl_ratio_delta, "abs_lower"),
    ]
    for label, field, thresh, mode in kl_specs:
        bval = bk.get(field)
        cval = ck.get(field)
        if bval is None and cval is None:
            continue
        delta = (cval - bval) if (bval is not None and cval is not None) else None
        pct = _pct_delta(bval, cval) if (bval is not None and cval is not None) else None
        status = "OK"
        if thresh is not None and bval is not None and cval is not None:
            if mode == "rel_lower" and pct is not None and pct > thresh:
                status = "REGRESS"
                regressions.append(f"{label}: {bval:.6f} -> {cval:.6f} ({pct:+.2f}% > +{thresh:.2f}%)")
            elif mode == "abs_higher" and delta is not None and delta < -thresh:
                status = "REGRESS"
                regressions.append(f"{label}: {bval:.3f}% -> {cval:.3f}% ({delta:+.3f} pp < -{thresh:.3f} pp)")
            elif mode == "abs_lower" and delta is not None and delta > thresh:
                status = "REGRESS"
                regressions.append(f"{label}: {bval:.5f} -> {cval:.5f} ({delta:+.5f} > +{thresh:.5f})")
        rows.append(
            {
                "section": "kl",
                "metric": label,
                "unit": "",
                "baseline": bval,
                "candidate": cval,
                "delta": delta,
                "delta_pct": pct,
                "status": status,
            }
        )

    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "kind": "serving",
        "baseline_label": base.get("label", "baseline"),
        "candidate_label": cand.get("label", "candidate"),
        "status": "REGRESSION" if regressions else "PASS",
        "regressions": regressions,
        "rows": rows,
        "thresholds": {
            "max_speed_regress_pct": max_speed_regress_pct,
            "max_kl_mean_regress_pct": max_kl_mean_regress_pct,
            "max_kl_p99_regress_pct": max_kl_p99_regress_pct,
            "max_top1_drop_pp": max_top1_drop_pp,
            "max_ppl_ratio_delta": max_ppl_ratio_delta,
        },
    }


def compare_reports(base: Any, cand: Any, **thresholds: Any) -> dict[str, Any]:
    b = _validate_report(base, "baseline")
    c = _validate_report(cand, "candidate")
    if b["kind"] != c["kind"]:
        raise ValueError(f"report kind mismatch: baseline={b['kind']!r} vs candidate={c['kind']!r}")
    if b["kind"] == "micro":
        return compare_micro(
            b,
            c,
            max_speed_regress_pct=thresholds.get("max_speed_regress_pct", 3.0),
        )
    return compare_serving(
        b,
        c,
        max_speed_regress_pct=thresholds.get("max_speed_regress_pct", 3.0),
        max_kl_mean_regress_pct=thresholds.get("max_kl_mean_regress_pct", 2.0),
        max_kl_p99_regress_pct=thresholds.get("max_kl_p99_regress_pct", 5.0),
        max_top1_drop_pp=thresholds.get("max_top1_drop_pp", 0.25),
        max_ppl_ratio_delta=thresholds.get("max_ppl_ratio_delta", 0.005),
    )


def render_markdown(diff: dict[str, Any]) -> str:
    """Render an ASCII-only Markdown A/B comparison table ready for PRs and release notes."""
    b_lbl = diff["baseline_label"]
    c_lbl = diff["candidate_label"]
    lines = [
        f"# Benchmark A/B Comparison ({diff['kind']}: {diff['status']})",
        "",
        f"- Baseline: `{b_lbl}`",
        f"- Candidate: `{c_lbl}`",
        f"- Verdict: **{diff['status']}**",
        "",
    ]

    if diff["kind"] == "micro":
        if diff["dense_diffs"]:
            lines.extend(
                [
                    "## Dense Microbench (`bench_twopass`, lower us is better)",
                    "",
                    "| Case | Baseline (us) | Candidate (us) | Delta (us) | Delta % | Status |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for r in diff["dense_diffs"]:
                lines.append(
                    f"| `{r['name']}` | {r['baseline']:.2f} | {r['candidate']:.2f} | "
                    f"{r['delta']:+.2f} | {_fmt_pct(r['delta_pct'])} | **{r['status']}** |"
                )
            lines.append("")

        if diff["moe_diffs"]:
            lines.extend(
                [
                    "## MoE Microbench (`test_moe --bench`, lower us is better)",
                    "",
                    "| Case | Baseline (us) | Candidate (us) | Delta (us) | Delta % | Status |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for r in diff["moe_diffs"]:
                lines.append(
                    f"| `{r['name']}` | {r['baseline']:.1f} | {r['candidate']:.1f} | "
                    f"{r['delta']:+.1f} | {_fmt_pct(r['delta_pct'])} | **{r['status']}** |"
                )
            lines.append("")

        if not diff["dense_diffs"] and not diff["moe_diffs"]:
            lines.append("No overlapping microbench cases found between baseline and candidate.")
            lines.append("")
    else:
        lines.extend(
            [
                "| Metric | Baseline | Candidate | Delta | Delta % | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in diff["rows"]:
            m = r["metric"]
            bval = r["baseline"]
            cval = r["candidate"]
            dval = r["delta"]
            if r["unit"] == "bool":
                b_s = str(bval) if bval is not None else "n/a"
                c_s = str(cval) if cval is not None else "n/a"
                d_s = "-"
                p_s = "-"
            else:
                fmt = ".6f" if m.startswith("KL ") else (".4f" if m in ("PPL ratio", "on-disk .rad") else ".2f")
                b_s = _fmt_num(bval, fmt)
                c_s = _fmt_num(cval, fmt)
                d_s = f"{dval:+{fmt}}" if dval is not None else "n/a"
                p_s = _fmt_pct(r["delta_pct"])
            lines.append(f"| {m} | {b_s} | {c_s} | {d_s} | {p_s} | **{r['status']}** |")
        lines.append("")

    if diff["regressions"]:
        lines.append("## Flagged Regressions")
        lines.append("")
        for msg in diff["regressions"]:
            lines.append(f"- {msg}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare baseline vs candidate bench_oot.py JSON reports.")
    ap.add_argument("--baseline", required=True, help="Baseline JSON report path")
    ap.add_argument("--candidate", required=True, help="Candidate JSON report path")
    ap.add_argument("--max-speed-regress-pct", type=float, default=3.0)
    ap.add_argument("--max-kl-mean-regress-pct", type=float, default=2.0)
    ap.add_argument("--max-kl-p99-regress-pct", type=float, default=5.0)
    ap.add_argument("--max-top1-drop-pp", type=float, default=0.25)
    ap.add_argument("--max-ppl-ratio-delta", type=float, default=0.005)
    ap.add_argument("--md-out", default="", help="Write Markdown table to file instead of stdout")
    ap.add_argument("--json-out", default="", help="Optional comparison JSON output path")
    ap.add_argument("--fail-on-regress", action="store_true", help="Exit 1 when regressions are detected")
    args = ap.parse_args(argv)

    try:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        diff = compare_reports(
            base,
            cand,
            max_speed_regress_pct=args.max_speed_regress_pct,
            max_kl_mean_regress_pct=args.max_kl_mean_regress_pct,
            max_kl_p99_regress_pct=args.max_kl_p99_regress_pct,
            max_top1_drop_pp=args.max_top1_drop_pp,
            max_ppl_ratio_delta=args.max_ppl_ratio_delta,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    md = render_markdown(diff)
    if args.md_out:
        p = Path(args.md_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")

    if args.fail_on_regress and diff["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
