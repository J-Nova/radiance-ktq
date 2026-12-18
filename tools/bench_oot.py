#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""bench_oot.py -- reproducible microbench, serving (c1..c8), and KL runner for radiance-ktq.

Subcommands:
  micro    Run ktqi dense (bench_twopass), MoE (test_moe --bench), and optional delta kernel
           microbenchmarks and write normalized JSON (schema_version: 1).
  serving  Run standardized stock Radiance + OOT overlay serving (c1..c8, pp8k, max-num-seqs <= 8)
           and optional full-vocab KL evaluation, or ingest existing diagnose.json + kl.json files,
           recording exact on-disk .rad bytes and normalized JSON (schema_version: 1).

Both subcommands support --dry-run on CPU-only machines.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_IMAGE = "stilldeadcode/radiance:2.10.1"
DEFAULT_KERNELS = "libr4d,libavx,ktqi"

_MOE_HDR_RE = re.compile(
    r"^(?P<shape>[^|]+?)\s*\|\s*gu\s+K(?P<rate_gu>\S+)\s+dn\s+K(?P<rate_dn>\S+)\s*\|\s*"
    r"E=(?P<ne>\d+)\s+k=(?P<topk>\d+)\s+\[gu\s+(?P<gu_n>\d+)x(?P<gu_k>\d+),\s*"
    r"dn\s+(?P<dn_n>\d+)x(?P<dn_k>\d+)\]\s+h_rot=(?P<h_rot>\d+)\s+limit=(?P<limit>[0-9.+-]+)"
)
_MOE_ROW_RE = re.compile(
    r"^\s*(?P<M>\d+)\s+(?P<rows>\d+)\s+(?P<live>\d+)\s*\|\s*"
    r"(?P<ch0_gu>[0-9.]+)\s+(?P<ch0_dn>[0-9.]+)\s+(?P<ch0_pair>[0-9.]+)\s+(?P<ch0_tps>[0-9.]+)\s*\|\s*"
    r"(?P<ch1_gu>[0-9.]+|n/a)\s+(?P<ch1_dn>[0-9.]+|n/a)\s+(?P<ch1_pair>[0-9.]+|n/a)\s+(?P<ch1_tps>[0-9.]+|n/a)\s*$"
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_rev(repo: Path) -> str:
    if shutil.which("git") is None or not (repo / ".git").exists():
        return "unknown"
    res = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else "unknown"


def count_cpuset_cores(spec: str) -> int:
    """Count CPU cores selected by a Docker --cpuset-cpus spec; raise ValueError if invalid."""
    if not spec or not spec.strip():
        raise ValueError("empty cpuset spec")
    total = 0
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            raise ValueError(f"empty segment in cpuset spec: {spec!r}")
        if "-" in part:
            pieces = part.split("-", 1)
            if not (pieces[0].isdigit() and pieces[1].isdigit()):
                raise ValueError(f"invalid cpuset range: {part!r}")
            lo, hi = int(pieces[0], 10), int(pieces[1], 10)
            if hi < lo:
                raise ValueError(f"inverted cpuset range: {part!r}")
            total += hi - lo + 1
        elif part.isdigit():
            total += 1
        else:
            raise ValueError(f"invalid cpuset token: {part!r}")
    return total


def parse_concurrency_list(spec: str, max_conc: int = 8) -> list[int]:
    """Parse comma-separated concurrency list enforcing 1 <= c <= max_conc."""
    if not spec or not spec.strip():
        raise ValueError("concurrency list must not be empty")
    out: list[int] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok or not tok.isdigit():
            raise ValueError(f"invalid concurrency value {tok!r} in {spec!r}")
        val = int(tok, 10)
        if val < 1 or val > max_conc:
            raise ValueError(f"concurrency {val} out of allowed range 1..{max_conc}")
        out.append(val)
    return out


def normalize_cards(spec: str) -> str:
    table = {"k01": "0,1", "k23": "2,3", "k0": "0", "k1": "1", "k2": "2", "k3": "3"}
    if spec in table:
        return table[spec]
    if re.fullmatch(r"\d+(,\d+)*", spec):
        return spec
    raise ValueError(f"unsupported --cards value: {spec!r}")


def _opt_float(val: str) -> float | None:
    s = val.strip()
    if not s or s.lower() == "n/a":
        return None
    return float(s)


def parse_bench_twopass_csv(text: str, rate: str = "", codebook: str = "mad") -> list[dict[str, Any]]:
    """Parse bench_twopass --csv output into normalized dense microbench rows."""
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    required = {"shape", "N", "K", "M", "mode", "us_median", "us_min", "tflops", "rc"}
    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise ValueError(f"bench_twopass CSV missing required columns: {reader.fieldnames}")
    for rec in reader:
        if not rec.get("shape"):
            continue
        rows.append(
            {
                "shape": rec["shape"].strip(),
                "N": int(rec["N"]),
                "K": int(rec["K"]),
                "M": int(rec["M"]),
                "mode": rec["mode"].strip(),
                "rate": rate,
                "codebook": codebook,
                "us_median": float(rec["us_median"]),
                "us_min": float(rec["us_min"]),
                "tflops": float(rec["tflops"]),
                "rc": int(rec["rc"]),
                "y_fnv": (rec.get("y_fnv") or "").strip(),
            }
        )
    return rows


def parse_test_moe_bench_stdout(text: str, moe_mode: str = "auto") -> list[dict[str, Any]]:
    """Parse test_moe --bench stdout tables into normalized MoE microbench rows."""
    rows: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in text.splitlines():
        mh = _MOE_HDR_RE.match(line.strip())
        if mh:
            cur = {
                "shape": mh.group("shape").strip(),
                "rate_gu": mh.group("rate_gu"),
                "rate_dn": mh.group("rate_dn"),
                "n_expert": int(mh.group("ne")),
                "top_k": int(mh.group("topk")),
                "gu_n": int(mh.group("gu_n")),
                "gu_k": int(mh.group("gu_k")),
                "dn_n": int(mh.group("dn_n")),
                "dn_k": int(mh.group("dn_k")),
                "h_rot": int(mh.group("h_rot")),
                "limit": float(mh.group("limit")),
            }
            continue
        if cur is None:
            continue
        mr = _MOE_ROW_RE.match(line)
        if mr:
            rows.append(
                {
                    **cur,
                    "moe_mode": moe_mode,
                    "M": int(mr.group("M")),
                    "rows": int(mr.group("rows")),
                    "live": int(mr.group("live")),
                    "ch0_gu_us": float(mr.group("ch0_gu")),
                    "ch0_dn_us": float(mr.group("ch0_dn")),
                    "ch0_pair_us": float(mr.group("ch0_pair")),
                    "ch0_tok_s": float(mr.group("ch0_tps")),
                    "ch1_gu_us": _opt_float(mr.group("ch1_gu")),
                    "ch1_dn_us": _opt_float(mr.group("ch1_dn")),
                    "ch1_pair_us": _opt_float(mr.group("ch1_pair")),
                    "ch1_tok_s": _opt_float(mr.group("ch1_tps")),
                }
            )
    return rows


def _pick_num(obj: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in obj and obj[k] is not None:
            return float(obj[k])
    return None


def extract_kl_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize full-vocab KL metrics from kl.json (supporting nested summary/kl dicts)."""
    src = data
    for sub in ("kl", "summary", "metrics"):
        if isinstance(data.get(sub), dict) and (
            "mean" in data[sub] or "kl_mean" in data[sub] or "p99" in data[sub]
        ):
            src = data[sub]
            break

    top1 = _pick_num(src, "top1", "top_1", "top1_agree", "top1_pct")
    if top1 is None:
        top1 = _pick_num(data, "top1", "top_1", "top1_agree", "top1_pct")
    if top1 is not None and top1 <= 1.0:
        top1 = round(top1 * 100.0, 6)

    ppl_ratio = _pick_num(src, "ppl_ratio", "ppl_rel")
    if ppl_ratio is None:
        ppl_ratio = _pick_num(data, "ppl_ratio", "ppl_rel")
    if ppl_ratio is None:
        ppl_q = _pick_num(src, "ppl", "ppl_quant") or _pick_num(data, "ppl", "ppl_quant")
        ppl_r = _pick_num(src, "ppl_ref", "ref_ppl") or _pick_num(data, "ppl_ref", "ref_ppl")
        if ppl_q is not None and ppl_r is not None and ppl_r > 0.0:
            ppl_ratio = ppl_q / ppl_r

    n_docs = src.get("n_docs", data.get("n_docs", data.get("docs")))
    n_tokens = src.get("n_tokens", data.get("n_tokens", data.get("tokens", data.get("scored_positions"))))
    return {
        "mean": _pick_num(src, "mean", "kl_mean"),
        "median": _pick_num(src, "median", "p50", "kl_median"),
        "p99": _pick_num(src, "p99", "kl_p99"),
        "p99_9": _pick_num(src, "p99.9", "p99_9", "p999", "kl_p99_9"),
        "max": _pick_num(src, "max", "kl_max"),
        "top1_pct": top1,
        "ppl_ratio": ppl_ratio,
        "n_docs": int(n_docs) if n_docs is not None else None,
        "n_tokens": int(n_tokens) if n_tokens is not None else None,
    }


def _summary_median(summary: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        val = summary.get(k)
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict):
            med = _pick_num(val, "median", "mean", "p50", "value")
            if med is not None:
                return med
    return None


def extract_serving_metrics(diag: dict[str, Any]) -> dict[str, Any]:
    """Normalize BetterBench / radiance diagnose JSON metrics (c1..c8, pp8k, greedy parity)."""
    conc_map: dict[str, float] = {}
    prefill_map: dict[str, float] = {}

    # Format A: explicit dicts {"concurrency": {"1": 120.5, "8": 450.2}, "prefill": {"8192": 2100.0}}
    if isinstance(diag.get("concurrency"), dict):
        for k, v in diag["concurrency"].items():
            if isinstance(v, (int, float)):
                conc_map[str(k)] = float(v)
            elif isinstance(v, dict):
                tps = _pick_num(v, "tok_s", "tok_per_s", "decode_tok_s", "aggregate_tok_s", "tps")
                if tps is not None:
                    conc_map[str(k)] = tps
    elif isinstance(diag.get("concurrency"), list):
        # Format A2: Radiance v2.5.x diagnose.json list of {"streams": N, "summary": {...}}
        for item in diag["concurrency"]:
            if not isinstance(item, dict) or "streams" not in item:
                continue
            summary = item.get("summary") if isinstance(item.get("summary"), dict) else item
            tps = _summary_median(
                summary,
                "requests.aggregate_tok_s",
                "requests.stream_tok_s.p50",
                "aggregate_tok_s",
                "tok_s",
            )
            if tps is not None:
                conc_map[str(int(item["streams"]))] = tps

    if isinstance(diag.get("prefill"), dict):
        for k, v in diag["prefill"].items():
            if isinstance(v, (int, float)):
                prefill_map[str(k)] = float(v)
            elif isinstance(v, dict):
                tps = _pick_num(v, "tok_s", "tok_per_s", "prefill_tok_s", "tps")
                if tps is not None:
                    prefill_map[str(k)] = tps
    elif isinstance(diag.get("prefill"), list):
        # Format A2: Radiance v2.5.x diagnose.json list of {"requested_tokens": N, "summary": {...}}
        for item in diag["prefill"]:
            if not isinstance(item, dict):
                continue
            plen = item.get("requested_tokens", item.get("prompt_tokens"))
            if plen is None:
                continue
            summary = item.get("summary") if isinstance(item.get("summary"), dict) else item
            tps = _summary_median(
                summary,
                "requests.prefill_tok_s.p50",
                "prefill_tok_s",
                "tok_s",
            )
            if tps is not None:
                prefill_map[str(int(plen))] = tps

    # Format B: generic list of points [{"concurrency": 1, "tok_s": ...}, {"prefill_tokens": 8192, ...}]
    for list_key in ("decode", "points", "runs", "results"):
        items = diag.get(list_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if "concurrency" in item:
                tps = _pick_num(item, "tok_s", "tok_per_s", "decode_tok_s", "aggregate_tok_s", "tps")
                if tps is not None:
                    conc_map[str(int(item["concurrency"]))] = tps
            if "prefill_tokens" in item or "prompt_tokens" in item:
                plen = int(item.get("prefill_tokens", item.get("prompt_tokens")))
                tps = _pick_num(item, "prefill_tok_s", "tok_s", "tok_per_s", "tps")
                if tps is not None:
                    prefill_map[str(plen)] = tps

    # Format C: flat keys (c1_tok_s, c8_tok_s, pp8k_tok_s)
    c1 = _pick_num(diag, "c1_tok_s", "c1")
    c8 = _pick_num(diag, "c8_tok_s", "c8")
    pp8k = _pick_num(diag, "pp8k_tok_s", "pp8192_tok_s", "pp8k")
    if c1 is None and "1" in conc_map:
        c1 = conc_map["1"]
    if c8 is None and "8" in conc_map:
        c8 = conc_map["8"]
    if pp8k is None and "8192" in prefill_map:
        pp8k = prefill_map["8192"]

    greedy = diag.get("greedy_match")
    if greedy is None and "parity" in diag and isinstance(diag["parity"], dict):
        par = diag["parity"]
        if "greedy_match" in par:
            greedy = par.get("greedy_match")
        elif "compared" in par and "identical" in par:
            comp = int(par["compared"])
            ident = int(par["identical"])
            diff_list = par.get("differing") or []
            miss_list = par.get("missing") or []
            if comp > 0:
                greedy = (ident == comp) and (len(diff_list) == 0) and (len(miss_list) == 0)

    return {
        "c1_tok_s": c1,
        "c8_tok_s": c8,
        "pp8k_tok_s": pp8k,
        "concurrency": conc_map,
        "prefill": prefill_map,
        "greedy_match": bool(greedy) if greedy is not None else None,
    }


def _wrap_container_cmd(
    cmd: list[str],
    *,
    image: str,
    cards: str,
    cpuset: str,
    mounts: list[tuple[str, bool]],
    work_dir: Path,
    extra_env: dict[str, str] | None = None,
    network_host: bool = False,
) -> list[str]:
    if not image:
        return cmd
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    dcmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "host" if network_host else "none",
        "--init",
        "--user",
        uid_gid,
        "--group-add",
        "44",
        "--group-add",
        "992",
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri",
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1:-1",
        "--cpuset-cpus",
        cpuset,
        "-e",
        f"ROCR_VISIBLE_DEVICES={cards}",
        "-e",
        f"TMPDIR={work_dir / 'tmp'}",
    ]
    if extra_env:
        for k, v in extra_env.items():
            dcmd.extend(["-e", f"{k}={v}"])
    seen: set[str] = set()
    for p, ro in mounts:
        if not p or p in seen:
            continue
        seen.add(p)
        dcmd.extend(["-v", f"{p}:{p}:ro" if ro else f"{p}:{p}"])
    dcmd.extend(["--entrypoint", cmd[0], image, *cmd[1:]])
    return dcmd


def run_micro(args: argparse.Namespace, repo: Path) -> int:
    cpu_n = count_cpuset_cores(args.cpuset_cpus)
    if cpu_n < 1 or cpu_n > 12:
        print(f"ERROR: --cpuset-cpus must select 1..12 cores (got {cpu_n})", file=sys.stderr)
        return 2
    cards = normalize_cards(args.cards)
    first_card = cards.split(",")[0]

    build_dir = Path(args.build_dir).resolve() if args.build_dir else Path("<build-dir>")
    ktqi_so = (
        Path(args.ktqi_so).resolve()
        if args.ktqi_so
        else (build_dir / "radiance_home" / "kernels" / "ktqi.so")
    )
    bench_twopass = build_dir / "plugins" / "ktqi" / "bench_twopass"
    test_moe = build_dir / "plugins" / "ktqi" / "test_moe"
    rates = [r.strip() for r in args.rates.split(",") if r.strip()]
    if not rates:
        print("ERROR: --rates must not be empty", file=sys.stderr)
        return 2

    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(tempfile.gettempdir()) / "ktq-bench-micro"
    planned_cmds: list[list[str]] = []
    mounts = [(str(build_dir), False), (str(work_dir), False)]

    if not args.skip_dense:
        for rate in rates:
            csv_path = work_dir / f"dense_K{rate}.csv"
            raw_cmd = [
                str(bench_twopass),
                str(ktqi_so),
                "--rate",
                rate,
                "--codebook",
                args.codebook,
                "--reps",
                str(args.reps),
                "--m",
                args.m_list,
                "--modes",
                args.modes,
                "--csv",
                str(csv_path),
            ]
            if args.shapes:
                raw_cmd.extend(["--shapes", args.shapes])
            planned_cmds.append(
                _wrap_container_cmd(
                    raw_cmd, image=args.image, cards=first_card, cpuset=args.cpuset_cpus,
                    mounts=mounts, work_dir=work_dir,
                )
            )

    if not args.skip_moe:
        raw_moe = [str(test_moe), str(ktqi_so), "--bench"]
        if args.moe_mode:
            raw_moe.extend(["--mode", args.moe_mode])
        planned_cmds.append(
            _wrap_container_cmd(
                raw_moe, image=args.image, cards=first_card, cpuset=args.cpuset_cpus,
                mounts=mounts, work_dir=work_dir,
            )
        )

    if args.delta_bench_cmd:
        planned_cmds.append(["bash", "-lc", args.delta_bench_cmd])

    if args.dry_run:
        print(f"[dry-run] bench_oot.py micro cards={first_card} cpuset={args.cpuset_cpus} rates={','.join(rates)}")
        for cmd in planned_cmds:
            print("  " + " ".join(cmd))
        if args.out:
            report = {
                "schema_version": SCHEMA_VERSION,
                "kind": "micro",
                "mode": "dry_run",
                "timestamp_utc": _utc_now(),
                "git_rev": _git_rev(repo),
                "label": args.label or "dry-run",
                "config": {
                    "cards": first_card,
                    "cpuset_cpus": args.cpuset_cpus,
                    "rates": rates,
                    "codebook": args.codebook,
                    "m_list": args.m_list,
                    "modes": args.modes,
                    "moe_mode": args.moe_mode or "auto",
                },
                "dense_rows": [],
                "moe_rows": [],
                "delta_rows": [],
                "planned_commands": [" ".join(c) for c in planned_cmds],
            }
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[dry-run] wrote {out_path}")
        return 0

    if not args.build_dir or not build_dir.is_dir():
        print("ERROR: --build-dir must point to an existing HIP build directory", file=sys.stderr)
        return 2
    if not ktqi_so.is_file():
        print(f"ERROR: ktqi.so not found at {ktqi_so}", file=sys.stderr)
        return 1

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "tmp").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ROCR_VISIBLE_DEVICES"] = first_card
    env["TMPDIR"] = str(work_dir / "tmp")

    dense_rows: list[dict[str, Any]] = []
    moe_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []

    if not args.skip_dense:
        if not bench_twopass.is_file():
            print(f"ERROR: bench_twopass binary not found at {bench_twopass}", file=sys.stderr)
            return 1
        for rate in rates:
            csv_path = work_dir / f"dense_K{rate}.csv"
            raw_cmd = [
                str(bench_twopass),
                str(ktqi_so),
                "--rate",
                rate,
                "--codebook",
                args.codebook,
                "--reps",
                str(args.reps),
                "--m",
                args.m_list,
                "--modes",
                args.modes,
                "--csv",
                str(csv_path),
            ]
            if args.shapes:
                raw_cmd.extend(["--shapes", args.shapes])
            cmd = _wrap_container_cmd(
                raw_cmd, image=args.image, cards=first_card, cpuset=args.cpuset_cpus,
                mounts=mounts, work_dir=work_dir,
            )
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                print(res.stdout, end="")
                print(res.stderr, file=sys.stderr, end="")
                return res.returncode
            dense_rows.extend(parse_bench_twopass_csv(csv_path.read_text(encoding="utf-8"), rate=rate, codebook=args.codebook))

    if not args.skip_moe:
        if not test_moe.is_file():
            print(f"ERROR: test_moe binary not found at {test_moe}", file=sys.stderr)
            return 1
        raw_moe = [str(test_moe), str(ktqi_so), "--bench"]
        if args.moe_mode:
            raw_moe.extend(["--mode", args.moe_mode])
        cmd = _wrap_container_cmd(
            raw_moe, image=args.image, cards=first_card, cpuset=args.cpuset_cpus,
            mounts=mounts, work_dir=work_dir,
        )
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            print(res.stdout, end="")
            print(res.stderr, file=sys.stderr, end="")
            return res.returncode
        moe_rows.extend(parse_test_moe_bench_stdout(res.stdout, moe_mode=args.moe_mode or "auto"))

    if args.delta_bench_cmd:
        t0 = time.monotonic()
        res = subprocess.run(["bash", "-lc", args.delta_bench_cmd], env=env, capture_output=True, text=True, check=False)
        dur = round(time.monotonic() - t0, 3)
        if res.returncode != 0:
            print(res.stdout, end="")
            print(res.stderr, file=sys.stderr, end="")
            return res.returncode
        delta_rows.append({"name": "delta_bench_cmd", "duration_sec": dur, "rc": 0})
        if args.delta_bench_json and Path(args.delta_bench_json).is_file():
            extra = json.loads(Path(args.delta_bench_json).read_text(encoding="utf-8"))
            if isinstance(extra, list):
                delta_rows.extend(extra)

    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "micro",
        "mode": "live",
        "timestamp_utc": _utc_now(),
        "git_rev": _git_rev(repo),
        "label": args.label or "micro",
        "config": {
            "cards": first_card,
            "cpuset_cpus": args.cpuset_cpus,
            "rates": rates,
            "codebook": args.codebook,
            "m_list": args.m_list,
            "modes": args.modes,
            "moe_mode": args.moe_mode or "auto",
        },
        "dense_rows": dense_rows,
        "moe_rows": moe_rows,
        "delta_rows": delta_rows,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote microbench JSON: {out_path} ({len(dense_rows)} dense, {len(moe_rows)} moe rows)")
    else:
        sys.stdout.write(text)
    return 0


def run_serving(args: argparse.Namespace, repo: Path) -> int:
    cpu_n = count_cpuset_cores(args.cpuset_cpus)
    if cpu_n < 1 or cpu_n > 12:
        print(f"ERROR: --cpuset-cpus must select 1..12 cores (got {cpu_n})", file=sys.stderr)
        return 2
    if args.max_num_seqs < 1 or args.max_num_seqs > 8:
        print(f"ERROR: --max-num-seqs must be in 1..8 (got {args.max_num_seqs})", file=sys.stderr)
        return 2
    concs = parse_concurrency_list(args.concurrency, max_conc=8)
    if max(concs) > args.max_num_seqs:
        print(
            f"ERROR: max concurrency ({max(concs)}) exceeds --max-num-seqs ({args.max_num_seqs})",
            file=sys.stderr,
        )
        return 2
    cards = normalize_cards(args.cards)
    if args.tp not in (1, 2, 4):
        print(f"ERROR: --tp must be 1, 2, or 4 (got {args.tp})", file=sys.stderr)
        return 2

    rad_bytes: int | None = None
    rad_gib: float | None = None
    model_str = args.model or ""
    if model_str and Path(model_str).is_file():
        rad_bytes = Path(model_str).stat().st_size
        rad_gib = round(rad_bytes / (1024 ** 3), 4)

    # Ingest mode: normalize existing diagnose.json and/or kl.json without running containers.
    if args.diagnose_json or args.kl_json:
        serving_metrics: dict[str, Any] = {
            "c1_tok_s": None,
            "c8_tok_s": None,
            "pp8k_tok_s": None,
            "concurrency": {},
            "prefill": {},
            "greedy_match": None,
        }
        kl_metrics: dict[str, Any] | None = None
        if args.diagnose_json:
            diag_data = json.loads(Path(args.diagnose_json).read_text(encoding="utf-8"))
            serving_metrics = extract_serving_metrics(diag_data)
        if args.kl_json:
            kl_data = json.loads(Path(args.kl_json).read_text(encoding="utf-8"))
            kl_metrics = extract_kl_metrics(kl_data)

        report = {
            "schema_version": SCHEMA_VERSION,
            "kind": "serving",
            "mode": "ingest",
            "timestamp_utc": _utc_now(),
            "git_rev": _git_rev(repo),
            "label": args.label or (Path(model_str).stem if model_str else "serving"),
            "model": {
                "path": model_str,
                "rad_bytes": rad_bytes,
                "rad_gib": rad_gib,
            },
            "config": {
                "image": args.image,
                "kernels": args.kernels,
                "tp": args.tp,
                "cards": cards,
                "cpuset_cpus": args.cpuset_cpus,
                "max_num_seqs": args.max_num_seqs,
                "concurrency": concs,
                "prefill_len": args.prefill_len,
                "kv_cache_dtype": args.kv_cache_dtype,
            },
            "serving": serving_metrics,
            "kl": kl_metrics,
        }
        text = json.dumps(report, indent=2) + "\n"
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            print(f"Wrote serving/KL JSON: {out_path}")
        else:
            sys.stdout.write(text)
        return 0

    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path(tempfile.gettempdir()) / "ktq-bench-serving"
    home_str = str(Path(args.home).resolve()) if args.home else "<oot-home>"
    rad_home = home_str if ":/opt/radiance/share/radiance" in home_str else f"{home_str}:/opt/radiance/share/radiance"
    yaml_path = work_dir / "bench.yaml"
    diag_dir = work_dir / "diagnose"

    mounts: list[tuple[str, bool]] = [(str(work_dir), False)]
    if args.home:
        mounts.append((str(Path(args.home).resolve()), True))
    if model_str:
        mounts.append((str(Path(model_str).resolve().parent), True))
    if args.kld_ref:
        ref_p = Path(args.kld_ref).resolve()
        mounts.append((str(ref_p if ref_p.is_dir() else ref_p.parent), True))

    diag_cmd = _wrap_container_cmd(
        ["/opt/radiance/bin/radiance", "--config", str(yaml_path)],
        image=args.image,
        cards=cards,
        cpuset=args.cpuset_cpus,
        mounts=mounts,
        work_dir=work_dir,
        extra_env={
            "RADIANCE_HOME": rad_home,
            "HSA_ENABLE_IPC_MODE_LEGACY": "1",
            "HOME": str(work_dir / "home"),
        },
        network_host=True,
    )
    planned = [" ".join(diag_cmd)]
    if args.kld_ref:
        kl_out = work_dir / "kl.json"
        if args.kld_cmd:
            planned.append(args.kld_cmd)
        else:
            kld_cmd = _wrap_container_cmd(
                [
                    "/opt/radiance/bin/rad-kld",
                    "--model",
                    model_str or "<model.rad>",
                    "--kld-ref",
                    args.kld_ref,
                    "--out",
                    str(kl_out),
                ],
                image=args.image,
                cards=cards,
                cpuset=args.cpuset_cpus,
                mounts=mounts,
                work_dir=work_dir,
                extra_env={"RADIANCE_HOME": rad_home},
            )
            planned.append(" ".join(kld_cmd))

    if args.dry_run:
        print(
            f"[dry-run] bench_oot.py serving image={args.image} tp={args.tp} cards={cards} "
            f"max_num_seqs={args.max_num_seqs} conc={args.concurrency} pp={args.prefill_len}"
        )
        for c in planned:
            print("  " + c)
        if args.out:
            report = {
                "schema_version": SCHEMA_VERSION,
                "kind": "serving",
                "mode": "dry_run",
                "timestamp_utc": _utc_now(),
                "git_rev": _git_rev(repo),
                "label": args.label or "dry-run",
                "model": {"path": model_str, "rad_bytes": rad_bytes, "rad_gib": rad_gib},
                "config": {
                    "image": args.image,
                    "kernels": args.kernels,
                    "tp": args.tp,
                    "cards": cards,
                    "cpuset_cpus": args.cpuset_cpus,
                    "max_num_seqs": args.max_num_seqs,
                    "concurrency": concs,
                    "prefill_len": args.prefill_len,
                    "kv_cache_dtype": args.kv_cache_dtype,
                },
                "serving": {
                    "c1_tok_s": None,
                    "c8_tok_s": None,
                    "pp8k_tok_s": None,
                    "concurrency": {},
                    "prefill": {},
                    "greedy_match": None,
                },
                "kl": None,
                "planned_commands": planned,
            }
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"[dry-run] wrote {out_path}")
        return 0

    if not model_str or not Path(model_str).is_file():
        print("ERROR: --model must point to an existing .rad file for live serving runs", file=sys.stderr)
        return 2
    if not args.home or not Path(args.home).is_dir():
        print("ERROR: --home must point to an existing OOT RADIANCE_HOME directory", file=sys.stderr)
        return 2

    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "tmp").mkdir(parents=True, exist_ok=True)
    (work_dir / "home").mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    yaml_text = (
        "server:\n"
        "  host: 127.0.0.1\n"
        f"  port: {args.port}\n"
        f'  kernels: "{args.kernels}"\n'
        "models:\n"
        "  bench:\n"
        f"    model: {Path(model_str).resolve()}\n"
        f"    tp: {args.tp}\n"
        "    p2p: on\n"
        "    tp-wire: exact\n"
        f"    kv-cache-dtype: {args.kv_cache_dtype}\n"
        f"    max-model-len: {max(args.prefill_len + args.decode_tokens + 512, 8192)}\n"
        f"    max-num-seqs: {args.max_num_seqs}\n"
        f"    diagnose: {diag_dir}\n"
        f"    diagnose-tokens: {args.decode_tokens}\n"
        f"    diagnose-concurrency: {args.concurrency}\n"
        f"    diagnose-runs: {args.runs}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    res = subprocess.run(diag_cmd, capture_output=False, check=False)
    if res.returncode != 0:
        return res.returncode

    diag_file = diag_dir / "diagnose.json"
    if not diag_file.is_file():
        print(f"ERROR: expected diagnose output missing: {diag_file}", file=sys.stderr)
        return 1
    serving_metrics = extract_serving_metrics(json.loads(diag_file.read_text(encoding="utf-8")))

    kl_metrics: dict[str, Any] | None = None
    if args.kld_ref:
        kl_out = work_dir / "kl.json"
        if args.kld_cmd:
            env = dict(os.environ)
            env["KTQ_BENCH_MODEL"] = str(Path(model_str).resolve())
            env["KTQ_BENCH_KLD_REF"] = str(Path(args.kld_ref).resolve())
            env["KTQ_BENCH_KL_OUT"] = str(kl_out)
            env["KTQ_BENCH_HOME"] = rad_home
            env["KTQ_BENCH_CARDS"] = cards
            kres = subprocess.run(["bash", "-lc", args.kld_cmd], env=env, check=False)
        else:
            kld_cmd = _wrap_container_cmd(
                [
                    "/opt/radiance/bin/rad-kld",
                    "--model",
                    str(Path(model_str).resolve()),
                    "--kld-ref",
                    str(Path(args.kld_ref).resolve()),
                    "--out",
                    str(kl_out),
                ],
                image=args.image,
                cards=cards,
                cpuset=args.cpuset_cpus,
                mounts=mounts,
                work_dir=work_dir,
                extra_env={"RADIANCE_HOME": rad_home},
            )
            kres = subprocess.run(kld_cmd, check=False)
        if kres.returncode != 0:
            return kres.returncode
        if not kl_out.is_file():
            print(f"ERROR: expected KL output missing: {kl_out}", file=sys.stderr)
            return 1
        kl_metrics = extract_kl_metrics(json.loads(kl_out.read_text(encoding="utf-8")))

    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "serving",
        "mode": "live",
        "timestamp_utc": _utc_now(),
        "git_rev": _git_rev(repo),
        "label": args.label or Path(model_str).stem,
        "model": {"path": str(Path(model_str).resolve()), "rad_bytes": rad_bytes, "rad_gib": rad_gib},
        "config": {
            "image": args.image,
            "kernels": args.kernels,
            "tp": args.tp,
            "cards": cards,
            "cpuset_cpus": args.cpuset_cpus,
            "max_num_seqs": args.max_num_seqs,
            "concurrency": concs,
            "prefill_len": args.prefill_len,
            "kv_cache_dtype": args.kv_cache_dtype,
        },
        "serving": serving_metrics,
        "kl": kl_metrics,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote serving/KL JSON: {out_path}")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Reproducible microbench, serving (c1..c8), and KL runner for radiance-ktq."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("micro", help="Run dense (bench_twopass), MoE (test_moe --bench), and delta microbenchmarks")
    pm.add_argument("--build-dir", default="", help="HIP CMake build directory")
    pm.add_argument("--ktqi-so", default="", help="Override path to kernels/ktqi.so")
    pm.add_argument("--rates", default="4", help="Comma-separated bitrates for bench_twopass (default: 4)")
    pm.add_argument("--codebook", default="mad", help="Codebook name (default: mad)")
    pm.add_argument("--reps", type=int, default=20, help="Repetitions per shape (default: 20)")
    pm.add_argument("--shapes", default="", help="Optional comma-separated bench_twopass shapes")
    pm.add_argument("--m-list", default="1,8,16,64,256,2048", help="Comma-separated M rows (default: 1,8,16,64,256,2048)")
    pm.add_argument("--modes", default="f16,a8", help="Comma-separated bench_twopass modes (default: f16,a8)")
    pm.add_argument("--moe-mode", default="", help="Optional test_moe --mode (auto|f16|dot|i8)")
    pm.add_argument("--skip-dense", action="store_true", help="Skip bench_twopass dense microbench")
    pm.add_argument("--skip-moe", action="store_true", help="Skip test_moe --bench MoE microbench")
    pm.add_argument("--delta-bench-cmd", default="", help="Optional delta kernel microbench shell command")
    pm.add_argument("--delta-bench-json", default="", help="Optional JSON file emitted by --delta-bench-cmd")
    pm.add_argument("--cards", default="2", help="GPU device index or k0..k3 (default: 2)")
    pm.add_argument("--image", default="", help="Optional container image for running HIP microbenches")
    pm.add_argument("--cpuset-cpus", default="8-19", help="CPU affinity <= 12 cores (default: 8-19)")
    pm.add_argument("--work-dir", default="", help="Temporary staging directory")
    pm.add_argument("--label", default="", help="Human-readable run label")
    pm.add_argument("--out", default="", help="Output JSON file path (stdout if omitted)")
    pm.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned commands")

    ps = sub.add_parser("serving", help="Run standardized serving (c1..c8, pp8k) and KL benchmarks or ingest JSON")
    ps.add_argument("--model", default="", help="Path to .rad container")
    ps.add_argument("--home", default="", help="OOT RADIANCE_HOME directory")
    ps.add_argument("--image", default=DEFAULT_IMAGE, help=f"Stock Radiance image (default: {DEFAULT_IMAGE})")
    ps.add_argument("--kernels", default=DEFAULT_KERNELS, help=f"server.kernels list (default: {DEFAULT_KERNELS})")
    ps.add_argument("--tp", type=int, default=2, help="Tensor-parallel world size: 1, 2, or 4 (default: 2)")
    ps.add_argument("--cards", default="2,3", help="GPU cards spec (default: 2,3)")
    ps.add_argument("--port", type=int, default=18095, help="Local validation port (default: 18095)")
    ps.add_argument("--cpuset-cpus", default="8-19", help="CPU affinity <= 12 cores (default: 8-19)")
    ps.add_argument("--max-num-seqs", type=int, default=8, help="max-num-seqs cap <= 8 (default: 8)")
    ps.add_argument("--concurrency", default="1,8", help="Comma-separated concurrency sweep <= 8 (default: 1,8)")
    ps.add_argument("--prefill-len", type=int, default=8192, help="Prefill length in tokens (default: 8192)")
    ps.add_argument("--decode-tokens", type=int, default=128, help="Decode tokens per point (default: 128)")
    ps.add_argument("--runs", type=int, default=2, help="Measured diagnose runs (default: 2)")
    ps.add_argument("--kv-cache-dtype", default="i8", help="KV cache dtype (default: i8)")
    ps.add_argument("--kld-ref", default="", help="Optional BF16 reference logits path for full-vocab KL")
    ps.add_argument("--kld-cmd", default="", help="Optional custom KL evaluation shell command")
    ps.add_argument("--diagnose-json", default="", help="Ingest existing diagnose.json instead of running live")
    ps.add_argument("--kl-json", default="", help="Ingest existing kl.json instead of running live")
    ps.add_argument("--work-dir", default="", help="Temporary staging directory")
    ps.add_argument("--label", default="", help="Human-readable run label")
    ps.add_argument("--out", default="", help="Output JSON file path (stdout if omitted)")
    ps.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned commands")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    try:
        if args.cmd == "micro":
            return run_micro(args, repo)
        if args.cmd == "serving":
            return run_serving(args, repo)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
