#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""run_release_bb.py -- Standardized BetterBench runner, scrubber, and history updater.

Manages versioned BetterBench release templates under benchmarks/templates/ and
privacy-scrubbed longitudinal benchmark reports under benchmarks/releases/.
Uses Python standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

UNICODE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u00b7", "|"),
    ("\u2014", "-"),
    ("\u2013", "-"),
    ("\u2248", "~"),
    ("\u00b1", "+/-"),
    ("\u2020", "*"),
    ("\u00f7", "/"),
    ("\u2265", ">="),
    ("\u00a7", "sec."),
    ("\u2022", "-"),
    ("\u2026", "..."),
)

HOST_LINE_RE = re.compile(r"(\*\*host\*\*:\s*)([^\s|]+)")
LOCAL_PATH_RE = re.compile(
    r"(?:/mnt/[A-Za-z0-9._-]+|/var/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/tmp/[A-Za-z0-9._-]+)/[^\s)`\"']+"
)
YAML_MODEL_LINE_RE = re.compile(r"^(\s*model:\s*)([^\s#]+)(.*)$", re.MULTILINE)


def _privacy_host_patterns() -> tuple[re.Pattern[str], ...]:
    """Reuse repository privacy patterns from lint_repo without duplicating tokens."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import lint_repo  # noqa: PLC0415

    return tuple(pat for pat, label in lint_repo.PRIVACY_PATTERNS if "host" in label)
SEMVER_TAG_RE = re.compile(r"^(?:ktq|exl3)-(\d+)\.(\d+)\.(\d+)-r(\d+)\.(\d+)\.(\d+)(.*)$")

COMBINED_RE = re.compile(
    r"decode t/s median\s*(?:~|\u2248)\s*\*\*([0-9.]+)\*\*,\s*"
    r"update p99\s*(?:~|\u2248)\s*\*\*([0-9.]+)\s*ms\*\*,\s*"
    r"TTFT p50\s*(?:~|\u2248)\s*\*\*([0-9.]+)\s*ms\*\*"
)
CATEGORY_RE = re.compile(
    r"^\|\s*(chat|code|file_edit|json|math|prose|reasoning|summarization)\s*\|\s*"
    r"(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)[*\u2020]?\s*\|\s*([0-9.]+)\s*\|\s*"
    r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
    re.MULTILINE,
)
CONCURRENCY_RE = re.compile(
    r"^\|\s*([1248])\s*\|\s*(\d+)/(\d+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*"
    r"([0-9.]+)[*\u2020]?\s*\|\s*([0-9.]+)\s*\|",
    re.MULTILINE,
)
PREFILL_RE = re.compile(
    r"^\|\s*(2000|8000|16000|32000|64000)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*\|\s*"
    r"([0-9.]+)[*\u2020]?\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)[*\u2020]?\s*\|",
    re.MULTILINE,
)
RAD_INFO_CODEBOOK_RE = re.compile(r"ktqi:[^/\s]+/(cub|mad)/")


def _replace_internal_path(match: re.Match[str]) -> str:
    raw = match.group(0)
    if raw.endswith(".rad"):
        return "/models/" + os.path.basename(raw)
    return "<local-path>"


def scrub_text(text: str) -> str:
    """Scrub internal hostnames, mount paths, local file footers, and non-ASCII symbols."""
    cleaned = text.replace("\r\n", "\n")
    for src, dst in UNICODE_REPLACEMENTS:
        cleaned = cleaned.replace(src, dst)
    cleaned = HOST_LINE_RE.sub(r"\1rdna4-bench", cleaned)
    for pat in _privacy_host_patterns():
        cleaned = pat.sub("rdna4-bench", cleaned)
    cleaned = LOCAL_PATH_RE.sub(_replace_internal_path, cleaned)

    out_lines: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped.startswith("wrote ") and (
            "report.html" in stripped or "results.json" in stripped
        ):
            continue
        if stripped.startswith("file:///"):
            continue
        out_lines.append(line.rstrip())
    return "\n".join(out_lines).strip() + "\n"


def sanitize_serve_yaml(text: str) -> str:
    """Rewrite local .rad model paths to /models/<basename>.rad and scrub internal tokens."""
    def _rewrite_model(match: re.Match[str]) -> str:
        prefix, path_val, suffix = match.groups()
        quote = ""
        inner = path_val
        if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in ("'", '"'):
            quote = inner[0]
            inner = inner[1:-1]
        base = os.path.basename(inner)
        rewritten = f"{quote}/models/{base}{quote}"
        return f"{prefix}{rewritten}{suffix}"

    updated = YAML_MODEL_LINE_RE.sub(_rewrite_model, text)
    return scrub_text(updated)


def extract_markdown_report(log_text: str) -> str:
    """Extract the '# BetterBench report' section from a BetterBench log and scrub it."""
    marker = "# BetterBench report"
    idx = log_text.find(marker)
    body = log_text[idx:] if idx >= 0 else log_text
    return scrub_text(body)


def parse_betterbench_log(text: str) -> dict[str, Any]:
    """Parse structured single-stream, concurrency, and prefill metrics from BetterBench text."""
    m_comb = COMBINED_RE.search(text)
    if not m_comb:
        raise ValueError("missing Combined single-stream summary line in BetterBench log")
    combined_decode = float(m_comb.group(1))
    update_p99 = float(m_comb.group(2))
    ttft_p50 = float(m_comb.group(3))

    categories: dict[str, dict[str, float | int]] = {}
    for m in CATEGORY_RE.finditer(text):
        categories[m.group(1)] = {
            "passes": int(m.group(2)),
            "ttft_p50_ms": float(m.group(3)),
            "update_p50_ms": float(m.group(5)),
            "update_p99_ms": float(m.group(6)),
            "tok_per_update": float(m.group(7)),
            "decode_tps_med": float(m.group(8)),
        }

    concurrency: dict[str, dict[str, float | int]] = {}
    total_errors = 0
    for m in CONCURRENCY_RE.finditer(text):
        ok = int(m.group(2))
        req = int(m.group(3))
        total_errors += max(0, req - ok)
        concurrency[m.group(1)] = {
            "ok": ok,
            "req": req,
            "aggregate_tps": float(m.group(4)),
            "ttft_p50_ms": float(m.group(5)),
            "per_req_decode_tps": float(m.group(7)),
        }

    prefill: dict[str, dict[str, float | int]] = {}
    for m in PREFILL_RE.finditer(text):
        prefill[m.group(1)] = {
            "prompt_tokens_med": int(m.group(2)),
            "ttft_p50_ms": float(m.group(3)),
            "pp_tps_low": float(m.group(4)),
            "pp_tps_median": float(m.group(5)),
            "pp_tps_high": float(m.group(6)),
        }

    if not concurrency:
        raise ValueError("missing Concurrency sweep rows in BetterBench log")
    if not prefill:
        raise ValueError("missing Prompt processing (prefill) sweep rows in BetterBench log")

    return {
        "single_stream": {
            "combined_decode_tps": combined_decode,
            "update_p99_ms": update_p99,
            "ttft_p50_ms": ttft_p50,
            "categories": categories,
        },
        "concurrency": concurrency,
        "prefill": prefill,
        "total_errors": total_errors,
    }


def detect_codebook_from_rad_info(rad_info_text: str) -> str | None:
    """Detect dominant KTQ codebook ('cub' or 'mad') from `rad-info -v` output."""
    counts = {"cub": 0, "mad": 0}
    for m in RAD_INFO_CODEBOOK_RE.finditer(rad_info_text):
        counts[m.group(1)] += 1
    if counts["cub"] == 0 and counts["mad"] == 0:
        return None
    return "cub" if counts["cub"] >= counts["mad"] else "mad"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_container(
    rad_path: Path,
    preset: dict[str, Any],
    *,
    verify_sha: bool = True,
    rad_info_text: str | None = None,
) -> dict[str, str]:
    """Validate container filename, optional SHA-256 digest, and optional codebook match."""
    if not rad_path.is_file():
        raise FileNotFoundError(f"container file not found: {rad_path}")
    expected_name = preset["container"]
    if rad_path.name != expected_name:
        raise ValueError(
            f"container filename mismatch: got {rad_path.name!r}, expected {expected_name!r}"
        )
    digest = ""
    expected_sha = preset.get("expected_sha256") or ""
    if verify_sha and expected_sha:
        digest = sha256_file(rad_path)
        if digest.lower() != expected_sha.lower():
            raise ValueError(
                f"container SHA-256 mismatch for {rad_path.name}: "
                f"got {digest}, expected {expected_sha}"
            )
    expected_cb = preset.get("expected_codebook") or ""
    detected_cb = ""
    if rad_info_text is not None and expected_cb in ("cub", "mad"):
        detected = detect_codebook_from_rad_info(rad_info_text)
        if detected is None:
            raise ValueError(
                f"could not detect KTQ codebook in rad-info output for {rad_path.name}"
            )
        detected_cb = detected
        if detected_cb != expected_cb:
            raise ValueError(
                f"container codebook mismatch for {rad_path.name}: "
                f"detected {detected_cb!r}, expected {expected_cb!r}"
            )
    return {"sha256": digest, "codebook": detected_cb or expected_cb}


def load_matrix(root: Path = REPO_ROOT) -> dict[str, Any]:
    matrix_path = root / "benchmarks" / "templates" / "matrix.json"
    return json.loads(matrix_path.read_text(encoding="utf-8"))


def release_sort_key(tag: str) -> tuple[int, tuple[int, ...], str]:
    m = SEMVER_TAG_RE.match(tag)
    if not m:
        return (1, (), tag)
    nums = tuple(int(m.group(i)) for i in range(1, 7))
    return (0, nums, m.group(7))


def _fmt_delta(curr: float, prev: float | None) -> str:
    if prev is None or prev == 0.0:
        return "-"
    pct = (curr - prev) / prev * 100.0
    sign = "+" if pct >= 0.0 else ""
    return f"{sign}{pct:.1f}%"


def render_index_md(releases_dir: Path, matrix: dict[str, Any] | None = None) -> str:
    """Render pure-ASCII benchmarks/releases/INDEX.md with cross-release trend deltas."""
    presets_meta = (matrix or {}).get("presets", {})
    by_preset: dict[str, list[dict[str, Any]]] = {}

    if releases_dir.is_dir():
        for summary_path in sorted(releases_dir.glob("*/*/summary.json")):
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            preset_id = data["preset"]
            by_preset.setdefault(preset_id, []).append(data)

    lines: list[str] = [
        "# Release Benchmark History",
        "",
        "Auto-generated by `tools/run_release_bb.py index`. All runs use stock Radiance with",
        "lossless `f16` prefill (`RADIANCE_KTQ_PREFILL=off`), `tp-wire: exact`, `230 W` per card,",
        "and vendor `temp: 1.0` BetterBench sampling.",
        "",
    ]

    if not by_preset:
        lines.extend([
            "No release benchmark summaries have been ingested yet.",
            "",
            "Run `python3 tools/run_release_bb.py ingest ...` to record a release.",
            "",
        ])
        return "\n".join(lines)

    preset_order = list(presets_meta.keys()) + sorted(
        p for p in by_preset.keys() if p not in presets_meta
    )
    for preset_id in preset_order:
        rows = by_preset.get(preset_id)
        if not rows:
            continue
        rows.sort(key=lambda r: release_sort_key(r["release"]))
        display = presets_meta.get(preset_id, {}).get("display_name", preset_id)
        container = rows[-1].get("container", "")
        codebook = rows[-1].get("codebook", "")
        lines.extend([
            f"## {display}",
            "",
            f"- Preset: `{preset_id}` | Container: `{container}` | Codebook: `{codebook}`",
            "",
            "| Release | Decode (tok/s) | Delta | c=8 (tok/s) | Delta | 8K PP | 64K PP | Delta | Errors | Report |",
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|---|",
        ])
        prev_row: dict[str, Any] | None = None
        for r in rows:
            rel_tag = r["release"]
            dec = float(r["single_stream"]["combined_decode_tps"])
            c8 = float(r["concurrency"]["8"]["aggregate_tps"])
            pp8 = float(r["prefill"]["8000"]["pp_tps_median"])
            pp64 = float(r["prefill"]["64000"]["pp_tps_median"])
            errs = int(r.get("total_errors", 0))
            p_dec = float(prev_row["single_stream"]["combined_decode_tps"]) if prev_row else None
            p_c8 = float(prev_row["concurrency"]["8"]["aggregate_tps"]) if prev_row else None
            p_pp64 = float(prev_row["prefill"]["64000"]["pp_tps_median"]) if prev_row else None
            report_link = f"[report]({rel_tag}/{preset_id}/report.md)"
            lines.append(
                f"| `{rel_tag}` | {dec:.1f} | {_fmt_delta(dec, p_dec)} | "
                f"{c8:.1f} | {_fmt_delta(c8, p_c8)} | {pp8:.1f} | {pp64:.1f} | "
                f"{_fmt_delta(pp64, p_pp64)} | {errs} | {report_link} |"
            )
            prev_row = r
        lines.append("")

    return "\n".join(lines)


def ingest_run(
    *,
    root: Path,
    release: str,
    preset_id: str,
    input_dir: Path,
    radiance_image: str,
    git_sha: str,
    date_str: str | None = None,
    codebook_override: str | None = None,
    container_sha256: str = "",
) -> Path:
    """Ingest a BetterBench run directory into benchmarks/releases/<release>/<preset>/."""
    matrix = load_matrix(root)
    presets = matrix["presets"]
    if preset_id not in presets:
        raise ValueError(f"unknown preset {preset_id!r}; expected one of {sorted(presets)}")
    preset = presets[preset_id]

    log_path = input_dir / "betterbench.log"
    if not log_path.is_file():
        raise FileNotFoundError(f"missing betterbench.log in {input_dir}")
    raw_log = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_betterbench_log(raw_log)
    report_md = extract_markdown_report(raw_log)

    serve_src = input_dir / "serve.yaml"
    if not serve_src.is_file():
        serve_src = root / "benchmarks" / "templates" / preset["serve_yaml"]
    serve_yaml = sanitize_serve_yaml(serve_src.read_text(encoding="utf-8"))

    bb_src = input_dir / "bb-config.json"
    if not bb_src.is_file():
        bb_src = root / "benchmarks" / "templates" / preset["bb_config"]
    bb_cfg = json.loads(bb_src.read_text(encoding="utf-8"))

    out_dir = root / "benchmarks" / "releases" / release / preset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "schema_version": 1,
        "release": release,
        "preset": preset_id,
        "display_name": preset["display_name"],
        "date": date_str or dt.date.today().isoformat(),
        "radiance_image": radiance_image,
        "git_sha": git_sha,
        "container": preset["container"],
        "codebook": codebook_override or preset["expected_codebook"],
        "container_sha256": container_sha256 or preset.get("expected_sha256", ""),
        "hardware": matrix["hardware_baseline"],
        "power_cap_w": matrix["power_cap_w"],
        "tp": preset["tp"],
        "tp_wire": preset["tp_wire"],
        "kv_cache_dtype": preset["kv_cache_dtype"],
        "max_model_len": preset["max_model_len"],
        "prefill_mode": matrix["prefill_mode"],
        "single_stream": parsed["single_stream"],
        "concurrency": parsed["concurrency"],
        "prefill": parsed["prefill"],
        "total_errors": parsed["total_errors"],
    }

    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    (out_dir / "serve.yaml").write_text(serve_yaml, encoding="utf-8")
    (out_dir / "bb-config.json").write_text(
        json.dumps(bb_cfg, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )

    releases_dir = root / "benchmarks" / "releases"
    (releases_dir / "INDEX.md").write_text(
        render_index_md(releases_dir, matrix), encoding="utf-8"
    )
    return out_dir


def validate_benchmarks_tree(root: Path = REPO_ROOT) -> list[str]:
    """Validate benchmarks/templates/matrix.json, JSON configs, and committed summaries."""
    errors: list[str] = []
    bench_dir = root / "benchmarks"
    if not bench_dir.is_dir():
        return []
    tmpl_dir = bench_dir / "templates"
    matrix_path = tmpl_dir / "matrix.json"
    if not matrix_path.is_file():
        return [f"{matrix_path}: missing matrix.json"]

    try:
        matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{matrix_path}: invalid JSON: {exc}"]

    if matrix.get("schema_version") != 1:
        errors.append(f"{matrix_path}: schema_version must be 1")
    presets = matrix.get("presets")
    if not isinstance(presets, dict) or not presets:
        errors.append(f"{matrix_path}: presets must be a non-empty object")
        return errors

    required_preset_keys = (
        "display_name",
        "model_id",
        "container",
        "expected_codebook",
        "tp",
        "tp_wire",
        "kv_cache_dtype",
        "max_model_len",
        "serve_yaml",
        "bb_config",
    )
    for pid, p in presets.items():
        if not isinstance(p, dict):
            errors.append(f"{matrix_path}: preset {pid!r} must be an object")
            continue
        for key in required_preset_keys:
            if key not in p:
                errors.append(f"{matrix_path}: preset {pid!r} missing required key {key!r}")
        sy = tmpl_dir / str(p.get("serve_yaml", ""))
        if not sy.is_file():
            errors.append(f"{matrix_path}: preset {pid!r} references missing serve_yaml {sy}")
        bc = tmpl_dir / str(p.get("bb_config", ""))
        if not bc.is_file():
            errors.append(f"{matrix_path}: preset {pid!r} references missing bb_config {bc}")

    for jp in sorted(tmpl_dir.glob("*.json")):
        try:
            json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{jp}: invalid JSON: {exc}")

    releases_dir = bench_dir / "releases"
    if releases_dir.is_dir():
        for sp in sorted(releases_dir.glob("*/*/summary.json")):
            try:
                s = json.loads(sp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"{sp}: invalid JSON: {exc}")
                continue
            for key in (
                "schema_version",
                "release",
                "preset",
                "container",
                "single_stream",
                "concurrency",
                "prefill",
                "total_errors",
            ):
                if key not in s:
                    errors.append(f"{sp}: missing required key {key!r}")
            for req_file in ("report.md", "serve.yaml", "bb-config.json"):
                if not (sp.parent / req_file).is_file():
                    errors.append(f"{sp.parent}: missing companion file {req_file}")

    return errors


def _run_docker_rad_info(image: str, plugins_dir: Path, rad_path: Path) -> str:
    cmd = [
        "docker", "run", "--rm", "--entrypoint", "rad-info",
        "-v", f"{plugins_dir}:/plugins:ro",
        "-v", f"{rad_path.parent}:/models:ro",
        "-e", "RADIANCE_HOME=/plugins:/opt/radiance/share/radiance",
        image, "-v", f"/models/{rad_path.name}",
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return res.stdout


def cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    matrix = load_matrix(root)
    presets = matrix["presets"]
    if args.all_mandatory:
        selected = [k for k, v in presets.items() if v.get("mandatory")]
    else:
        selected = list(args.preset or [])
    if not selected:
        print("ERROR: pass --preset <id> or --all-mandatory", file=sys.stderr)
        return 2

    plugins_dir = Path(args.plugins).resolve()
    models_dir = Path(args.models_dir).resolve()
    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    render_devs = [d.strip() for d in args.render_devices.split(",") if d.strip()]

    for preset_id in selected:
        if preset_id not in presets:
            print(f"ERROR: unknown preset {preset_id!r}", file=sys.stderr)
            return 2
        preset = presets[preset_id]
        rad_path = models_dir / preset["container"]
        rad_info_txt = None
        if not args.skip_codebook_check and preset["expected_codebook"] in ("cub", "mad"):
            rad_info_txt = _run_docker_rad_info(args.image, plugins_dir, rad_path)
        meta = verify_container(
            rad_path,
            preset,
            verify_sha=not args.skip_sha256,
            rad_info_text=rad_info_txt,
        )

        run_dir = work_root / args.release / preset_id
        run_dir.mkdir(parents=True, exist_ok=True)
        serve_tmpl = (root / "benchmarks" / "templates" / preset["serve_yaml"]).read_text(
            encoding="utf-8"
        )
        serve_cfg = re.sub(r"port:\s*\d+", f"port: {args.port}", serve_tmpl, count=1)
        (run_dir / "serve.yaml").write_text(serve_cfg, encoding="utf-8")
        bb_tmpl_path = root / "benchmarks" / "templates" / preset["bb_config"]
        shutil.copy2(bb_tmpl_path, run_dir / "bb-config.json")

        tp = int(preset["tp"])
        chosen_devs = render_devs[:tp]
        if len(chosen_devs) < tp:
            print(
                f"ERROR: preset {preset_id} needs tp={tp} render devices, got {render_devs}",
                file=sys.stderr,
            )
            return 2

        cname = f"ktq-bb-{preset_id}-{os.getpid()}"
        rocr_vis = ",".join(str(i) for i in range(tp))
        docker_cmd = [
            "docker", "run", "-d", "--name", cname, "--network", "host",
            "--device=/dev/kfd",
            *[f"--device=/dev/dri/{d}" for d in chosen_devs],
            "--group-add", str(args.kfd_gid),
            "--group-add", str(args.video_gid),
            "--ipc=host", "--shm-size=8g",
            "--security-opt", "seccomp=unconfined",
            "--ulimit", "memlock=-1:-1",
            "-e", f"ROCR_VISIBLE_DEVICES={rocr_vis}",
            "-e", "RADIANCE_HOME=/home_oot:/opt/radiance/share/radiance",
            "-v", f"{plugins_dir}:/home_oot:ro",
            "-v", f"{models_dir}:/models:ro",
            "-v", f"{run_dir}:/cfg:ro",
            args.image, "--config", "/cfg/serve.yaml",
        ]
        if args.dry_run:
            print("DRY-RUN:", " ".join(docker_cmd))
            continue

        subprocess.run(["docker", "rm", "-f", cname], check=False, capture_output=True)
        subprocess.run(docker_cmd, check=True)
        try:
            health_url = f"http://127.0.0.1:{args.port}/health"
            ready = False
            for _ in range(180):
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except OSError:
                    pass
                time.sleep(1)
            if not ready:
                raise RuntimeError(f"server {cname} did not become healthy within 180s")

            bb_cmd = [
                args.betterbench_bin, "run", "--no-update-check",
                "--endpoint", f"http://127.0.0.1:{args.port}/v1",
                "--model", preset["model_id"],
                "--config", str(run_dir / "bb-config.json"),
                "--name", f"{args.release}-{preset_id}",
                "--out", str(run_dir / "results.json"),
                "--html-out", str(run_dir / "report.html"),
            ]
            env = dict(os.environ)
            env["BETTERBENCH_NO_UPDATE_CHECK"] = "1"
            with (run_dir / "betterbench.log").open("w", encoding="utf-8") as logf:
                subprocess.run(bb_cmd, check=True, stdout=logf, stderr=subprocess.STDOUT, env=env)
        finally:
            logs = subprocess.run(
                ["docker", "logs", cname], check=False, capture_output=True, text=True
            )
            (run_dir / "server.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
            subprocess.run(["docker", "stop", "-t", "10", cname], check=False, capture_output=True)
            subprocess.run(["docker", "rm", "-f", cname], check=False, capture_output=True)

        out_dir = ingest_run(
            root=root,
            release=args.release,
            preset_id=preset_id,
            input_dir=run_dir,
            radiance_image=args.image,
            git_sha=args.git_sha,
            codebook_override=meta["codebook"],
            container_sha256=meta["sha256"],
        )
        print(f"INGESTED: {out_dir.relative_to(root)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standardized BetterBench release harness.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="Repository root path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List standardized benchmark presets")
    sub.add_parser("check", help="Validate benchmark templates, manifests, and release summaries")
    sub.add_parser("index", help="Regenerate benchmarks/releases/INDEX.md")

    p_ing = sub.add_parser("ingest", help="Scrub and ingest an existing BetterBench output dir")
    p_ing.add_argument("--release", required=True, help="Release tag (e.g. ktq-2.14.0-r0.7.18)")
    p_ing.add_argument("--preset", required=True, help="Preset ID from matrix.json")
    p_ing.add_argument("--input-dir", required=True, help="Directory with betterbench.log")
    p_ing.add_argument("--radiance-image", default="stilldeadcode/radiance:2.14.0")
    p_ing.add_argument("--git-sha", default="")
    p_ing.add_argument("--date", default=None)
    p_ing.add_argument("--codebook", default=None)
    p_ing.add_argument("--container-sha256", default="")

    p_run = sub.add_parser("run", help="Run standardized BetterBench preset(s) and ingest")
    p_run.add_argument("--release", required=True)
    p_run.add_argument("--image", default="stilldeadcode/radiance:2.14.0")
    p_run.add_argument("--plugins", required=True)
    p_run.add_argument("--models-dir", required=True)
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--preset", action="append", help="Preset ID (repeatable)")
    p_run.add_argument("--all-mandatory", action="store_true")
    p_run.add_argument("--render-devices", default="renderD130,renderD131")
    p_run.add_argument("--port", type=int, default=8098)
    p_run.add_argument("--kfd-gid", type=int, default=992)
    p_run.add_argument("--video-gid", type=int, default=44)
    p_run.add_argument("--betterbench-bin", default="betterbench")
    p_run.add_argument("--git-sha", default="")
    p_run.add_argument("--skip-sha256", action="store_true")
    p_run.add_argument("--skip-codebook-check", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()

    if args.cmd == "list":
        matrix = load_matrix(root)
        for pid, p in matrix["presets"].items():
            tag = "mandatory" if p.get("mandatory") else "optional"
            print(
                f"{pid:32s} [{tag:9s}] tp={p['tp']} cb={p['expected_codebook']:9s} "
                f"container={p['container']}"
            )
        return 0

    if args.cmd == "check":
        errs = validate_benchmarks_tree(root)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        matrix = load_matrix(root)
        print(f"BENCHMARKS CHECK OK: {len(matrix['presets'])} preset(s).")
        return 0

    if args.cmd == "index":
        matrix = load_matrix(root)
        rel_dir = root / "benchmarks" / "releases"
        rel_dir.mkdir(parents=True, exist_ok=True)
        out = rel_dir / "INDEX.md"
        out.write_text(render_index_md(rel_dir, matrix), encoding="utf-8")
        print(f"Wrote {out.relative_to(root)}")
        return 0

    if args.cmd == "ingest":
        out_dir = ingest_run(
            root=root,
            release=args.release,
            preset_id=args.preset,
            input_dir=Path(args.input_dir).resolve(),
            radiance_image=args.radiance_image,
            git_sha=args.git_sha,
            date_str=args.date,
            codebook_override=args.codebook,
            container_sha256=args.container_sha256,
        )
        print(f"INGESTED: {out_dir.relative_to(root)}")
        return 0

    if args.cmd == "run":
        return cmd_run(args)

    return 2


if __name__ == "__main__":
    sys.exit(main())
