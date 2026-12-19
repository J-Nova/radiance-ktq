#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Run parallel RDNA 4 (gfx1201) binary ISA audits for OOT kernel plugins.

Extracts embedded EM_AMDGPU (e_machine == 224) ELF code objects from built
.so, .hip.o, and .o binaries. Deduplicates identical code objects by SHA-256
and audits every kernel and function in parallel with optional result caching.

When the radisa package exposes its in-process check_kernel API on a
fork-capable host, kernels fan out across one shared multiprocessing pool so a
single large translation unit saturates all worker cores. Otherwise the tool
falls back to parallel `python3 -m radisa check` subprocesses.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import spill_audit_oot  # noqa: E402

RADISA_FINGERPRINT_FILES = (
    "check.py",
    "rules.py",
    "waits.py",
    "hazards.py",
    "liveness.py",
    "memorder.py",
    "sgpr.py",
    "vopd.py",
    "decode.py",
    "binary.py",
    "suppress.py",
)

CACHE_SCHEMA = "radisa-audit-oot-cache-v1"

# Read-only fork-inherited state for in-process kernel-level multiprocessing.
_FORK_CHECK_MOD = None
_FORK_TABLE = None


def default_jobs() -> int:
    cpus = os.cpu_count() or 4
    return max(1, min(cpus, 16))


def default_tmp_base() -> str | None:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(str(shm), os.W_OK | os.X_OK):
        return str(shm)
    return None


def collect_targets(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for pat in ("*.so", "*.hip.o", "*.o"):
                found.extend(sorted(p.rglob(pat)))
    return sorted(set(found))


def compute_tool_fingerprint(
    radisa_dir: Path | None,
    strict: bool,
    no_liveness: bool,
    isa_table: str,
    target: str = "gfx1201",
) -> str:
    h = hashlib.sha256()
    h.update(
        f"schema={CACHE_SCHEMA}\ntarget={target}\nstrict={int(strict)}\nno_liveness={int(no_liveness)}\n".encode(
            "ascii"
        )
    )
    if isa_table:
        tp = Path(isa_table)
        if tp.is_file():
            h.update(b"isa_table=")
            h.update(hashlib.sha256(tp.read_bytes()).digest())
        else:
            h.update(f"isa_table_path={isa_table}\n".encode("utf-8"))
    if radisa_dir is not None:
        pkg_dir = radisa_dir / "radisa" if (radisa_dir / "radisa").is_dir() else radisa_dir
        for fname in RADISA_FINGERPRINT_FILES:
            fp = pkg_dir / fname
            if fp.is_file():
                h.update(fname.encode("ascii"))
                h.update(hashlib.sha256(fp.read_bytes()).digest())
    return h.hexdigest()[:16]


def resolve_radisa_env(radisa_dir: str | None) -> tuple[dict[str, str], Path | None]:
    env = os.environ.copy()
    chosen: Path | None = None
    if radisa_dir:
        chosen = Path(radisa_dir).resolve()
    elif os.environ.get("RADISA_DIR"):
        chosen = Path(os.environ["RADISA_DIR"]).resolve()
    if chosen is not None:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{chosen}{os.pathsep}{prev}" if prev else str(chosen)
    return env, chosen


def parse_radisa_json_output(raw_stdout: str) -> dict:
    text = raw_stdout.strip()
    if not text:
        raise ValueError("empty JSON output from radisa check")
    parsed = json.loads(text)
    if isinstance(parsed, list):
        if len(parsed) != 1 or not isinstance(parsed[0], dict):
            raise ValueError(f"expected single report object in JSON list, got {len(parsed)} entries")
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"unexpected JSON root type: {type(parsed).__name__}")


def summarize_report(report: dict, sha256_hex: str, size_bytes: int, exit_code: int) -> dict:
    kernels = report.get("kernels") or []
    counts = dict(report.get("counts") or {})
    op_model = report.get("operand_model") or {}
    known = int(op_model.get("known", 0))
    unknown = int(op_model.get("unknown", 0))

    n_kernels = 0
    n_functions = 0
    findings: list[dict] = []

    for f in report.get("findings") or []:
        if isinstance(f, dict):
            findings.append({
                "kernel": f.get("kernel") or "",
                "rule": f.get("rule") or "",
                "severity": f.get("severity") or "",
                "pc": f.get("pc"),
                "message": f.get("message") or "",
            })

    for k in kernels:
        if not isinstance(k, dict):
            continue
        kind = str(k.get("kind") or "")
        if kind == "function" or k.get("is_function") or k.get("callee"):
            n_functions += 1
        else:
            n_kernels += 1
        kname = str(k.get("name") or "")
        for f in k.get("findings") or []:
            if isinstance(f, dict):
                findings.append({
                    "kernel": kname,
                    "rule": f.get("rule") or "",
                    "severity": f.get("severity") or "",
                    "pc": f.get("pc"),
                    "message": f.get("message") or "",
                })

    status = str(report.get("status") or ("PASS" if exit_code == 0 else "FAIL"))
    rep_rc = report.get("exit_code")
    eff_rc = int(rep_rc) if isinstance(rep_rc, int) else int(exit_code)
    return {
        "schema": CACHE_SCHEMA,
        "sha256": sha256_hex,
        "size_bytes": size_bytes,
        "status": status,
        "exit_code": eff_rc,
        "kernels": n_kernels,
        "functions": n_functions,
        "instructions_known": known,
        "instructions_unknown": unknown,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "findings": findings,
    }


def _cache_path(cache_dir: Path, tool_fp: str, obj_sha: str) -> Path:
    return cache_dir / tool_fp / obj_sha[:2] / f"{obj_sha}.json"


def _load_cache(cache_dir: Path | None, tool_fp: str, obj_sha: str) -> dict | None:
    if cache_dir is None:
        return None
    cp = _cache_path(cache_dir, tool_fp, obj_sha)
    if not cp.is_file():
        return None
    try:
        data = json.loads(cp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != CACHE_SCHEMA or data.get("sha256") != obj_sha:
        return None
    return data


def _save_cache(cache_dir: Path | None, tool_fp: str, obj_sha: str, summary: dict) -> None:
    if cache_dir is None:
        return
    cp = _cache_path(cache_dir, tool_fp, obj_sha)
    try:
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, cp)
    except OSError:
        pass


EF_AMDGPU_MACH_MASK = 0xFF
EF_AMDGPU_MACH_GFX1200 = 0x48
EF_AMDGPU_MACH_GFX1201 = 0x4E
EF_AMDGPU_MACH_BY_TARGET = {
    "gfx1200": EF_AMDGPU_MACH_GFX1200,
    "gfx1201": EF_AMDGPU_MACH_GFX1201,
}


def extract_target_elfs(bpath: Path, raw: bytes, check_mod, target: str) -> list[bytes]:
    """Extract embedded AMDGPU ELF code objects matching target (default: gfx1201)."""
    if check_mod is not None and hasattr(check_mod, "extract_code_objects"):
        try:
            objs, _ = check_mod.extract_code_objects(raw, str(bpath))
            matched = [o["data"] for o in objs if o.get("target") == target]
            if matched:
                return matched
        except Exception:  # noqa: BLE001
            pass

    elfs = spill_audit_oot.extract_amdgpu_elfs(raw)
    want_mach = EF_AMDGPU_MACH_BY_TARGET.get(target)
    if want_mach is not None and elfs:
        matched_elfs = [
            e for e in elfs
            if len(e) >= 52 and (int.from_bytes(e[48:52], "little") & EF_AMDGPU_MACH_MASK) == want_mach
        ]
        if matched_elfs:
            return matched_elfs
    return elfs


def _try_load_inprocess_radisa(radisa_root: Path | None):
    """Return radisa.check module if it supports kernel-level in-process execution, else None."""
    if "fork" not in multiprocessing.get_all_start_methods():
        return None
    if radisa_root is not None:
        rs = str(radisa_root)
        if rs not in sys.path:
            sys.path.insert(0, rs)
    try:
        mod = importlib.import_module("radisa.check")
    except Exception:  # noqa: BLE001
        return None
    required = (
        "ELF",
        "FormatError",
        "functions",
        "isadb",
        "select_backend",
        "decode_object",
        "check_kernel",
        "_noreturn_calls",
        "finalize",
        "REPORT_FILTERS",
        "pass_options",
        "NOT_CHECKED",
    )
    if not all(hasattr(mod, attr) for attr in required):
        return None
    return mod


def _fork_worker_check_kernel(task: tuple[str, int, dict, dict, dict, str]) -> tuple[str, int, dict]:
    obj_sha, idx, k_meta, decoded_k, options, label = task
    r = _FORK_CHECK_MOD.check_kernel(k_meta, decoded_k, _FORK_TABLE, None, options)
    r["object"] = label
    return obj_sha, idx, r


def _run_inprocess_parallel(
    check_mod,
    uncached_elfs: dict[str, bytes],
    work_dir: Path,
    *,
    jobs: int,
    strict: bool,
    no_liveness: bool,
    timeout: int,
    isa_table: str,
    llvm_library: str,
    objdump: str,
) -> dict[str, dict]:
    global _FORK_CHECK_MOD, _FORK_TABLE

    table = check_mod.isadb.load(isa_table or None)
    backend = check_mod.select_backend(llvm_library or None, objdump or None)
    radisa_args = SimpleNamespace(
        input="",
        strict=strict,
        no_liveness=no_liveness,
        liveness_entry=None,
        pass_options=None,
        config=None,
        no_config=True,
        enable=None,
        disable=None,
        severity=None,
        baseline=None,
    )
    base_options = check_mod.pass_options(radisa_args)

    def _prepare_object(item: tuple[str, bytes]):
        sha, data = item
        label = f"co_{sha[:16]}.o"
        try:
            elf = check_mod.ELF(data)
            missing: list[str] = []
            ks, fs, issues = check_mod.functions.object_inventory(elf, None, missing)
            notes = [
                {"rule": "OBJECT_EVIDENCE", "severity": "incomplete", "message": m, "pc": None}
                for m in issues
            ]
            if not ks:
                notes.append({
                    "rule": "OBJECT_EVIDENCE",
                    "severity": "info",
                    "pc": None,
                    "message": f"the code object declares no kernel; its {len(fs)} function(s) are checked as called functions",
                })
            obj_options = {
                **base_options,
                "_callees": tuple(f["name"] for f in fs),
                "_functions": tuple(f["name"] for f in fs),
                "_unchecked": tuple(missing),
            }
            all_ks = ks + fs
            usable = [k for k in all_ks if "code_hex" in k]
            obj_work = work_dir / f"obj_{sha[:16]}"
            obj_work.mkdir(parents=True, exist_ok=True)
            co_path = obj_work / "object.co"
            co_path.write_bytes(data)
            decoded = check_mod.decode_object(co_path, usable, backend, timeout) if usable else {}
            return sha, {"ok": True, "elf": elf, "ks": all_ks, "decoded": decoded, "notes": notes, "options": obj_options, "label": label, "size": len(data)}
        except check_mod.FormatError as ex:
            if "amdhsa.kernels" in str(ex):
                notes = [{
                    "rule": "NO_KERNELS",
                    "severity": "info",
                    "pc": None,
                    "message": "this translation unit emits no gfx1201 kernel",
                }]
            else:
                notes = [{"rule": "CHECK_FAILED", "severity": "incomplete", "pc": None, "message": str(ex)}]
            return sha, {"ok": False, "notes": notes, "label": label, "size": len(data)}
        except (OSError, subprocess.SubprocessError) as ex:
            notes = [{"rule": "CHECK_FAILED", "severity": "incomplete", "pc": None, "message": str(ex)}]
            return sha, {"ok": False, "notes": notes, "label": label, "size": len(data)}

    prepared: dict[str, dict] = {}
    dec_workers = min(jobs, len(uncached_elfs))
    with ThreadPoolExecutor(max_workers=dec_workers) as pool:
        for sha, info in pool.map(_prepare_object, uncached_elfs.items()):
            prepared[sha] = info

    kernel_tasks: list[tuple[int, tuple[str, int, dict, dict, dict, str]]] = []
    results_per_obj: dict[str, list[dict | None]] = {}
    for sha, info in prepared.items():
        if not info["ok"]:
            continue
        ks = info["ks"]
        decoded = info["decoded"]
        results_per_obj[sha] = [None] * len(ks)
        for idx, k_meta in enumerate(ks):
            d = decoded.get(k_meta["symbol"], {"instructions": [], "issues": [], "decoded_bytes": 0})
            weight = len(d.get("instructions") or [])
            kernel_tasks.append((weight, (sha, idx, k_meta, d, info["options"], info["label"])))

    # LPT scheduling: dispatch largest kernels first to minimize tail stragglers.
    kernel_tasks.sort(key=lambda item: item[0], reverse=True)
    ordered_tasks = [t for _, t in kernel_tasks]

    if ordered_tasks:
        _FORK_CHECK_MOD = check_mod
        _FORK_TABLE = table
        try:
            ctx = multiprocessing.get_context("fork")
            n_proc = min(jobs, len(ordered_tasks))
            if n_proc <= 1:
                for task in ordered_tasks:
                    sha, idx, r = _fork_worker_check_kernel(task)
                    results_per_obj[sha][idx] = r
            else:
                with ctx.Pool(processes=n_proc) as pool:
                    for sha, idx, r in pool.imap_unordered(_fork_worker_check_kernel, ordered_tasks, chunksize=1):
                        results_per_obj[sha][idx] = r
        finally:
            _FORK_CHECK_MOD = None
            _FORK_TABLE = None

    summaries: dict[str, dict] = {}
    for sha, info in prepared.items():
        if info["ok"]:
            ks = info["ks"]
            decoded = info["decoded"]
            res_list = [r for r in results_per_obj[sha] if r is not None]
            units = [
                (
                    ks[i],
                    decoded.get(ks[i]["symbol"], {"instructions": [], "issues": [], "decoded_bytes": 0}),
                    results_per_obj[sha][i],
                    None,
                )
                for i in range(len(ks))
            ]
            check_mod._noreturn_calls(info["elf"], units)
            kernels_out = res_list
        else:
            kernels_out = []

        report = {
            "schema": "radisa-check-v1",
            "input": info["label"],
            "status": None,
            "exit_code": None,
            "isa_table": table["source"],
            "decoder": backend,
            "counts": {},
            "operand_model": {"known": 0, "unknown": 0},
            "findings": list(info["notes"]),
            "kernels": kernels_out,
            "incremental": None,
            "not_checked": list(check_mod.NOT_CHECKED),
        }
        radisa_args.input = info["label"]
        for fn in check_mod.REPORT_FILTERS:
            fn(report, radisa_args)
        check_mod.finalize(report, strict)
        summaries[sha] = summarize_report(report, sha, info["size"], int(report["exit_code"]))

    return summaries


def check_elf_object_subprocess(
    obj_sha: str,
    elf_bytes: bytes,
    work_dir: Path,
    env: dict[str, str],
    *,
    strict: bool,
    no_liveness: bool,
    timeout: int,
    isa_table: str,
    llvm_library: str,
    objdump: str,
) -> dict:
    elf_path = work_dir / f"co_{obj_sha[:16]}.o"
    elf_path.write_bytes(elf_bytes)

    cmd = [sys.executable, "-B", "-m", "radisa", "check", str(elf_path), "--format", "json"]
    if strict:
        cmd.append("--strict")
    if no_liveness:
        cmd.append("--no-liveness")
    if timeout > 0:
        cmd.extend(["--timeout", str(timeout)])
    if isa_table:
        cmd.extend(["--isa-table", isa_table])
    if llvm_library:
        cmd.extend(["--llvm-library", llvm_library])
    if objdump:
        cmd.extend(["--objdump", objdump])

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout + 30 if timeout > 0 else None,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "schema": CACHE_SCHEMA,
            "sha256": obj_sha,
            "size_bytes": len(elf_bytes),
            "status": "INCOMPLETE",
            "exit_code": 3,
            "kernels": 0,
            "functions": 0,
            "instructions_known": 0,
            "instructions_unknown": 0,
            "counts": {"incomplete": 1},
            "findings": [{
                "kernel": "",
                "rule": "TIMEOUT",
                "severity": "incomplete",
                "pc": None,
                "message": f"radisa check timed out after {exc.timeout}s",
            }],
        }

    try:
        report = parse_radisa_json_output(proc.stdout)
        return summarize_report(report, obj_sha, len(elf_bytes), proc.returncode)
    except ValueError as exc:
        err_msg = (proc.stderr or proc.stdout or str(exc)).strip().splitlines()
        short_err = err_msg[-1] if err_msg else str(exc)
        return {
            "schema": CACHE_SCHEMA,
            "sha256": obj_sha,
            "size_bytes": len(elf_bytes),
            "status": "INCOMPLETE",
            "exit_code": proc.returncode if proc.returncode != 0 else 3,
            "kernels": 0,
            "functions": 0,
            "instructions_known": 0,
            "instructions_unknown": 0,
            "counts": {"incomplete": 1},
            "findings": [{
                "kernel": "",
                "rule": "PARSE_FAILED",
                "severity": "incomplete",
                "pc": None,
                "message": f"failed to parse radisa JSON (rc={proc.returncode}): {short_err}",
            }],
        }


def _failing_severities(strict: bool) -> set[str]:
    return {"error", "incomplete", "warning", "review"} if strict else {"error", "incomplete"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Parallel RDNA 4 (gfx1201) radisa ISA auditor for built OOT .so / .o binaries."
    )
    ap.add_argument("targets", nargs="*", help="Binary files (.so/.hip.o/.o) or directories to scan")
    ap.add_argument("--radisa-dir", default="", help="Path to rdna4-isa-suite checkout containing radisa/")
    ap.add_argument("--target", default="gfx1201", help="Target AMDGPU offload architecture to audit (default: gfx1201)")
    ap.add_argument("-j", "--jobs", type=int, default=default_jobs(), help="Parallel worker processes (default: min(nproc, 16))")
    ap.add_argument("--cache-dir", default="", help="Optional content-addressed JSON cache directory")
    ap.add_argument("--no-cache", action="store_true", help="Disable cache reads and writes even if --cache-dir is set")
    ap.add_argument("--subprocess", action="store_true", help="Force subprocess per-object mode instead of kernel-level pool")
    ap.add_argument("--strict", dest="strict", action="store_true", default=True, help="Fail on warnings and review findings (default)")
    ap.add_argument("--no-strict", dest="strict", action="store_false", help="Only fail on errors and incomplete checks")
    ap.add_argument("--no-liveness", action="store_true", help="Forward --no-liveness to radisa check")
    ap.add_argument("--timeout", type=int, default=600, help="Per-object timeout in seconds (default: 600)")
    ap.add_argument("--isa-table", default="", help="Optional custom radisa ISA table path")
    ap.add_argument("--llvm-library", default="", help="Optional LLVM shared library path for radisa")
    ap.add_argument("--objdump", default="", help="Optional llvm-objdump path for radisa")
    ap.add_argument("--tmp-dir", default="", help="Base temp directory for unpacked ELFs (default: /dev/shm if writable)")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON summary report")
    ap.add_argument("--dry-run", action="store_true", help="Print planned settings and exit 0")
    args = ap.parse_args(argv)

    if args.jobs < 1:
        print("ERROR: --jobs must be >= 1", file=sys.stderr)
        return 2
    if args.timeout < 0:
        print("ERROR: --timeout must be >= 0", file=sys.stderr)
        return 2

    env, radisa_root = resolve_radisa_env(args.radisa_dir or None)
    cache_dir = None if (args.no_cache or not args.cache_dir) else Path(args.cache_dir).resolve()
    tmp_base = args.tmp_dir or default_tmp_base()

    if args.dry_run:
        bins = collect_targets(args.targets) if args.targets else []
        print(f"[dry-run] jobs={args.jobs} strict={args.strict} no_liveness={args.no_liveness}")
        print(f"[dry-run] radisa_dir={radisa_root or 'auto'} cache_dir={cache_dir or 'disabled'}")
        print(f"[dry-run] tmp_base={tmp_base or tempfile.gettempdir()} targets={len(bins)}")
        return 0

    if not args.targets:
        print("ERROR: provide at least one target file or directory (or use --dry-run)", file=sys.stderr)
        return 2

    check_mod = None if args.subprocess else _try_load_inprocess_radisa(radisa_root)
    if check_mod is None:
        probe = subprocess.run(
            [sys.executable, "-B", "-c", "import radisa.check"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            print(
                "ERROR: cannot import radisa.check (pass --radisa-dir /path/to/rdna4-isa-suite or set RADISA_DIR)",
                file=sys.stderr,
            )
            return 2

    bins = collect_targets(args.targets)
    if not bins:
        print("ERROR: no .so, .hip.o, or .o files found in targets", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    unique_elfs: dict[str, bytes] = {}
    binary_objects: list[tuple[Path, list[str]]] = []

    for bpath in bins:
        raw = bpath.read_bytes()
        elfs = extract_target_elfs(bpath, raw, check_mod, args.target)
        shas: list[str] = []
        for elf in elfs:
            digest = hashlib.sha256(elf).hexdigest()
            shas.append(digest)
            if digest not in unique_elfs:
                unique_elfs[digest] = elf
        if shas:
            binary_objects.append((bpath, shas))

    if not unique_elfs:
        print(f"ERROR: zero embedded EM_AMDGPU ELF code objects found across {len(bins)} binary(ies)", file=sys.stderr)
        return 2

    tool_fp = compute_tool_fingerprint(
        radisa_root, args.strict, args.no_liveness, args.isa_table, target=args.target
    )
    results_by_sha: dict[str, dict] = {}
    uncached_elfs: dict[str, bytes] = {}
    cached_hits = 0

    for sha, elf_bytes in unique_elfs.items():
        cached = _load_cache(cache_dir, tool_fp, sha)
        if cached is not None:
            results_by_sha[sha] = cached
            cached_hits += 1
        else:
            uncached_elfs[sha] = elf_bytes

    exec_mode = "cached"
    if uncached_elfs:
        with tempfile.TemporaryDirectory(prefix="radisa-oot-", dir=tmp_base) as td:
            work_dir = Path(td)
            if check_mod is not None:
                exec_mode = "kernel-pool"
                fresh = _run_inprocess_parallel(
                    check_mod,
                    uncached_elfs,
                    work_dir,
                    jobs=args.jobs,
                    strict=args.strict,
                    no_liveness=args.no_liveness,
                    timeout=args.timeout,
                    isa_table=args.isa_table,
                    llvm_library=args.llvm_library,
                    objdump=args.objdump,
                )
                for sha, summary in fresh.items():
                    results_by_sha[sha] = summary
                    if summary["status"] in ("PASS", "NO_KERNELS", "FAIL"):
                        _save_cache(cache_dir, tool_fp, sha, summary)
            else:
                exec_mode = "subprocess-pool"
                max_workers = min(args.jobs, len(uncached_elfs))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = {
                        pool.submit(
                            check_elf_object_subprocess,
                            sha,
                            elf_bytes,
                            work_dir,
                            env,
                            strict=args.strict,
                            no_liveness=args.no_liveness,
                            timeout=args.timeout,
                            isa_table=args.isa_table,
                            llvm_library=args.llvm_library,
                            objdump=args.objdump,
                        ): sha
                        for sha, elf_bytes in sorted(uncached_elfs.items(), key=lambda kv: len(kv[1]), reverse=True)
                    }
                    for fut in as_completed(futs):
                        sha = futs[fut]
                        summary = fut.result()
                        results_by_sha[sha] = summary
                        if summary["status"] in ("PASS", "NO_KERNELS", "FAIL"):
                            _save_cache(cache_dir, tool_fp, sha, summary)

    elapsed = time.monotonic() - t0
    fail_sevs = _failing_severities(args.strict)

    per_binary: list[dict] = []
    overall_failed = False
    for bpath, shas in binary_objects:
        b_kernels = 0
        b_funcs = 0
        b_known = 0
        b_unknown = 0
        b_counts: dict[str, int] = {}
        b_findings: list[dict] = []
        b_ok = True
        for sha in shas:
            res = results_by_sha[sha]
            b_kernels += res["kernels"]
            b_funcs += res["functions"]
            b_known += res["instructions_known"]
            b_unknown += res["instructions_unknown"]
            for sev, cnt in res["counts"].items():
                b_counts[sev] = b_counts.get(sev, 0) + cnt
            if res["exit_code"] != 0 or res["status"] not in ("PASS", "NO_KERNELS"):
                b_ok = False
            for f in res["findings"]:
                if f.get("severity") in fail_sevs:
                    b_ok = False
                    b_findings.append(f)
        if not b_ok:
            overall_failed = True
        status_str = "PASS" if b_ok else "FAIL"
        errs = b_counts.get("error", 0)
        warns = b_counts.get("warning", 0) + b_counts.get("review", 0)
        inc = b_counts.get("incomplete", 0)
        print(
            f"RADISA {status_str} {bpath.name}: objects={len(shas)}, kernels={b_kernels}, "
            f"functions={b_funcs}, instr={b_known}/{b_known + b_unknown}, "
            f"errors={errs}, warnings={warns}, incomplete={inc}"
        )
        for f in b_findings:
            pc_part = f" @ {f['pc']}" if f.get("pc") is not None else ""
            k_part = f"{f['kernel']}: " if f.get("kernel") else ""
            print(f"  [{f['severity'].upper()}] {f['rule']}: {k_part}{f['message']}{pc_part}")
        per_binary.append({
            "binary": str(bpath),
            "status": status_str,
            "objects": len(shas),
            "kernels": b_kernels,
            "functions": b_funcs,
            "instructions_known": b_known,
            "instructions_unknown": b_unknown,
            "counts": b_counts,
            "failing_findings": b_findings,
        })

    tot_kernels = sum(b["kernels"] for b in per_binary)
    tot_funcs = sum(b["functions"] for b in per_binary)
    tot_known = sum(b["instructions_known"] for b in per_binary)
    tot_unknown = sum(b["instructions_unknown"] for b in per_binary)
    tot_counts: dict[str, int] = {}
    for b in per_binary:
        for sev, cnt in b["counts"].items():
            tot_counts[sev] = tot_counts.get(sev, 0) + cnt
    tot_errors = tot_counts.get("error", 0)
    tot_warns = tot_counts.get("warning", 0) + tot_counts.get("review", 0)
    tot_inc = tot_counts.get("incomplete", 0)

    overall_status = "FAIL" if overall_failed else "PASS"
    payload = {
        "status": overall_status,
        "mode": exec_mode,
        "strict": args.strict,
        "jobs": args.jobs,
        "elapsed_sec": round(elapsed, 2),
        "total_binaries": len(per_binary),
        "total_objects": sum(len(shas) for _, shas in binary_objects),
        "unique_objects": len(unique_elfs),
        "cached_hits": cached_hits,
        "total_kernels": tot_kernels,
        "total_functions": tot_funcs,
        "instructions_known": tot_known,
        "instructions_unknown": tot_unknown,
        "counts": tot_counts,
        "binaries": per_binary,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"RADISA SUMMARY ({overall_status}, {exec_mode}): {len(per_binary)} binary(ies), "
        f"{len(unique_elfs)} unique ELF object(s) ({cached_hits} cached), "
        f"{tot_kernels} kernel(s), {tot_funcs} function(s), "
        f"{tot_known}/{tot_known + tot_unknown} instructions decoded, "
        f"errors={tot_errors}, warnings={tot_warns}, incomplete={tot_inc} "
        f"in {elapsed:.2f}s (jobs={args.jobs})"
    )
    return 1 if overall_failed else 0


if __name__ == "__main__":
    sys.exit(main())
