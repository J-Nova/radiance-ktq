#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""spill_audit_oot.py -- AMDHSA register spill, VGPR cap, ttmp7, and waterfall ISA auditor for gfx12 OOT kernels.

Scans embedded EM_AMDGPU (e_machine == 224) ELF code objects inside built .so or .hip.o
files using llvm-readobj --notes, checks for VGPR/SGPR spills, private scratch memory,
optional ceiling on the VGPRs a kernel uses and reserves (--max-vgpr), and optionally checks disassembly for v_cmpx_eq_u64
waterfall loops (--check-waterfall) and gfx12 ttmp7 instructions (--check-ttmp7).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

EM_AMDGPU = 224
ELF_MAGIC = b"\x7fELF"

NOTE_INT_FIELDS = (
    ".private_segment_fixed_size",
    ".vgpr_count",
    ".sgpr_count",
    ".vgpr_spill_count",
    ".sgpr_spill_count",
    ".group_segment_fixed_size",
)


def find_llvm_tool(name: str) -> str | None:
    """Locate an ROCm/LLVM binary (llvm-readobj or llvm-objdump)."""
    candidates = [
        shutil.which(name),
        f"/opt/rocm/llvm/bin/{name}",
    ]
    candidates.extend(sorted(glob.glob(f"/opt/rocm/core-*/lib/llvm/bin/{name}"), reverse=True))
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def parse_amdhsa_notes(notes_text: str) -> dict[str, dict[str, int]]:
    """Parse llvm-readobj --notes YAML-like AMDHSA kernel metadata blocks."""
    kernels: dict[str, dict[str, int]] = {}
    cur_name: str | None = None
    cur_meta: dict[str, int] = {}

    for line in notes_text.splitlines():
        m = re.search(r"\.name:\s+(\S+)", line)
        if m:
            if cur_name and cur_meta:
                kernels[cur_name] = cur_meta
            cur_name = m.group(1)
            cur_meta = {}
            continue
        if cur_name is None:
            continue
        for field in NOTE_INT_FIELDS:
            if field + ":" in line:
                val_str = line.split(":", 1)[1].strip()
                try:
                    cur_meta[field] = int(val_str, 0)
                except ValueError:
                    pass
                break

    if cur_name and cur_meta:
        kernels[cur_name] = cur_meta
    return kernels


def count_waterfall_loops(disasm_text: str) -> dict[str, int]:
    """Count v_cmpx_eq_u64 waterfall instructions per kernel symbol in llvm-objdump output."""
    counts: dict[str, int] = {}
    cur_sym: str | None = None
    for line in disasm_text.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line)
        if m:
            cur_sym = m.group(1)
            continue
        if cur_sym and "v_cmpx_eq_u64" in line:
            counts[cur_sym] = counts.get(cur_sym, 0) + 1
    return counts


TTMP7_RE = re.compile(r"\bttmp7\b")


def count_ttmp7_ops(disasm_text: str) -> dict[str, int]:
    """Count instructions referencing ttmp7 per kernel symbol in llvm-objdump output."""
    counts: dict[str, int] = {}
    cur_sym: str | None = None
    for line in disasm_text.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:", line)
        if m:
            cur_sym = m.group(1)
            continue
        if cur_sym and TTMP7_RE.search(line):
            counts[cur_sym] = counts.get(cur_sym, 0) + 1
    return counts


def is_spilling(meta: dict[str, int]) -> bool:
    """Return True when a kernel has real VGPR or SGPR register spills."""
    return (
        meta.get(".vgpr_spill_count", 0) > 0
        or meta.get(".sgpr_spill_count", 0) > 0
    )


def has_scratch(meta: dict[str, int]) -> bool:
    """Return True when a kernel allocates fixed private scratch memory."""
    return meta.get(".private_segment_fixed_size", 0) > 0


def reserved_vgprs(co: bytes) -> dict[str, int]:
    """Return the VGPRs each kernel of a wave32 gfx12 code object reserves, by kernel name.

    The count is the kernel descriptor's (COMPUTE_PGM_RSRC1 bits 5:0, in blocks of 8), which is
    what the card allocates and what a context save writes. The metadata's .vgpr_count is what the
    code uses, and can be much lower: LLVM pads the reserved count up to the maximum given in
    amdgpu_waves_per_eu (with (6, 6) to more than 216, so that no seventh wave fits).
    """
    shoff = struct.unpack_from("<Q", co, 40)[0]
    shnum = struct.unpack_from("<H", co, 60)[0]
    sections = [struct.unpack_from("<IIQQQQIIQQ", co, shoff + 64 * i) for i in range(shnum)]
    out: dict[str, int] = {}
    for sec in sections:
        if sec[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        strings = sections[sec[6]][4]
        for off in range(sec[4], sec[4] + sec[5], 24):
            name_off, _, _, shndx, value, _ = struct.unpack_from("<IBBHQQ", co, off)
            if not 0 < shndx < shnum:
                continue
            start = strings + name_off
            name = co[start : co.index(b"\0", start)].decode("utf-8", "replace")
            if not name.endswith(".kd"):
                continue
            section = sections[shndx]
            rsrc1 = struct.unpack_from("<I", co, section[4] + value - section[3] + 48)[0]
            out[name[: -len(".kd")]] = ((rsrc1 & 0x3F) + 1) * 8
    return out


def vgpr_need(meta: dict[str, int]) -> int:
    """Return the larger of the VGPRs a kernel uses and the VGPRs it reserves."""
    return max(meta.get(".vgpr_count", 0), meta.get("reserved_vgpr", 0))


def exceeds_vgpr_cap(meta: dict[str, int], max_vgpr: int) -> bool:
    """Return True when max_vgpr > 0 and a kernel uses or reserves more than max_vgpr VGPRs."""
    return max_vgpr > 0 and vgpr_need(meta) > max_vgpr


def extract_amdgpu_elfs(raw: bytes) -> list[bytes]:
    """Extract embedded EM_AMDGPU ELF slices from a host .so or .hip.o fatbin."""
    out: list[bytes] = []
    idx = 0
    n = len(raw)
    while True:
        pos = raw.find(ELF_MAGIC, idx)
        if pos == -1:
            break
        idx = pos + 4
        if pos + 64 > n:
            continue
        e_machine = int.from_bytes(raw[pos + 18 : pos + 20], "little")
        if e_machine != EM_AMDGPU:
            continue
        e_shoff = int.from_bytes(raw[pos + 40 : pos + 48], "little")
        e_shentsize = int.from_bytes(raw[pos + 58 : pos + 60], "little")
        e_shnum = int.from_bytes(raw[pos + 60 : pos + 62], "little")
        end = pos + e_shoff + e_shentsize * e_shnum
        if end <= pos or end > n:
            continue
        out.append(raw[pos:end])
    return out


def collect_binaries(paths: list[str]) -> list[Path]:
    found: list[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_file():
            found.append(p)
        elif p.is_dir():
            for ext in ("*.so", "*.hip.o"):
                found.extend(sorted(p.rglob(ext)))
    return sorted(set(found))


def audit_binary(
    path: Path,
    readobj: str,
    objdump: str | None = None,
    check_waterfall: bool = False,
    max_vgpr: int = 0,
    check_ttmp7: bool = False,
) -> dict:
    raw = path.read_bytes()
    code_objects = extract_amdgpu_elfs(raw)
    kernels: dict[str, dict[str, int]] = {}
    waterfalls: dict[str, int] = {}
    ttmp7_ops: dict[str, int] = {}
    need_disasm = (check_waterfall or check_ttmp7) and bool(objdump)

    if code_objects:
        with tempfile.TemporaryDirectory() as td:
            for idx, co in enumerate(code_objects):
                co_path = os.path.join(td, f"co_{idx}.o")
                with open(co_path, "wb") as fh:
                    fh.write(co)
                notes = subprocess.check_output(
                    [readobj, "--notes", co_path],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                found = parse_amdhsa_notes(notes)
                reserved = reserved_vgprs(co)
                for name, meta in found.items():
                    if name in reserved:
                        meta["reserved_vgpr"] = reserved[name]
                    # One name per target in the file: keep the one that needs more registers.
                    if name not in kernels or vgpr_need(meta) >= vgpr_need(kernels[name]):
                        kernels[name] = meta
                if need_disasm and objdump:
                    dis = subprocess.check_output(
                        [objdump, "-d", co_path],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    if check_waterfall:
                        for sym, cnt in count_waterfall_loops(dis).items():
                            waterfalls[sym] = waterfalls.get(sym, 0) + cnt
                    if check_ttmp7:
                        for sym, cnt in count_ttmp7_ops(dis).items():
                            ttmp7_ops[sym] = ttmp7_ops.get(sym, 0) + cnt

    spilling = {k: v for k, v in kernels.items() if is_spilling(v)}
    scratch = {k: v for k, v in kernels.items() if has_scratch(v)}
    over_vgpr = {k: v for k, v in kernels.items() if exceeds_vgpr_cap(v, max_vgpr)}
    peak_vgpr = max((v.get(".vgpr_count", 0) for v in kernels.values()), default=0)
    peak_reserved = max((v.get("reserved_vgpr", 0) for v in kernels.values()), default=0)
    return {
        "binary": str(path),
        "code_objects": len(code_objects),
        "kernel_count": len(kernels),
        "max_vgpr": peak_vgpr,
        "max_reserved_vgpr": peak_reserved,
        "spilling_count": len(spilling),
        "spilling": spilling,
        "scratch_count": len(scratch),
        "scratch": scratch,
        "over_vgpr_count": len(over_vgpr),
        "over_vgpr": over_vgpr,
        "waterfall_count": len(waterfalls),
        "waterfalls": waterfalls,
        "ttmp7_count": len(ttmp7_ops),
        "ttmp7": ttmp7_ops,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit gfx12 OOT binaries for register spills, VGPR ceilings, ttmp7 ops, and waterfall loops."
    )
    ap.add_argument("targets", nargs="+", help="Binary files (.so/.hip.o) or directories to scan")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any VGPR/SGPR spilling kernel is found")
    ap.add_argument(
        "--check-scratch",
        action="store_true",
        help="Exit 1 if any kernel allocates fixed private scratch memory (.private_segment_fixed_size > 0)",
    )
    ap.add_argument(
        "--max-vgpr",
        type=int,
        default=0,
        help="Exit 1 if any kernel uses or reserves more than N VGPRs (e.g. 192 for gfx1201 CWSR safety)",
    )
    ap.add_argument("--check-waterfall", action="store_true", help="Also scan disassembly for v_cmpx_eq_u64 loops")
    ap.add_argument(
        "--check-ttmp7",
        action="store_true",
        help="Also scan disassembly for ttmp7 instructions (2D/3D launch grids) and exit 1 if any are found",
    )
    ap.add_argument("--json-out", default="", help="Optional path to write JSON audit summary")
    args = ap.parse_args(argv)

    readobj = find_llvm_tool("llvm-readobj")
    if not readobj:
        print("ERROR: llvm-readobj not found (install ROCm LLVM tools)", file=sys.stderr)
        return 2
    need_objdump = args.check_waterfall or args.check_ttmp7
    objdump = find_llvm_tool("llvm-objdump") if need_objdump else None
    if need_objdump and not objdump:
        print("ERROR: llvm-objdump not found for disassembly checks", file=sys.stderr)
        return 2

    bins = collect_binaries(args.targets)
    if not bins:
        print("ERROR: no .so or .hip.o files found in targets", file=sys.stderr)
        return 2

    results = [
        audit_binary(
            b,
            readobj,
            objdump,
            args.check_waterfall,
            max_vgpr=args.max_vgpr,
            check_ttmp7=args.check_ttmp7,
        )
        for b in bins
    ]
    total_kernels = sum(r["kernel_count"] for r in results)
    total_spilling = sum(r["spilling_count"] for r in results)
    total_scratch = sum(r["scratch_count"] for r in results)
    total_over_vgpr = sum(r.get("over_vgpr_count", 0) for r in results)
    total_waterfalls = sum(r["waterfall_count"] for r in results)
    total_ttmp7 = sum(r.get("ttmp7_count", 0) for r in results)

    for r in results:
        if r["code_objects"] == 0:
            continue
        extras: list[str] = []
        if args.max_vgpr > 0:
            extras.append(f"over_vgpr({args.max_vgpr})={r.get('over_vgpr_count', 0)}")
        if args.check_waterfall:
            extras.append(f"waterfalls={r['waterfall_count']}")
        if args.check_ttmp7:
            extras.append(f"ttmp7={r.get('ttmp7_count', 0)}")
        extra_str = (", " + ", ".join(extras)) if extras else ""
        print(
            f"SPILL AUDIT {os.path.basename(r['binary'])}: "
            f"objects={r['code_objects']}, kernels={r['kernel_count']}, "
            f"spilling={r['spilling_count']}, scratch={r['scratch_count']}{extra_str}"
        )
        for k, meta in sorted(r["spilling"].items()):
            print(
                f"  SPILL: {k} private={meta.get('.private_segment_fixed_size', 0)} "
                f"vgpr_spill={meta.get('.vgpr_spill_count', 0)} "
                f"sgpr_spill={meta.get('.sgpr_spill_count', 0)}"
            )
        if args.check_scratch:
            for k, meta in sorted(r["scratch"].items()):
                if k in r["spilling"]:
                    continue
                print(
                    f"  SCRATCH: {k} private={meta.get('.private_segment_fixed_size', 0)} "
                    f"vgpr_spill={meta.get('.vgpr_spill_count', 0)} "
                    f"sgpr_spill={meta.get('.sgpr_spill_count', 0)}"
                )
        if args.max_vgpr > 0:
            for k, meta in sorted(r.get("over_vgpr", {}).items()):
                print(
                    f"  OVER_VGPR: {k} vgpr={meta.get('.vgpr_count', 0)} "
                    f"limit={args.max_vgpr} reserved={meta.get('reserved_vgpr', 0)}"
                )
        if args.check_waterfall:
            for sym, cnt in sorted(r["waterfalls"].items()):
                print(f"  WATERFALL: {sym} loops={cnt}")
        if args.check_ttmp7:
            for sym, cnt in sorted(r.get("ttmp7", {}).items()):
                print(f"  TTMP7: {sym} ops={cnt}")

    summary = {
        "total_binaries": len(results),
        "total_kernels": total_kernels,
        "total_spilling": total_spilling,
        "total_scratch": total_scratch,
        "total_over_vgpr": total_over_vgpr,
        "total_waterfalls": total_waterfalls,
        "total_ttmp7": total_ttmp7,
        "binaries": results,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    summary_extras = ""
    if args.max_vgpr > 0:
        summary_extras += f", {total_over_vgpr} over {args.max_vgpr} VGPRs"
    if args.check_waterfall:
        summary_extras += f", {total_waterfalls} waterfall symbol(s)"
    if args.check_ttmp7:
        summary_extras += f", {total_ttmp7} ttmp7 symbol(s)"
    print(
        f"SPILL AUDIT SUMMARY: {total_kernels} kernel(s) across {len(results)} binary(ies), "
        f"{total_spilling} spilling, {total_scratch} with private scratch{summary_extras}"
    )
    if args.check and total_spilling > 0:
        return 1
    if args.check_scratch and total_scratch > 0:
        return 1
    if args.max_vgpr > 0 and total_over_vgpr > 0:
        return 1
    if args.check_waterfall and total_waterfalls > 0:
        return 1
    if args.check_ttmp7 and total_ttmp7 > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
