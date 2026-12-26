#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# Derived from StillDeadcode/radiance tests/chain_scalar_audit.py, extended for OOT GFX12 audits.
"""chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse] [--fresh] [--self-test]

CFG-aware GFX12 scalar D-cache coherence audit for OOT chained (`r4dchain`) HIP kernels.

This audit compiles every non-test OOT HIP translation unit under /plugins/ktqi/,
/plugins/ktqi_heph/ or /plugins/libr4d_*/ to gfx1201 assembly using compile_commands.json and
enforces two rules on every `r4dchain` kernel symbol via forward CFG basic-block dataflow:

RULE 1 (kernarg and chain-record entry flush, upstream PR #1104 + pre-wait kernarg guard):
  Under GFX12 chained kernarg-ring reuse, the CU scalar data cache (K$) can retain lines from a
  previous ring lap across both user kernel arguments (offset < 992) and RadChainRec (offset >=
  992, 0x3e0). Therefore, every scalar load from the kernarg segment (`s[0:1]` or any SGPR pair
  derived from `s[0:1]`) must be preceded along all CFG paths by an `s_dcache_inv` +
  `s_wait_kmcnt 0x0` pair. Any pre-flush `s[0:1]` read fails.

RULE 2 (post-acquire operand scalar loads in `r4d_chain_wait_vec` kernels, upstream PR #1414):
  A chained kernel with no post-acquire `s_dcache_inv` behind `global_inv` (`SCOPE_DEV` or
  `SCOPE_SYS`) must perform zero scalar loads from non-kernarg bases behind `global_inv`,
  tracking SGPR derivation across CFG joins and `v_writelane_b32` / `v_readlane_b32` spills. A
  pre-acquire entry flush does not exempt missing post-acquire invalidation.

A unit's assembly is cached in OUT_DIR and recompiled only when the build object for that unit
is newer than the cached `.s`, or when AUDIT_FLAGS or --fresh is set.

--self-test runs the CFG parser, classifier, mtime cache, and `.s` pipeline over recorded
            fixtures (no HIP build required) and exits non-zero on any mismatch.
--list      also lists passing kernels with their kernarg/record and post-acquire load counts.
--reuse     reuses existing `.s` files in OUT_DIR unconditionally when present.
--fresh     recompiles every selected unit, ignoring cached `.s` mtimes.
--check     exits 1 when any kernel breaks Rule 1 or Rule 2, when compilation fails, or when
            zero chained kernels are checked.
"""
import concurrent.futures as cf
import json
import multiprocessing
import os
import re
import shlex
import subprocess
import sys
import tempfile

RAD_CHAIN_KARG_OFF = 992  # abi/rad_abi.h; kernel arguments end before byte 992 (0x3e0).

LABEL = re.compile(r"^(\.LBB\w+):")
FALL = re.compile(r"^; %bb\.\d+:")
BRANCH = re.compile(r"^s_(c?branch)\w*\s+(\.LBB\w+)")


def default_jobs():
    """Return worker count: $J when set, else allowed CPU cores capped at 24."""
    env_j = os.environ.get("J")
    if env_j:
        return int(env_j)
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 1
    return min(24, max(1, avail))


def sregs(t):
    """Return the scalar register indices named by an operand, or [] for non-SGPR operands."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def vregs(t):
    """Return the vector register indices named by an operand, or [] for non-VGPR operands."""
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"v(\d+)", t)
    return [int(m.group(1))] if m else []


def imm(t):
    """Return True when an operand is an integer literal (decimal or hex)."""
    return re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", t) is not None


def parse_off(t):
    """Parse an immediate assembly offset (decimal or hex, with optional modifiers), or None."""
    tok = t.strip().split()[0] if t and t.strip() else ""
    if tok.startswith("offset:"):
        tok = tok[len("offset:") :]
    return int(tok, 0) if imm(tok) else None


def unit_asm_name(path):
    """Return a unique .s filename prefixed with the plugin directory name."""
    norm = os.path.normpath(path).replace("\\", "/")
    m = re.search(r"(?:^|/)plugins/([^/]+)/(.+)$", norm)
    if m:
        plugin = m.group(1)
        rel_part = m.group(2).replace("/", "_")
        return f"{plugin}_{rel_part}.s"
    return os.path.basename(norm) + ".s"


def fresh(e, s):
    """Return True when assembly `s` is newer than the build object for unit `e`."""
    obj = e.get("output")
    if not obj:
        return False
    obj = os.path.join(e["directory"], obj)
    try:
        return os.path.getmtime(s) > os.path.getmtime(obj)
    except OSError:
        return False


def compile_unit(entry, out_dir, reuse, fresh_mode=False):
    args = shlex.split(entry["command"])
    cmd = []
    has_gfx1201 = False
    i = 0
    while i < len(args):
        if args[i] == "-o":
            i += 2
            continue
        if args[i] == "-c":
            i += 1
            continue
        if args[i].startswith("--offload-arch="):
            if args[i] == "--offload-arch=gfx1201":
                has_gfx1201 = True
                cmd.append(args[i])
            i += 1
            continue
        if args[i] == "--no-offload-compress":
            i += 1
            continue
        cmd.append(args[i])
        i += 1
    if not has_gfx1201:
        cmd.append("--offload-arch=gfx1201")
    out_s = os.path.join(out_dir, unit_asm_name(entry["file"]))
    audit_flags = os.environ.get("AUDIT_FLAGS", "")
    cmd += shlex.split(audit_flags)
    if reuse and os.path.exists(out_s):
        return out_s, True
    if not fresh_mode and not audit_flags and fresh(entry, out_s):
        return out_s, True
    cmd = [x for x in cmd if x != entry["file"]] + [
        "--offload-device-only",
        "-S",
        "-o",
        out_s,
        entry["file"],
    ]
    res = subprocess.run(cmd, cwd=entry["directory"], capture_output=True, text=True)
    if res.returncode:
        print("FAIL", entry["file"], res.stderr[-400:])
        return None, False
    return out_s, True


def select_audit_units(cc):
    """Select unique non-test OOT HIP translation units, preferring shared-library (-fPIC) entries."""
    by_file = {}
    for e in cc:
        f = os.path.normpath(e.get("file", "")).replace("\\", "/")
        if not f.endswith(".hip"):
            continue
        if "/tests/" in f:
            continue
        if "/plugins/ktqi/" not in f and "/plugins/ktqi_heph/" not in f and "/plugins/libr4d_" not in f:
            continue
        cmd = e.get("command", "")
        is_pic = ("-fPIC" in cmd) or ("-fpic" in cmd)
        prev = by_file.get(f)
        if prev is None or (is_pic and not prev[1]):
            by_file[f] = (e, is_pic)
    return [by_file[k][0] for k in sorted(by_file)]


def blocks(lines):
    """Split a kernel's instructions into basic blocks.

    Each block is [label_or_None, [instructions], [successor label or next block index]].
    s_trap does not end a block because other lanes continue after a divergent trap.
    """
    out = [[None, [], []]]
    for raw_line in lines:
        raw = raw_line.strip()
        m = LABEL.match(raw)
        if m or FALL.match(raw):
            if out[-1][1] or out[-1][0]:
                out.append([m.group(1) if m else None, [], []])
            elif m:
                out[-1][0] = m.group(1)
            continue
        s = raw.split(";", 1)[0].split("//", 1)[0].strip()
        if not s or s.startswith(".") or s.endswith(":"):
            continue
        out[-1][1].append(s)
        op = s.split()[0]
        b = BRANCH.match(s)
        if b or op in ("s_endpgm", "s_setpc_b64"):
            out.append([None, [], []])
    out = [b for b in out if b[1] or b[0]]
    for i, b in enumerate(out):
        last = b[1][-1] if b[1] else ""
        op = last.split()[0] if last else ""
        m = BRANCH.match(last)
        if m:
            b[2].append(m.group(2))
            if m.group(1) == "cbranch":
                b[2].append(i + 1)
        elif op not in ("s_endpgm", "s_setpc_b64"):
            b[2].append(i + 1)
    return out


def step(st, s, row, reachable=True):
    """Apply one instruction to (known SGPRs, known spill lanes, acquired, flush level).

    `known` means holding the kernarg segment pointer, an address derived from it, a value
    restored from a tracked spill lane, or a literal. `fl` is 0 (unflushed), 1 (s_dcache_inv
    issued), or 2 (s_dcache_inv + s_wait_kmcnt 0x0 completed).
    """
    k, lanes, acq, fl = st
    op = s.split()[0]
    ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
    if op.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
        if row is not None:
            row["inv"] += 1
        return k, lanes, True, fl
    if op == "s_dcache_inv":
        if row is not None:
            row["dc_total"] += 1
            if reachable and acq:
                row["dc"] += 1
        return k, lanes, acq, (2 if fl == 2 else 1)
    if op == "s_wait_kmcnt":
        km_val = parse_off(ops[0]) if ops else 0
        if fl == 1 and km_val == 0:
            fl = 2
        return k, lanes, acq, fl
    if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
        base = None if op.startswith("s_buffer") else sregs(ops[1])
        karg_base = bool(base) and all(r in k for r in base)
        if row is not None:
            if karg_base:
                flushed_now = reachable and fl == 2
                row["karg_loads"] += 1
                if not flushed_now:
                    if row["karg_flushed"] is not False:
                        row["karg_flushed"] = False
                        row["karg_first_ex"] = s
                elif row["karg_flushed"] is None:
                    row["karg_flushed"] = True
                    row["karg_first_ex"] = s
                off = parse_off(ops[2]) if len(ops) >= 3 else None
                if off is not None and off >= RAD_CHAIN_KARG_OFF:
                    row["rec_loads"] += 1
                    if not flushed_now:
                        if row["rec_flushed"] is not False:
                            row["rec_flushed"] = False
                            row["rec_first_ex"] = s
                    elif row["rec_flushed"] is None:
                        row["rec_flushed"] = True
                        row["rec_first_ex"] = s
            if acq and not karg_base:
                row["after"] += 1
                if len(row["ex"]) < 2:
                    row["ex"].append(s)
        return k - set(sregs(ops[0])), lanes, acq, fl
    if op == "v_writelane_b32" and len(ops) >= 3 and vregs(ops[0]):
        lane_idx = parse_off(ops[2])
        if lane_idx is not None and lane_idx >= 0:
            key = (vregs(ops[0])[0], lane_idx)
            src = sregs(ops[1])
            ok = (bool(src) and all(r in k for r in src)) or imm(ops[1])
            return k, (lanes | {key}) if ok else (lanes - {key}), acq, fl
        dv = set(vregs(ops[0]))
        return k, {x for x in lanes if x[0] not in dv}, acq, fl
    if op == "v_readlane_b32" and len(ops) >= 3 and sregs(ops[0]) and vregs(ops[1]):
        d = set(sregs(ops[0]))
        lane_idx = parse_off(ops[2])
        ok = lane_idx is not None and lane_idx >= 0 and (vregs(ops[1])[0], lane_idx) in lanes
        return (k | d) if ok else (k - d), lanes, acq, fl
    if ops and vregs(ops[0]) and op.startswith("v_"):
        dv = set(vregs(ops[0]))
        # A carry-out (v_add_co_u32 v13, s2, ...) also writes its scalar destination.
        ds = set(sregs(ops[1])) if "_co_" in op and len(ops) > 1 else set()
        return k - ds, {x for x in lanes if x[0] not in dv}, acq, fl
    if ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
        d = set(sregs(ops[0]))
        srcs = ops[1:]

        def kn(t):
            r = sregs(t)
            return (bool(r) and all(x in k for x in r)) or imm(t)

        derived = False
        if op in ("s_mov_b64", "s_mov_b32") and srcs:
            derived = kn(srcs[0])
        elif op in (
            "s_add_nc_u64",
            "s_add_u32",
            "s_add_co_u32",
            "s_add_nc_u32",
            "s_add_co_ci_u32",
            "s_addc_u32",
            "s_sub_u32",
            "s_sub_co_u32",
            "s_sub_nc_u32",
            "s_sub_co_ci_u32",
            "s_subb_u32",
        ) and srcs:
            derived = bool(sregs(srcs[0])) and kn(srcs[0])
        elif op in ("s_cselect_b32", "s_cselect_b64") and len(srcs) >= 2:
            derived = kn(srcs[0]) and kn(srcs[1])
        return (k | d) if derived else (k - d), lanes, acq, fl
    return k, lanes, acq, fl


def audit(row, lines):
    """Forward dataflow over the kernel's basic blocks.

    A register or spill lane is known at block entry only when known on every incoming path,
    the entry flush level is the minimum over all incoming paths, and the block is behind the
    acquire when any incoming path is. Unreachable blocks are checked conservatively as behind
    acquire with nothing known.
    """
    bs = blocks(lines)
    if not bs:
        return
    at = {b[0]: i for i, b in enumerate(bs) if b[0]}
    entry = [None] * len(bs)
    entry[0] = (frozenset({0, 1}), frozenset(), False, 0)
    work = [0]
    while work:
        i = work.pop()
        e = entry[i]
        st = (set(e[0]), set(e[1]), e[2], e[3])
        for s in bs[i][1]:
            st = step(st, s, None, reachable=True)
        for t in bs[i][2]:
            j = at.get(t) if isinstance(t, str) else t
            if j is None or j >= len(bs):
                continue
            new = (frozenset(st[0]), frozenset(st[1]), st[2], st[3])
            old = entry[j]
            if old is not None:
                new = (old[0] & new[0], old[1] & new[1], old[2] or new[2], min(old[3], new[3]))
            if new != old:
                entry[j] = new
                work.append(j)
    for i, b in enumerate(bs):
        # A block no edge reaches is checked as if behind the acquire with nothing known.
        reachable = entry[i] is not None
        if reachable:
            e = entry[i]
            st = (set(e[0]), set(e[1]), e[2], e[3])
        else:
            st = (set(), set(), True, 0)
        for s in b[1]:
            st = step(st, s, row, reachable=reachable)


def parse_kernel(lines):
    """Parse one kernel's assembly lines into a CFG-audited row."""
    row = {
        "inv": 0,
        "dc_total": 0,
        "dc": 0,
        "after": 0,
        "ex": [],
        "karg_loads": 0,
        "karg_flushed": None,
        "karg_first_ex": "",
        "rec_loads": 0,
        "rec_flushed": None,
        "rec_first_ex": "",
    }
    audit(row, lines)
    return row


def classify(row):
    """Evaluate Rule 1 and Rule 2 independently on a parsed kernel row.

    Returns (is_bad, rule1_bad, rule2_bad, why).
    """
    whys = []
    rule1_bad = False
    if row["karg_loads"] > 0 and not row["karg_flushed"]:
        rule1_bad = True
        kind = (
            "record read"
            if (row["rec_loads"] > 0 and row["karg_first_ex"] == row["rec_first_ex"])
            else "pre-wait kernarg read"
        )
        whys.append(
            "Rule 1: %s from s[0:1] with no s_dcache_inv + s_wait_kmcnt before it (%s)"
            % (kind, row["karg_first_ex"])
        )
    elif row["rec_loads"] > 0 and not row["rec_flushed"]:
        rule1_bad = True
        whys.append(
            "Rule 1: record read from s[0:1] with no s_dcache_inv + s_wait_kmcnt before it (%s)"
            % row["rec_first_ex"]
        )

    rule2_bad = bool(row["dc"] == 0 and row["after"] > 0)
    if rule2_bad:
        whys.append(
            "Rule 2: skips post-acquire s_dcache_inv with %d scalar load(s) behind the acquire %s"
            % (row["after"], row["ex"])
        )

    return bool(whys), rule1_bad, rule2_bad, ("; ".join(whys) if whys else "ok")


def audit_file(fn):
    """Audit every `r4dchain` kernel in one `.s` file and return [(name, row), ...]."""
    results = []
    cur_name = None
    body = []
    with open(fn, "r", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^(_Z\S+):\s*; @", line)
            if m:
                if cur_name is not None:
                    results.append((cur_name, parse_kernel(body)))
                cur_name = m.group(1) if "r4dchain" in m.group(1) else None
                body = []
                continue
            if cur_name is None:
                continue
            if line.strip().startswith(".Lfunc_end"):
                results.append((cur_name, parse_kernel(body)))
                cur_name = None
                body = []
                continue
            body.append(line)
    if cur_name is not None:
        results.append((cur_name, parse_kernel(body)))
    return results


def report_rows(rows, list_kept=False):
    """Classify and print audited kernel rows, returning aggregate stats."""
    stats = {"nk": 0, "keep": 0, "skip": 0, "bad": 0, "bad_rule1": 0, "bad_rule2": 0}
    for name, row in rows:
        if "r4dchain" not in name:
            continue
        stats["nk"] += 1
        is_bad, r1_bad, r2_bad, why = classify(row)
        if row["dc"] > 0:
            stats["keep"] += 1
        else:
            stats["skip"] += 1
        if r1_bad:
            stats["bad_rule1"] += 1
        if r2_bad:
            stats["bad_rule2"] += 1
        if is_bad:
            stats["bad"] += 1
            print("BAD  %-90s %s" % (name[:90], why))
        elif row["dc"] == 0:
            print(
                "ok   skips post-acquire s_dcache_inv: %-68s karg=%d rec=%d behind acquire=%d"
                % (name[:68], row["karg_loads"], row["rec_loads"], row["after"])
            )
        elif list_kept:
            print(
                "ok   keeps post-acquire s_dcache_inv: %-68s karg=%d rec=%d behind acquire=%d"
                % (name[:68], row["karg_loads"], row["rec_loads"], row["after"])
            )
    return stats


def check_sfile(fn, list_kept=False):
    """Audit one `.s` file's `r4dchain` kernels and return aggregate stats."""
    return report_rows(audit_file(fn), list_kept=list_kept)


def self_test():
    """Run recorded Rule 1 + Rule 2 + CFG + mtime cache fixtures without needing a HIP build."""
    fixtures = [
        (
            "pre-fix (record read first, flush only behind wait)",
            [
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "s_load_b128 s[4:7], s[0:1], 0x3e8",
                "s_load_b96 s[12:14], s[0:1], 0xf0",
                "global_inv scope:SCOPE_DEV",
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b32 s8, s[10:11], 0x0",
            ],
            True,
            True,
            False,
        ),
        (
            "pre-wait kernarg read (s[0:1] < 992 read before entry flush)",
            [
                "s_load_b64 s[4:5], s[0:1], 0x0",
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
            ],
            True,
            True,
            False,
        ),
        (
            "missing s_wait_kmcnt between s_dcache_inv and s[0:1] load",
            [
                "s_dcache_inv",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "s_wait_kmcnt 0x0",
                "global_inv scope:SCOPE_DEV",
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
            ],
            True,
            True,
            False,
        ),
        (
            "post-trim (entry flush + wait, done() record re-read flush-free)",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "s_load_b96 s[12:14], s[0:1], 0xf0",
                "global_inv scope:SCOPE_DEV",
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b32 s8, s[10:11], 0x100",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
            ],
            False,
            False,
            False,
        ),
        (
            "valid vec form (entry flush, zero non-kernarg scalar loads behind acquire)",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_load_b64 s[4:5], s[0:1], 0x10",
            ],
            False,
            False,
            False,
        ),
        (
            "invalid vec form (entry flush does not mask non-kernarg load behind acquire)",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_load_b32 s6, s[4:5], 0x0",
            ],
            True,
            False,
            True,
        ),
        (
            "CFG merge: s[0:1] clobbered on one branch before post-acquire load",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_cbranch_scc0 .LBB0_2",
                "; %bb.1:",
                "s_load_b64 s[0:1], s[0:1], 0x10",
                ".LBB0_2:",
                "s_load_b32 s6, s[0:1], 0x0",
                "s_endpgm",
            ],
            True,
            False,
            True,
        ),
        (
            "v_writelane_b32 -> v_readlane_b32 spill/restore of s[0:1] across acquire",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "v_writelane_b32 v0, s0, 0",
                "v_writelane_b32 v0, s1, 1",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_load_b64 s[0:1], s[0:1], 0x10",
                "v_readlane_b32 s4, v0, 0",
                "v_readlane_b32 s5, v0, 1",
                "s_load_b64 s[2:3], s[4:5], 0x3e0",
                "s_endpgm",
            ],
            False,
            False,
            False,
        ),
        (
            "post-syncthreads non-kernarg reload behind acquire",
            [
                "s_dcache_inv",
                "s_wait_kmcnt 0x0",
                "s_load_b64 s[2:3], s[0:1], 0x3e0",
                "global_inv scope:SCOPE_DEV",
                "s_load_b64 s[4:5], s[0:1], 0x10",
                "s_barrier_signal -1",
                "s_barrier_wait -1",
                "s_load_b64 s[6:7], s[4:5], 0x0",
                "s_endpgm",
            ],
            True,
            False,
            True,
        ),
    ]
    bad = 0
    for label, lines, want_bad, want_r1, want_r2 in fixtures:
        row = parse_kernel(lines)
        got_bad, got_r1, got_r2, why = classify(row)
        ok = (got_bad == want_bad) and (got_r1 == want_r1) and (got_r2 == want_r2)
        print("%-74s %s (%s)" % (label, "ok" if ok else "MISMATCH", why))
        if not ok:
            bad += 1

    synth = (
        "_Z9plainkernv: ; @plain\n"
        "\ts_load_b64 s[2:3], s[0:1], 0x0\n"
        "_Z13prefix_I8r4dchainEvv: ; @prefix\n"
        "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
        "\tglobal_inv scope:SCOPE_DEV\n"
        "\ts_dcache_inv\n"
        "\ts_wait_kmcnt 0x0\n"
        ".Lfunc_end0:\n"
        "_Z14postfix_I8r4dchainEvv: ; @postfix\n"
        "\ts_dcache_inv\n"
        "\ts_wait_kmcnt 0x0\n"
        "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
        "\tglobal_inv scope:SCOPE_DEV\n"
        "\ts_dcache_inv\n"
        "\ts_wait_kmcnt 0x0\n"
        ".Lfunc_end1:\n"
    )
    fd, synth_path = tempfile.mkstemp(suffix=".s")
    os.close(fd)
    try:
        with open(synth_path, "w", encoding="utf-8") as fh:
            fh.write(synth)
        st = check_sfile(synth_path)
        pipe_ok = st["nk"] == 2 and st["bad"] == 1 and st["bad_rule1"] == 1
        print(
            "%-74s %s (chained=%d bad=%d)"
            % ("pipeline (.s grouping + r4dchain filter + Rule 1/2)", "ok" if pipe_ok else "MISMATCH", st["nk"], st["bad"])
        )
        if not pipe_ok:
            bad += 1
    finally:
        os.unlink(synth_path)

    with tempfile.TemporaryDirectory() as td:
        obj = os.path.join(td, "unit.o")
        asm = os.path.join(td, "unit.s")
        with open(obj, "w", encoding="utf-8") as fh:
            fh.write("o")
        with open(asm, "w", encoding="utf-8") as fh:
            fh.write("s")
        os.utime(obj, (1000, 1000))
        os.utime(asm, (1010, 1010))
        entry = {"directory": td, "output": "unit.o"}
        fresh_ok = fresh(entry, asm) is True
        os.utime(obj, (1020, 1020))
        stale_ok = fresh(entry, asm) is False
        no_out_ok = fresh({"directory": td}, asm) is False
        cache_ok = fresh_ok and stale_ok and no_out_ok
        print("%-74s %s" % ("fresh() mtime cache check", "ok" if cache_ok else "MISMATCH"))
        if not cache_ok:
            bad += 1

    print("self-test: %d fixture(s), %d mismatch(es)" % (len(fixtures) + 2, bad))
    return 1 if bad else 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--self-test" in argv:
        return self_test()
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print(
            "usage: chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse] [--fresh] [--self-test]",
            file=sys.stderr,
        )
        return 2
    bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
    check = "--check" in argv
    list_kept = "--list" in argv
    reuse = "--reuse" in argv
    fresh_mode = "--fresh" in argv
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(bd, "compile_commands.json"), "r", encoding="utf-8") as fh:
        cc = json.load(fh)
    units = select_audit_units(cc)
    if not units:
        print(
            "ERROR: no OOT HIP translation units found under /plugins/ktqi/, /plugins/ktqi_heph/ or /plugins/libr4d_*/ in %s"
            % os.path.join(bd, "compile_commands.json"),
            file=sys.stderr,
        )
        return 1 if check else 0

    jobs = default_jobs()
    sfs = []
    compile_fail = 0
    with cf.ThreadPoolExecutor(jobs) as ex:
        for out_s, ok in ex.map(lambda e: compile_unit(e, out, reuse, fresh_mode), units):
            if ok and out_s:
                sfs.append(out_s)
            else:
                compile_fail += 1

    nk = keep = skip = bad = bad_r1 = bad_r2 = 0
    ordered_sfs = sorted(sfs)
    if ordered_sfs:
        workers = min(jobs, len(ordered_sfs))
        with cf.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
            per_file = list(ex.map(audit_file, ordered_sfs))
        for rows in per_file:
            st = report_rows(rows, list_kept=list_kept)
            nk += st["nk"]
            keep += st["keep"]
            skip += st["skip"]
            bad += st["bad"]
            bad_r1 += st["bad_rule1"]
            bad_r2 += st["bad_rule2"]

    print(
        "chained kernels %d: keep s_dcache_inv %d, skip it %d, "
        "unflushed s[0:1] loads %d, of those with a scalar load behind the acquire %d"
        % (nk, keep, skip, bad_r1, bad_r2)
    )
    if check and nk == 0:
        print(
            "FAIL: zero chained kernels checked -- units filter, compile database, or symbol format matched nothing",
            file=sys.stderr,
        )
        return 1
    if check and (bad or compile_fail):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
