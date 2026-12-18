#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# Derived from StillDeadcode/radiance tests/chain_scalar_audit.py, extended for OOT GFX12 audits.
"""chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse] [--self-test]

Position-based GFX12 scalar D-cache coherence audit for OOT chained (`r4dchain`) HIP kernels.

This audit compiles every non-test OOT HIP translation unit under /plugins/ktqi/ or
/plugins/libr4d_*/ to gfx1201 assembly using compile_commands.json and enforces two rules on
every `r4dchain` kernel symbol:

RULE 1 (kernarg & chain-record entry flush, upstream PR #1104 + pre-wait kernarg guard):
  Under GFX12 chained kernarg-ring reuse, the CU scalar data cache (K$) can retain lines from a
  previous ring lap across both user kernel arguments (offset < 992) and RadChainRec (offset >=
  992, 0x3e0). Therefore, the very first scalar load from the kernarg segment (`s[0:1]` or any
  SGPR pair derived from `s[0:1]`) must be preceded by an `s_dcache_inv` + `s_wait_kmcnt 0x0`
  pair. Any pre-flush `s[0:1]` read (whether RadChainRec or a pre-wait kernarg preload) fails.

RULE 2 (post-acquire operand scalar loads in `r4d_chain_wait_vec` kernels):
  A chained kernel with no post-acquire `s_dcache_inv` behind `global_inv` (`SCOPE_DEV` or
  `SCOPE_SYS`) must perform zero scalar loads from non-kernarg bases behind `global_inv`. A
  pre-acquire entry flush does not exempt missing post-acquire invalidation.

--self-test runs the parser, classifier, and `.s` file pipeline over recorded fixtures (no HIP
            build required) and exits non-zero on any mismatch.
--list      also lists passing kernels with their kernarg/record and post-acquire load counts.
--reuse     reuses existing `.s` files in OUT_DIR when present.
--check     exits 1 when any kernel breaks Rule 1 or Rule 2, when compilation fails, or when
            zero chained kernels are checked.
"""
import concurrent.futures as cf
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

RAD_CHAIN_KARG_OFF = 992  # abi/rad_abi.h; kernel arguments end before byte 992 (0x3e0).


def sregs(t):
    """Return the scalar register indices named by an operand, or [] for non-SGPR operands."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def parse_off(t):
    """Parse an immediate assembly offset (decimal or hex), or return None."""
    t = t.strip()
    return int(t, 0) if re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", t) else None


def unit_asm_name(path):
    """Return a unique .s filename prefixed with the plugin directory name."""
    norm = os.path.normpath(path).replace("\\", "/")
    m = re.search(r"(?:^|/)plugins/([^/]+)/(.+)$", norm)
    if m:
        plugin = m.group(1)
        rel_part = m.group(2).replace("/", "_")
        return f"{plugin}_{rel_part}.s"
    return os.path.basename(norm) + ".s"


def compile_unit(entry, out_dir, reuse):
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
    cmd += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if reuse and os.path.exists(out_s):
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
        if "/plugins/ktqi/" not in f and "/plugins/libr4d_" not in f:
            continue
        cmd = e.get("command", "")
        is_pic = ("-fPIC" in cmd) or ("-fpic" in cmd)
        prev = by_file.get(f)
        if prev is None or (is_pic and not prev[1]):
            by_file[f] = (e, is_pic)
    return [by_file[k][0] for k in sorted(by_file)]


def parse_kernel(lines):
    """Parse one kernel's assembly lines into a position-aware audit row."""
    cur = {
        "inv": 0,
        "dc_total": 0,
        "dc": 0,
        "after": 0,
        "ex": [],
        "k": {0, 1},
        "karg_loads": 0,
        "karg_flushed": None,
        "karg_first_ex": "",
        "rec_loads": 0,
        "rec_flushed": None,
        "rec_first_ex": "",
        "_dc": None,
        "_kmcnt": None,
        "_i": 0,
    }
    for raw in lines:
        s = raw.split(";", 1)[0].split("//", 1)[0].strip()
        if not s or s.startswith(".") or s.endswith(":"):
            continue
        i = cur["_i"]
        cur["_i"] += 1
        if s.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
            cur["inv"] += 1
        if s.startswith("s_dcache_inv"):
            cur["dc_total"] += 1
            if cur["inv"] > 0:
                cur["dc"] += 1
            cur["_dc"] = i
            cur["_kmcnt"] = None
        ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
        op = s.split()[0]
        if op == "s_wait_kmcnt" and cur["_dc"] is not None:
            km_val = parse_off(ops[0]) if ops else 0
            if km_val == 0:
                cur["_kmcnt"] = i
        if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
            base = None if op.startswith("s_buffer") else sregs(ops[1])
            karg_base = bool(base) and all(r in cur["k"] for r in base)
            flushed_now = (
                cur["_dc"] is not None
                and cur["_kmcnt"] is not None
                and cur["_dc"] < cur["_kmcnt"] < i
            )
            if karg_base:
                cur["karg_loads"] += 1
                if cur["karg_flushed"] is None:
                    cur["karg_flushed"] = flushed_now
                    cur["karg_first_ex"] = s
                off = parse_off(ops[2]) if len(ops) >= 3 else None
                if off is not None and off >= RAD_CHAIN_KARG_OFF:
                    cur["rec_loads"] += 1
                    if cur["rec_flushed"] is None:
                        cur["rec_flushed"] = flushed_now
                        cur["rec_first_ex"] = s
            if cur["inv"] > 0 and not karg_base:
                cur["after"] += 1
                if len(cur["ex"]) < 2:
                    cur["ex"].append(s)
            for r in sregs(ops[0]):
                cur["k"].discard(r)
        elif ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
            d = sregs(ops[0])
            srcs = [sregs(o) for o in ops[1:]]
            src0 = srcs[0] if srcs else []
            derived = False
            if op in ("s_mov_b64", "s_mov_b32") and src0:
                derived = all(r in cur["k"] for r in src0)
            elif op in (
                "s_add_nc_u64",
                "s_add_u32",
                "s_add_co_u32",
                "s_add_nc_u32",
                "s_add_co_ci_u32",
                "s_addc_u32",
            ) and src0:
                derived = all(r in cur["k"] for r in src0)
            elif op == "s_cselect_b32" and src0:
                derived = all(r in cur["k"] for r in src0)
            if derived:
                cur["k"].update(d)
            else:
                for r in d:
                    cur["k"].discard(r)
    return cur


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


def check_sfile(fn, list_kept=False):
    """Group one .s file's kernels by symbol and classify every `r4dchain` kernel.

    Returns dict with counts: nk, keep, skip, bad, bad_rule1, bad_rule2.
    """
    stats = {"nk": 0, "keep": 0, "skip": 0, "bad": 0, "bad_rule1": 0, "bad_rule2": 0}
    kernels = []
    cur_name = None
    buf = None
    with open(fn, "r", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^(_Z\S+):\s*; @", line)
            if m:
                if cur_name is not None:
                    kernels.append((cur_name, buf))
                cur_name = m.group(1)
                buf = []
                continue
            if cur_name is not None:
                buf.append(line)
    if cur_name is not None:
        kernels.append((cur_name, buf))

    for name, buf in kernels:
        if "r4dchain" not in name:
            continue
        stats["nk"] += 1
        row = parse_kernel(buf)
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


def self_test():
    """Run recorded Rule 1 + Rule 2 assembly orderings without needing a HIP build."""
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
        ),
    ]
    bad = 0
    for label, lines, want_bad in fixtures:
        row = parse_kernel(lines)
        got_bad, _, _, why = classify(row)
        ok = got_bad == want_bad
        print("%-72s %s (%s)" % (label, "ok" if ok else "MISMATCH", why))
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
        "_Z14postfix_I8r4dchainEvv: ; @postfix\n"
        "\ts_dcache_inv\n"
        "\ts_wait_kmcnt 0x0\n"
        "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
        "\tglobal_inv scope:SCOPE_DEV\n"
        "\ts_dcache_inv\n"
        "\ts_wait_kmcnt 0x0\n"
    )
    fd, synth_path = tempfile.mkstemp(suffix=".s")
    os.close(fd)
    try:
        with open(synth_path, "w", encoding="utf-8") as fh:
            fh.write(synth)
        st = check_sfile(synth_path)
        pipe_ok = st["nk"] == 2 and st["bad"] == 1 and st["bad_rule1"] == 1
        print(
            "%-72s %s (chained=%d bad=%d)"
            % ("pipeline (.s grouping + r4dchain filter + Rule 1/2)", "ok" if pipe_ok else "MISMATCH", st["nk"], st["bad"])
        )
        if not pipe_ok:
            bad += 1
    finally:
        os.unlink(synth_path)

    print("self-test: %d fixture(s), %d mismatch(es)" % (len(fixtures) + 1, bad))
    return 1 if bad else 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--self-test" in argv:
        return self_test()
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print(
            "usage: chain_scalar_audit_oot.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse] [--self-test]",
            file=sys.stderr,
        )
        return 2
    bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
    check = "--check" in argv
    list_kept = "--list" in argv
    reuse = "--reuse" in argv
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(bd, "compile_commands.json"), "r", encoding="utf-8") as fh:
        cc = json.load(fh)
    units = select_audit_units(cc)
    if not units:
        print(
            "ERROR: no OOT HIP translation units found under /plugins/ktqi/ or /plugins/libr4d_*/ in %s"
            % os.path.join(bd, "compile_commands.json"),
            file=sys.stderr,
        )
        return 1 if check else 0

    jobs = int(os.environ.get("J", "12"))
    sfs = []
    compile_fail = 0
    with cf.ThreadPoolExecutor(jobs) as ex:
        for out_s, ok in ex.map(lambda e: compile_unit(e, out, reuse), units):
            if ok and out_s:
                sfs.append(out_s)
            else:
                compile_fail += 1

    nk = keep = skip = bad = bad_r1 = bad_r2 = 0
    for fn in sorted(sfs):
        st = check_sfile(fn, list_kept=list_kept)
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
