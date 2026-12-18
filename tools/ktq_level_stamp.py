#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Hero422
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""ktq_level_stamp.py -- write an exllamav3 level's stamp.json so ktqquant's codebook check bites.

exllamav3's output level carries no stamp.json: the ktqi reader takes codebook=mad from the recipe and
cannot tell a level of another codebook from noise (plugins/ktquant/ktq_quant.cpp, stamp_agrees
returns true when the directory has no stamp). This writes the smallest stamp the reader accepts for
ktqi's mad, the ourq form -- the last run's args must name codebook "mad" and the constants ktqi's
(common/ktqimport/common/ktqi_decode.h: KTQI_MAD_A 0xD0474B, KTQI_MAD_B 0x2545F491) -- so a
level stamped otherwise is refused with the stamp's own numbers instead of read. Standard library only,
CPU only; run it with `python3 -I`.
"""
import json
import os
import sys
import tempfile

MAD_A = 0xD0474B
MAD_B = 0x2545F491
WANT_HASH = "%06x-%08x" % (MAD_A, MAD_B)


def _stamp_num(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 0 <= val < (1 << 64) else None
    if isinstance(val, float):
        if 0.0 <= val < 18446744073709551616.0 and float(int(val)) == val:
            return int(val)
        return None
    if isinstance(val, str):
        if not val or val != val.strip() or val[0] == "-" or "_" in val:
            return None
        try:
            parsed = int(val, 0)
        except ValueError:
            return None
        return parsed if 0 <= parsed < (1 << 64) else None
    return None


def agrees(stamp):
    """True when `stamp` is a list whose last run names codebook mad/hash at ktqi's constants."""
    if not isinstance(stamp, list) or not stamp or not isinstance(stamp[-1], dict):
        return False
    args = stamp[-1].get("args")
    if not isinstance(args, dict):
        return False
    cb = args.get("codebook")
    if cb not in ("mad", "hash"):
        return False
    a = MAD_A
    b = MAD_B
    if cb == "hash" and args.get("hash") is None:
        return False
    if "hash" in args and args["hash"] is not None:
        if not isinstance(args["hash"], str) or args["hash"] != WANT_HASH:
            return False
    if "mad" in args and args["mad"] is not None:
        m = args["mad"]
        if not isinstance(m, dict):
            return False
        a = _stamp_num(m.get("a"))
        b = _stamp_num(m.get("b"))
        if a is None or b is None:
            return False
    if "mad_a" in args and args["mad_a"] is not None:
        a = _stamp_num(args["mad_a"])
        if a is None:
            return False
    if "mad_b" in args and args["mad_b"] is not None:
        b = _stamp_num(args["mad_b"])
        if b is None:
            return False
    return a == MAD_A and b == MAD_B


def _check_config(level_dir):
    cfg_path = os.path.join(level_dir, "config.json")
    if not os.path.exists(cfg_path):
        return
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit("refusing to stamp %s: cannot read config.json (%s)" % (level_dir, e))
    if not isinstance(cfg, dict):
        sys.exit("refusing to stamp %s: config.json is not a JSON object" % level_dir)
    qc = cfg.get("quantization_config")
    qm = qc.get("quant_method") if isinstance(qc, dict) else None
    if qm not in ("exl3", "ktq"):
        sys.exit(
            "refusing to stamp %s: config.json quantization_config.quant_method is %r, not 'exl3' or 'ktq'"
            % (level_dir, qm)
        )


def _write_atomic(path, payload):
    parent = os.path.dirname(path) or "."
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent, prefix=".stamp.json.", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            json.dump(payload, f)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def main(argv):
    if len(argv) != 2 or not os.path.isdir(argv[1]):
        sys.exit("usage: ktq_level_stamp.py <exllamav3 level directory>")
    level_dir = argv[1]
    _check_config(level_dir)
    path = os.path.join(level_dir, "stamp.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                if agrees(json.load(f)):
                    print("ktq_level_stamp: %s already carries the mad stamp" % path)
                    return 0
        except (OSError, ValueError):
            pass
        sys.exit("refusing to overwrite %s: edit it by hand if it is not the stamp another tool wrote"
                 % path)
    payload = [{"stamp": "ktqi-mad", "args": {"codebook": "mad", "mad_a": MAD_A, "mad_b": MAD_B}}]
    _write_atomic(path, payload)
    print("ktq_level_stamp: wrote %s (codebook mad, a = %d, b = %d, ktqi's)" % (path, MAD_A, MAD_B))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
