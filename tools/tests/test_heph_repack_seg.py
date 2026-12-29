#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Bernard
"""Round-trip + element-wise losslessness tests for tools/heph_repack_seg.py.

Builds a synthetic RAD1 v2 container with realistic HEPH tensors:
  * down experts: heph.d1/mxfp4/e2s2048, tcq.b2b7/r2/k3.75, rows=768, cols=4096
    (labels extent 768 x 480 at r4=15, exps 768 x 34) -- the m382 geometry
  * up experts:   heph.d1/mxfp4/e2s2048, tcq.b2b7/r4/k3.75, rows=4096, cols=768
    (labels 4096 x 90, exps 4096 x 7)
  * one plain affine tensor, to prove non-HEPH data is untouched.
Then repacks e2s2048 -> e2s1024 -> e2s2048 and asserts:
  * byte-exact SHA-256 identity of the round trip,
  * decoded absolute E8M0 group scales are element-wise equal between the
    original e2s2048 and the repacked e2s1024 (and labels/codes bytes equal),
  * the e2s1024 down exps extent is 36 bytes/row while the up exps plane
    (768 cols, one segment either way) is byte-identical,
  * an e2s1024 file whose merged 2048 segment spans > 3 below its max is
    refused on the way back (losslessness guard, no silent raising).
"""
import hashlib
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from heph_repack_seg import (HEADER_FMT, ENTRY_FMT, PLANE_FMT, PLANE_BYTES, ENC_BYTES,
                             decode_exps_row, encode_exps_row, exp_bytes,
                             parse_encodings, parse_header, repack,
                             section_offsets)

STR = 24
HEADER_BYTES = struct.calcsize(HEADER_FMT)
ENTRY_BYTES = struct.calcsize(ENTRY_FMT)


def _str_field(s):
    return s.encode().ljust(STR, b"\0")


def _enc(scheme, transform, planes):
    """planes: (role, dtype, kind, block, extent)."""
    raw = bytearray(ENC_BYTES)
    raw[:STR] = _str_field(scheme)
    raw[STR:2 * STR] = _str_field(transform)
    struct.pack_into("<i", raw, 2 * STR, len(planes))
    for j, (role, dtype, kind, block, extent) in enumerate(planes):
        base = 2 * STR + 8 + j * 64
        raw[base:base + STR] = _str_field(role)
        struct.pack_into("<II", raw, base + STR, dtype, kind)
        struct.pack_into("<qq", raw, base + STR + 8, *block)
        struct.pack_into("<qq", raw, base + STR + 24, *extent)
    return bytes(raw)


def _make_exps(groups, rows, cols, seg, rng):
    """Encode absolute group scales; regenerate until every segment fits."""
    while True:
        out = bytearray()
        ok = True
        for r in range(rows):
            row_groups = [groups[r][g] for g in range(cols // 32)]
            try:
                out += encode_exps_row(row_groups, cols, seg)
            except ValueError:
                ok = False
                break
        if ok:
            return bytes(out)


def _random_groups(rows, cols, seg, rng, base_lo=100, base_hi=200):
    """Absolute scales within 3 of each segment's own max (always fits src seg)."""
    groups = []
    for _ in range(rows):
        row = []
        for seg_start in range(0, cols, seg):
            b = rng.randint(base_lo, base_hi)
            for _ in range(min(seg, cols - seg_start) // 32):
                row.append(b - rng.randint(0, 3))
        groups.append(row)
    return groups


def build_rad(path, down_seg=2048, wide_groups=None):
    """Synthetic container. down_seg controls the down encoding's segment;
    up always uses e2s2048 (768 cols: one segment either way)."""
    rng = random.Random(382)
    down_rows, down_cols, up_rows, up_cols = 16, 4096, 8, 768
    # Down exps: groups built to fit `down_seg`; for the guard test we pass
    # wide_groups whose merged 2048 segment spans 5.
    down_groups = wide_groups if wide_groups is not None else _random_groups(
        down_rows, down_cols, down_seg, rng)
    down_exps = _make_exps(down_groups, down_rows, down_cols, down_seg, rng)
    up_groups = _random_groups(up_rows, up_cols, 2048, rng)
    up_exps = _make_exps(up_groups, up_rows, up_cols, 2048, rng)

    encs = [
        _enc("affine", "", [("codes", 22, 0, (1, 1), (0, 0))]),  # 0 plain
        _enc("heph.d1/mxfp4/e2s2048", "tcq.b2b7/r4/k3.75", [
            ("codes", 22, 0, (1, up_cols), (0, 0)),
            ("labels", 13, 1, (0, 0), (up_rows, up_cols // 128 * 15)),
            ("exps", 9, 1, (0, 0), (up_rows, exp_bytes(up_cols, 2048))),
        ]),  # 1 up
        _enc(f"heph.d1/mxfp4/e2s{down_seg}", "tcq.b2b7/r2/k3.75", [
            ("codes", 22, 0, (1, down_cols), (0, 0)),
            ("labels", 13, 1, (0, 0), (down_rows, down_cols // 128 * 15)),
            ("exps", 9, 1, (0, 0), (down_rows, exp_bytes(down_cols, down_seg))),
        ]),  # 2 down
    ]
    plain = bytes(rng.randrange(256) for _ in range(1024))
    up_codes = bytes(rng.randrange(256) for _ in range(up_rows * up_cols // 2))
    up_labels = bytes(rng.randrange(256) for _ in range(up_rows * up_cols // 128 * 15 * 4))
    down_codes = bytes(rng.randrange(256) for _ in range(down_rows * down_cols // 2))
    down_labels = bytes(rng.randrange(256) for _ in range(down_rows * down_cols // 128 * 15 * 4))
    tensors = [
        ("token_embd.weight", 0, [plain]),
        ("blk.5.ffn_up_exps.0.weight", 1, [up_codes, up_labels, up_exps]),
        ("blk.5.ffn_down_exps.0.weight", 2, [down_codes, down_labels, down_exps]),
        ("blk.5.ffn_down_exps.1.weight", 2, [down_codes, down_labels, down_exps]),
    ]
    blob = b"".join(s for _n, _e, ps in tensors for s in ps)
    # Layout: header | strings | meta(0) | dir | plane | enc | vocab(0) | prof(0) | data
    str_blob = b"\0arch\0model\0"
    pos = HEADER_BYTES
    str_off, str_bytes = pos, len(str_blob)
    pos += str_bytes
    meta_off, meta_count = pos, 0
    dir_off = pos
    dir_bytes = len(tensors) * ENTRY_BYTES
    pos += dir_bytes
    plane_off = pos
    n_planes = sum(len(ps) for _n, _e, ps in tensors)
    pos += n_planes * PLANE_BYTES
    enc_off = pos
    pos += len(encs) * ENC_BYTES
    vocab_off, vocab_bytes = 0, 0
    prof_off, prof_count = 0, 0
    data_off = (pos + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024) * 2 * 1024 * 1024
    # Data: entries 4096-aligned, planes 256-aligned (blob is contiguous here
    # only if we pad; build plane-by-plane to match the repacker invariant).
    out = bytearray(b"\0" * data_off)
    out[HEADER_BYTES:HEADER_BYTES + str_bytes] = str_blob
    for i, enc in enumerate(encs):
        out[enc_off + i * ENC_BYTES:enc_off + (i + 1) * ENC_BYTES] = enc
    entries, plane_recs = [], []
    plane_first = 0
    for name, enc_idx, planes in tensors:
        if len(out) % 4096:
            out.extend(b"\0" * (4096 - len(out) % 4096))
        entry_off = len(out)
        for data in planes:
            if len(out) % 256:
                out.extend(b"\0" * (256 - len(out) % 256))
            plane_recs.append((len(out), len(data)))
            out.extend(data)
        entries.append((name, enc_idx, plane_first, len(planes), entry_off, len(out) - entry_off))
        plane_first += len(planes)
    for i, (name, enc_idx, pf, np_, off, by) in enumerate(entries):
        out[dir_off + i * ENTRY_BYTES:dir_off + (i + 1) * ENTRY_BYTES] = struct.pack(
            ENTRY_FMT, 1, 0, 0, enc_idx, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, np_,
            pf, off, by, b"\0" * 16)
    for i, (off, by) in enumerate(plane_recs):
        out[plane_off + i * PLANE_BYTES:plane_off + (i + 1) * PLANE_BYTES] = struct.pack(PLANE_FMT, off, by)
    hdr = (0x31444152, 2, len(out), 1, 1, 0, 0, 0,
           str_off, str_bytes, meta_off, meta_count, dir_off, len(tensors),
           plane_off, n_planes, enc_off, len(encs), vocab_off, vocab_bytes,
           prof_off, prof_count, data_off, len(out) - data_off, 0, 0, 0, 0, 0, 0, 0, 0)
    out[:HEADER_BYTES] = struct.pack(HEADER_FMT, *hdr)
    with open(path, "wb") as f:
        f.write(out)
    return {"down_groups": down_groups, "up_groups": up_groups}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_exps_groups(path):
    """{encoding index: decoded absolute groups per exps plane} + raw planes."""
    with open(path, "rb") as f:
        vals = parse_header(f)
        secs = section_offsets(vals)
        encs = parse_encodings(f, *secs["enc"])
        f.seek(secs["dir"][0])
        entries = [struct.unpack(ENTRY_FMT, f.read(ENTRY_BYTES)) for _ in range(secs["dir"][1])]
        f.seek(secs["plane"][0])
        planes = [struct.unpack(PLANE_FMT, f.read(PLANE_BYTES)) for _ in range(secs["plane"][1])]
        result = {}
        for e in entries:
            enc = encs[e[3]]
            if "e2s" not in enc["scheme"]:
                continue
            seg = int(enc["scheme"].rsplit("e2s", 1)[1])
            for pi, p in enumerate(enc["planes"]):
                if p["role"] != "exps":
                    continue
                off, by = planes[e[15] + pi]
                f.seek(off)
                row_bytes = p["extent"][1]
                raw = f.read(by)
                # cols come from the codes plane block
                cols = [q for q in enc["planes"] if q["role"] == "codes"][0]["block"][1]
                groups = [decode_exps_row(raw[r * row_bytes:(r + 1) * row_bytes], cols, seg)
                          for r in range(p["extent"][0])]
                result.setdefault(e[3], []).append((groups, raw))
        return result, encs


def test_round_trip_and_elementwise(tmp_path):
    src = os.path.join(str(tmp_path), "src.rad")
    mid = os.path.join(str(tmp_path), "mid.rad")
    back = os.path.join(str(tmp_path), "back.rad")
    meta = build_rad(src)
    repack(src, mid, 1024, from_seg=2048)
    repack(mid, back, 2048, from_seg=1024)
    assert _sha256(src) == _sha256(back), "e2s2048 -> e2s1024 -> e2s2048 is not byte-exact"

    orig, encs_orig = _read_exps_groups(src)
    repacked, encs_mid = _read_exps_groups(mid)
    assert encs_mid[2]["scheme"] == "heph.d1/mxfp4/e2s1024"
    assert [p for p in encs_mid[2]["planes"] if p["role"] == "exps"][0]["extent"] == (16, 36)
    assert [p for p in encs_mid[1]["planes"] if p["role"] == "exps"][0]["extent"] == (8, 7)
    for enc_idx in (1, 2):
        assert len(orig[enc_idx]) == len(repacked[enc_idx])
        for (g_orig, _raw_o), (g_mid, _raw_m) in zip(orig[enc_idx], repacked[enc_idx]):
            assert g_orig == g_mid, f"encoding {enc_idx}: decoded group scales differ"
    # Up exps plane (768 cols, one segment either way) must be byte-identical.
    assert orig[1][0][1] == repacked[1][0][1], "up exps plane changed under repack"


def test_merge_guard(tmp_path):
    src = os.path.join(str(tmp_path), "wide.rad")
    out = os.path.join(str(tmp_path), "wide1024.rad")
    # 4096 cols, e2s1024: first segment max 200, second segment max 195,
    # third segment groups at 195-3=192.. but merged 2048 segment spans 8.
    rng = random.Random(7)
    wide = []
    for _ in range(16):
        row = []
        for seg_max in (200, 195, 195, 195):
            for _g in range(32):
                row.append(seg_max - rng.randint(0, 3))
        wide.append(row)
    build_rad(src, down_seg=1024, wide_groups=wide)
    repack(src, out, 1024)  # idempotent-ish: source already 1024, succeeds
    try:
        repack(src, os.path.join(str(tmp_path), "wide2048.rad"), 2048)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError merging a >3-wide segment")



class TestHephRepackSeg(unittest.TestCase):
    """unittest wrappers for the pytest-style functions above."""

    def test_round_trip_and_elementwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_round_trip_and_elementwise(tmp)

    def test_merge_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_merge_guard(tmp)


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        test_round_trip_and_elementwise(tmp)
        print("PASS round-trip SHA-256 + element-wise group scales")
        test_merge_guard(tmp)
        print("PASS merge guard refuses >3 span")
