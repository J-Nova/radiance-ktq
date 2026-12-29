#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Bernard
"""Lossless offline HEPH e2s<N> -> e2s<M> repacker for .rad containers.

Only the ``exps`` plane of heph.d1/mxfp4 encodings changes: every 32-column
group keeps its exact absolute E8M0 scale byte.  A row is decoded to absolute
group bytes, then re-encoded with the target segment size, re-basing each
target segment to its own maximum (the same rule as heph_exps_slice_seg in
common/heph/heph_record.h).  Labels and codes planes are copied verbatim, so
no quantized bit changes.  Re-encoding refuses (rather than raising) any
group more than 3 below its new segment maximum, which would not be
representable -- so e2s1024 -> e2s2048 only succeeds when the merged segment
still fits, as it always does on the way back from an e2s2048 original.

The rest of the container (strings, metadata, directory order, vocab,
profiles, all non-HEPH tensors) is copied byte-for-byte; only the data blob
is rebuilt (planes 256-byte aligned, entries 4096-byte aligned, data blob
2 MiB aligned, per abi/rad_format.h), plus the header fields file_bytes /
data_off / data_bytes, the plane table, entry offset/bytes, and the HEPH
encoding records (scheme string and exps extent).

Usage:
    heph_repack_seg.py IN.rad OUT.rad --to-seg 1024 [--from-seg 2048]

Example:
    python3 tools/heph_repack_seg.py IN.rad OUT.rad --to-seg 1024
"""
import argparse
import struct
import sys

HEADER_FMT = "<IIQ5Q24Q"
HEADER_BYTES = struct.calcsize(HEADER_FMT)  # 248
ENTRY_FMT = "<QQQII6qiiiIQQQ16s"
ENTRY_BYTES = struct.calcsize(ENTRY_FMT)  # 136
PLANE_FMT = "<QQ"
PLANE_BYTES = struct.calcsize(PLANE_FMT)  # 16
ENC_BYTES = 568  # RadEncoding: 24+24+4+4 + 8 * 64
ENC_PLANE_BYTES = 64
STR_BYTES = 24
CHUNK = 8 * 1024 * 1024


def seg_ok(seg):
    return 128 <= seg <= 2048 and seg & (seg - 1) == 0


def exp_bytes(cols, seg):
    if not seg_ok(seg) or cols < 0 or cols % 128:
        return 0
    return (cols + seg - 1) // seg + cols // 128


def seg_of_scheme(scheme):
    prefix = "heph.d1/mxfp4/e2s"
    if not scheme.startswith(prefix):
        return 0
    try:
        seg = int(scheme[len(prefix):])
    except ValueError:
        return 0
    return seg if seg_ok(seg) else 0


def decode_exps_row(row, cols, seg):
    """One exps row -> absolute E8M0 byte per 32-column group."""
    if len(row) != exp_bytes(cols, seg):
        raise ValueError(
            f"exps row is {len(row)} bytes, expected {exp_bytes(cols, seg)} for cols={cols} seg={seg}")
    out = []
    pos = 0
    for seg_start in range(0, cols, seg):
        ncols = min(seg, cols - seg_start)
        if ncols % 32:
            raise ValueError("cols not a multiple of 32")
        b = row[pos]
        pos += 1
        for _g in range(0, ncols, 128):  # one field byte per 128 columns (4 groups)
            fb = row[pos]
            pos += 1
            for j in range(4):
                out.append(b - ((fb >> (2 * j)) & 3))
    if pos != len(row):
        raise ValueError("exps row has trailing bytes")
    return out


def encode_exps_row(groups, cols, seg):
    """Absolute E8M0 group bytes -> one exps row at segment size `seg`."""
    if len(groups) != cols // 32 or cols % 128:
        raise ValueError("group count does not match cols")
    out = bytearray()
    for seg_start in range(0, cols, seg):
        chunk = groups[seg_start // 32:(seg_start + min(seg, cols - seg_start)) // 32]
        b = max(chunk)
        out.append(b)
        for i in range(0, len(chunk), 4):
            v = 0
            for j, g in enumerate(chunk[i:i + 4]):
                d = b - g
                if d < 0 or d > 3:
                    raise ValueError(
                        f"group scale {g} is {d} below segment max {b} at cols={cols} "
                        f"seg={seg}: not representable without raising the group")
                v |= d << (2 * j)
            out.append(v)
    return bytes(out)


def read_exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"short read: wanted {n}, got {len(data)}")
    return data


def parse_header(f):
    hdr = read_exact(f, HEADER_BYTES)
    vals = struct.unpack(HEADER_FMT, hdr)
    magic, version, file_bytes = vals[0], vals[1], vals[2]
    if magic != 0x31444152 or version != 2:
        raise ValueError(f"not a RAD1 version-2 container (magic={magic:#x} version={version})")
    if file_bytes:
        f.seek(0, 2)
        if f.tell() != file_bytes:
            raise ValueError("header file_bytes does not match actual file size")
    return vals


def section_offsets(vals):
    secs = {}
    names = ["str", "meta", "dir", "plane", "enc", "vocab", "prof", "data", "aux"]
    for i, name in enumerate(names):
        secs[name] = (vals[8 + 2 * i], vals[9 + 2 * i])
    return secs


def parse_encodings(f, off, count):
    f.seek(off)
    encs = []
    for _ in range(count):
        raw = bytearray(read_exact(f, ENC_BYTES))
        scheme = bytes(raw[:STR_BYTES]).split(b"\0")[0].decode()
        transform = bytes(raw[STR_BYTES:2 * STR_BYTES]).split(b"\0")[0].decode()
        n_planes, = struct.unpack_from("<i", raw, 2 * STR_BYTES)
        planes = []
        for j in range(n_planes):
            base = 2 * STR_BYTES + 8 + j * ENC_PLANE_BYTES
            role = bytes(raw[base:base + STR_BYTES]).split(b"\0")[0].decode()
            dtype, kind = struct.unpack_from("<II", raw, base + STR_BYTES)
            block = struct.unpack_from("<qq", raw, base + STR_BYTES + 8)
            extent = struct.unpack_from("<qq", raw, base + STR_BYTES + 24)
            planes.append({"role": role, "dtype": dtype, "kind": kind,
                           "block": block, "extent": extent, "base": base})
        encs.append({"raw": raw, "scheme": scheme, "transform": transform,
                     "n_planes": n_planes, "planes": planes})
    return encs


def heph_info(enc):
    """(seg, rows, cols, exps_plane_index) for a heph.d1 encoding, else None."""
    seg = seg_of_scheme(enc["scheme"])
    if not seg or enc["n_planes"] != 3:
        return None
    by_role = {p["role"]: p for p in enc["planes"]}
    if not {"codes", "labels", "exps"} <= by_role.keys():
        return None
    cols = by_role["codes"]["block"][1]
    exps = by_role["exps"]
    rows = exps["extent"][0]
    if cols % 128 or rows <= 0 or exps["extent"][1] != exp_bytes(cols, seg):
        raise ValueError(f"HEPH encoding {enc['scheme']}: exps extent {exps['extent']} "
                         f"does not match cols={cols} seg={seg}")
    return seg, rows, cols, enc["planes"].index(exps)


def copy_bytes(fin, fout, offset, nbytes):
    fin.seek(offset)
    remaining = nbytes
    while remaining:
        data = fin.read(min(CHUNK, remaining))
        if not data:
            raise ValueError("unexpected EOF while copying data")
        fout.write(data)
        remaining -= len(data)


def section_byte_size(name, secs, counts):
    if name in ("str", "vocab", "aux"):
        return secs[name][1]
    if name == "dir":
        return counts["dir"] * ENTRY_BYTES
    if name == "plane":
        return counts["plane"] * PLANE_BYTES
    if name == "enc":
        return counts["enc"] * ENC_BYTES
    if name == "meta":
        return counts["meta"] * 24  # RadFileKV
    if name == "prof":
        return counts["prof"] * 16  # RadFileProfile
    raise ValueError(f"unknown section {name}")


def repack(inp, outp, to_seg, from_seg=None):
    if not seg_ok(to_seg):
        raise ValueError(f"--to-seg {to_seg} is not a power of two in 128..2048")
    with open(inp, "rb") as fin:
        vals = parse_header(fin)
        secs = section_offsets(vals)
        encs = parse_encodings(fin, *secs["enc"])
        conv = {}  # enc index -> (src_seg, rows, cols, exps_idx, dst_row_bytes)
        n_heph = 0
        for idx, enc in enumerate(encs):
            info = heph_info(enc)
            if not info:
                continue
            n_heph += 1
            src_seg, rows, cols, exps_idx = info
            if from_seg and src_seg != from_seg:
                raise ValueError(f"encoding {idx} is e2s{src_seg}, expected --from-seg {from_seg}")
            if src_seg != to_seg:
                conv[idx] = (src_seg, rows, cols, exps_idx, exp_bytes(cols, to_seg))
                enc["raw"][:STR_BYTES] = f"heph.d1/mxfp4/e2s{to_seg}".encode().ljust(STR_BYTES, b"\0")
                struct.pack_into("<q", enc["raw"],
                                 enc["planes"][exps_idx]["base"] + STR_BYTES + 24 + 8,
                                 exp_bytes(cols, to_seg))
        if not n_heph:
            raise ValueError("no heph.d1/mxfp4 encodings found")

        dir_off, dir_count = secs["dir"]
        plane_off, plane_count = secs["plane"]
        counts = {k: secs[k][1] for k in ("dir", "plane", "enc", "meta", "prof")}
        fin.seek(dir_off)
        entries = [list(struct.unpack(ENTRY_FMT, read_exact(fin, ENTRY_BYTES))) for _ in range(dir_count)]
        fin.seek(plane_off)
        planes = [list(struct.unpack(PLANE_FMT, read_exact(fin, PLANE_BYTES))) for _ in range(plane_count)]
        expect = 0
        for e in entries:
            if e[15] != expect:
                raise ValueError(f"entry plane_first {e[15]} != expected {expect} "
                                 "(planes must be contiguous in dir order)")
            if e[14] != encs[e[3]]["n_planes"]:
                raise ValueError("entry n_planes does not match its encoding")
            expect += e[14]
        if expect != plane_count:
            raise ValueError("plane table size does not match directory")

        with open(outp, "wb") as fout:
            data_off = secs["data"][0]
            others = sorted(((secs[k][0], k) for k in secs if k != "data" and secs[k][0]),
                            key=lambda t: t[0])
            for off, name in others:
                if off >= data_off:
                    raise ValueError(f"section {name} at {off} lies at/after data blob; unsupported layout")
            pos = 0
            for off, name in others:
                if off < pos:
                    raise ValueError(f"section {name} overlaps a previous section")
                if off > pos:
                    fout.write(b"\0" * (off - pos))
                    pos = off
                nbytes = section_byte_size(name, secs, counts)
                if name == "enc":
                    for enc in encs:
                        fout.write(bytes(enc["raw"]))
                else:
                    copy_bytes(fin, fout, off, nbytes)
                pos += nbytes
            if data_off < pos:
                raise ValueError("data section overlaps preceding sections")
            if data_off > pos:
                fout.write(b"\0" * (data_off - pos))
                pos = data_off
            new_data_off = pos
            n_conv_planes = 0
            for e in entries:
                if pos % 4096:
                    pad = 4096 - pos % 4096
                    fout.write(b"\0" * pad)
                    pos += pad
                entry_off = pos
                c = conv.get(e[3])
                for pi in range(e[14]):
                    if pos % 256:
                        pad = 256 - pos % 256
                        fout.write(b"\0" * pad)
                        pos += pad
                    p = planes[e[15] + pi]
                    src_off, src_bytes = p
                    if c and pi == c[3]:
                        src_seg, rows, cols, _idx, dst_row = c
                        src_row = exp_bytes(cols, src_seg)
                        if src_bytes != rows * src_row:
                            raise ValueError(f"exps plane bytes {src_bytes} != rows*row_bytes {rows * src_row}")
                        fin.seek(src_off)
                        for _ in range(rows):
                            fout.write(encode_exps_row(decode_exps_row(read_exact(fin, src_row), cols, src_seg),
                                                       cols, to_seg))
                        p[0], p[1] = pos, rows * dst_row
                        pos += rows * dst_row
                        n_conv_planes += 1
                    else:
                        p[0] = pos
                        copy_bytes(fin, fout, src_off, src_bytes)
                        pos += src_bytes
                e[16], e[17] = entry_off, pos - entry_off
            new_data_bytes = pos - new_data_off
            hdr = list(vals)
            hdr[2] = pos
            hdr[8 + 2 * 7] = new_data_off
            hdr[9 + 2 * 7] = new_data_bytes
            fout.seek(0)
            fout.write(struct.pack(HEADER_FMT, *hdr))
            fout.seek(plane_off)
            for p in planes:
                fout.write(struct.pack(PLANE_FMT, *p))
            fout.seek(dir_off)
            for e in entries:
                fout.write(struct.pack(ENTRY_FMT, *e))
    return {"heph_encodings": n_heph, "converted_exps_planes": n_conv_planes,
            "data_off": new_data_off, "data_bytes": new_data_bytes, "file_bytes": pos}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Lossless HEPH e2s<N> -> e2s<M> .rad repacker")
    ap.add_argument("inp")
    ap.add_argument("outp")
    ap.add_argument("--to-seg", type=int, required=True)
    ap.add_argument("--from-seg", type=int, default=None)
    args = ap.parse_args(argv)
    try:
        stats = repack(args.inp, args.outp, args.to_seg, args.from_seg)
    except (ValueError, OSError) as exc:
        print(f"heph_repack_seg: {exc}", file=sys.stderr)
        return 1
    print(f"heph_repack_seg: {args.inp} -> {args.outp} (to e2s{args.to_seg}): "
          f"{stats['heph_encodings']} HEPH encoding(s), "
          f"{stats['converted_exps_planes']} exps plane(s) converted, "
          f"file_bytes={stats['file_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
