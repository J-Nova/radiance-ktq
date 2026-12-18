#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""generate_plugin_manifest.py -- generate and validate plugin-manifest.json for release assets.

Inspects a packaged radiance-ktq release tarball plus radiance-target.json and writes a
schema_version=1 plugin-manifest.json file compatible with radup. Supports merging
multiple architecture/GPU assets into one release manifest via --merge-into.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = 1
DEFAULT_NAME = "radiance-ktq"
DEFAULT_REPO_URL = "https://codeberg.org/keptn42/radiance-ktq"
DEFAULT_LICENSE = "Apache-2.0"
DEFAULT_REQUIRES_CORE = "stock"
DEFAULT_CHANNEL = "stable"
VALID_CHANNELS = frozenset({"stable", "experimental"})

STOCK_PLUGINS = frozenset({
    "kernels/libr4d.so",
    "kernels/libref.so",
    "kernels/libavx.so",
    "kernels/libgeneric.so",
    "kernels/libhalo.so",
    "kernels/libr3d.so",
    "kernels/spechub.so",
    "kernels/glm.so",
    "quantizers/libquant.so",
})

ARCH_TAG_RE = re.compile(r"^(linux|darwin|windows)-([A-Za-z0-9_]+)-([A-Za-z0-9_.-]+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Compatibility expansions for known AMD RDNA / CDNA GPU target tags.
GPU_TARGET_ALIASES: dict[str, list[str]] = {
    "gfx1201": ["gfx1201", "gfx1200", "gfx12-generic"],
    "gfx1200": ["gfx1200", "gfx1201", "gfx12-generic"],
    "gfx12-generic": ["gfx12-generic", "gfx1201", "gfx1200"],
    "host": ["host"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_arch_tag(arch_tag: str) -> tuple[str, str, list[str]]:
    """Parse '<os>-<arch>-<gpu>' into (os, arch, gpu_targets)."""
    m = ARCH_TAG_RE.match(arch_tag.strip())
    if not m:
        raise ValueError(
            f"invalid arch tag '{arch_tag}' (expected '<os>-<arch>-<target>', e.g. linux-x86_64-gfx1201)"
        )
    os_name, cpu_arch, gpu = m.group(1), m.group(2), m.group(3)
    gpu_targets = list(GPU_TARGET_ALIASES.get(gpu, [gpu]))
    return os_name, cpu_arch, gpu_targets


def inspect_tarball_provides(tarball_path: Path) -> dict[str, list[str]]:
    """Scan a .tar.gz release archive and return sorted provides.{kernels,architectures,quantizers}."""
    provides: dict[str, set[str]] = {
        "kernels": set(),
        "architectures": set(),
        "quantizers": set(),
    }
    with tarfile.open(tarball_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = [p for p in member.name.replace("\\", "/").split("/") if p and p != "."]
            if len(parts) < 2:
                continue
            # Support both '<pkg>/<kind>/<name>.so' and '<kind>/<name>.so'.
            kind, fname = parts[-2], parts[-1]
            if kind not in provides or not fname.endswith(".so"):
                continue
            rel = f"{kind}/{fname}"
            if rel in STOCK_PLUGINS:
                raise ValueError(f"stock Radiance plugin must not be bundled in OOT tarball: {rel}")
            provides[kind].add(fname[:-3])

    total = sum(len(v) for v in provides.values())
    if total == 0:
        raise ValueError(f"no .so plugins found inside tarball: {tarball_path}")
    return {k: sorted(v) for k, v in provides.items()}


def load_radiance_target(repo: Path) -> tuple[str, int]:
    target_path = repo / "radiance-target.json"
    data = json.loads(target_path.read_text(encoding="utf-8"))
    ver = str(data.get("radiance_version", "")).strip()
    abi = int(data.get("radiance_abi", 0))
    if not ver or abi <= 0:
        raise ValueError(f"invalid radiance-target.json at {target_path}")
    return ver, abi


def build_asset_entry(
    tarball_path: Path,
    *,
    arch_tag: str,
    sha256_path: Path | None = None,
    gpu_targets: list[str] | None = None,
    requires_core: str = DEFAULT_REQUIRES_CORE,
    core_image: str = "",
) -> dict:
    if not tarball_path.is_file():
        raise FileNotFoundError(f"tarball not found: {tarball_path}")

    os_name, cpu_arch, default_gpus = parse_arch_tag(arch_tag)
    resolved_gpus = list(gpu_targets) if gpu_targets else default_gpus
    if not resolved_gpus:
        raise ValueError("gpu_targets must contain at least one target")

    actual_sha = sha256_file(tarball_path)
    if sha256_path is not None and sha256_path.is_file():
        line = sha256_path.read_text(encoding="utf-8").strip()
        recorded = line.split()[0] if line else ""
        if recorded != actual_sha:
            raise ValueError(
                f"SHA-256 mismatch between {tarball_path.name} ({actual_sha[:16]}...) "
                f"and {sha256_path.name} ({recorded[:16]}...)"
            )

    provides = inspect_tarball_provides(tarball_path)
    entry = {
        "filename": tarball_path.name,
        "os": os_name,
        "arch": cpu_arch,
        "gpu_targets": resolved_gpus,
        "size_bytes": tarball_path.stat().st_size,
        "sha256": actual_sha,
        "requires_core": (requires_core or DEFAULT_REQUIRES_CORE).strip(),
        "provides": provides,
    }
    if core_image and core_image.strip():
        entry["core_image"] = core_image.strip()
    return entry


def validate_manifest(
    manifest: dict,
    *,
    expected_radiance_version: str | None = None,
    expected_radiance_abi: int | None = None,
    expected_tarball_name: str | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    """Validate a plugin-manifest.json dictionary and return a list of error strings."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"]

    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION} (got {manifest.get('schema_version')!r})")

    for field in ("name", "version", "repository", "license", "radiance_version"):
        val = manifest.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or empty string field '{field}'")

    abi = manifest.get("radiance_abi")
    if not isinstance(abi, int) or isinstance(abi, bool) or abi <= 0:
        errors.append(f"radiance_abi must be a positive integer (got {abi!r})")

    channel = manifest.get("channel")
    if channel is not None and (not isinstance(channel, str) or channel not in VALID_CHANNELS):
        errors.append(f"channel must be one of {sorted(VALID_CHANNELS)} (got {channel!r})")

    if expected_radiance_version and manifest.get("radiance_version") != expected_radiance_version:
        errors.append(
            f"radiance_version mismatch: manifest={manifest.get('radiance_version')!r} "
            f"expected={expected_radiance_version!r}"
        )
    if expected_radiance_abi is not None and abi != expected_radiance_abi:
        errors.append(f"radiance_abi mismatch: manifest={abi!r} expected={expected_radiance_abi!r}")

    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        errors.append("assets must be a non-empty list")
        return errors

    seen_files: set[str] = set()
    matched_tarball = False
    for idx, asset in enumerate(assets):
        prefix = f"assets[{idx}]"
        if not isinstance(asset, dict):
            errors.append(f"{prefix}: must be a JSON object")
            continue
        fname = asset.get("filename")
        if not isinstance(fname, str) or not fname.strip() or "/" in fname or "\\" in fname:
            errors.append(f"{prefix}.filename: must be a plain filename")
            continue
        if fname in seen_files:
            errors.append(f"{prefix}.filename: duplicate asset '{fname}'")
        seen_files.add(fname)

        for sf in ("os", "arch", "requires_core"):
            if not isinstance(asset.get(sf), str) or not asset[sf].strip():
                errors.append(f"{prefix}.{sf}: must be a non-empty string")

        ci = asset.get("core_image")
        if ci is not None and (not isinstance(ci, str) or not ci.strip()):
            errors.append(f"{prefix}.core_image: must be a non-empty string when present")

        gpus = asset.get("gpu_targets")
        if not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) and g.strip() for g in gpus):
            errors.append(f"{prefix}.gpu_targets: must be a non-empty list of strings")

        sha = asset.get("sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            errors.append(f"{prefix}.sha256: must be 64 lowercase hex characters")

        sz = asset.get("size_bytes")
        if sz is not None and (not isinstance(sz, int) or isinstance(sz, bool) or sz <= 0):
            errors.append(f"{prefix}.size_bytes: must be a positive integer")

        prov = asset.get("provides")
        if not isinstance(prov, dict):
            errors.append(f"{prefix}.provides: must be a JSON object")
        else:
            total = 0
            for cat in ("kernels", "architectures", "quantizers"):
                lst = prov.get(cat, [])
                if not isinstance(lst, list) or not all(isinstance(x, str) and x.strip() for x in lst):
                    errors.append(f"{prefix}.provides.{cat}: must be a list of non-empty strings")
                else:
                    total += len(lst)
            if total == 0:
                errors.append(f"{prefix}.provides: must declare at least one plugin")

        if expected_tarball_name and fname == expected_tarball_name:
            matched_tarball = True
            if expected_sha256 and sha != expected_sha256:
                errors.append(
                    f"{prefix}.sha256 does not match tarball {expected_tarball_name}: "
                    f"manifest={str(sha)[:16]}... actual={expected_sha256[:16]}..."
                )

    if expected_tarball_name and not matched_tarball:
        errors.append(f"manifest has no asset entry for '{expected_tarball_name}'")

    return errors


def build_manifest(
    *,
    repo: Path,
    version: str,
    tarball_path: Path,
    arch_tag: str,
    sha256_path: Path | None = None,
    name: str = DEFAULT_NAME,
    repo_url: str = DEFAULT_REPO_URL,
    license_id: str = DEFAULT_LICENSE,
    channel: str = DEFAULT_CHANNEL,
    requires_core: str = DEFAULT_REQUIRES_CORE,
    core_image: str = "",
    gpu_targets: list[str] | None = None,
    existing_manifest: dict | None = None,
) -> dict:
    rad_ver, rad_abi = load_radiance_target(repo)
    resolved_channel = (channel or DEFAULT_CHANNEL).strip()
    if resolved_channel not in VALID_CHANNELS:
        raise ValueError(f"invalid channel '{resolved_channel}' (expected one of {sorted(VALID_CHANNELS)})")
    asset = build_asset_entry(
        tarball_path,
        arch_tag=arch_tag,
        sha256_path=sha256_path,
        gpu_targets=gpu_targets,
        requires_core=requires_core,
        core_image=core_image,
    )

    if existing_manifest is not None:
        errs = validate_manifest(
            existing_manifest,
            expected_radiance_version=rad_ver,
            expected_radiance_abi=rad_abi,
        )
        if errs:
            raise ValueError("cannot merge into invalid manifest: " + "; ".join(errs))
        if existing_manifest.get("version") != version:
            raise ValueError(
                f"cannot merge version '{version}' into manifest for '{existing_manifest.get('version')}'"
            )
        assets = [a for a in existing_manifest["assets"] if a.get("filename") != asset["filename"]]
        assets.append(asset)
        assets.sort(key=lambda a: a["filename"])
        manifest = dict(existing_manifest)
        if "channel" not in manifest:
            manifest["channel"] = resolved_channel
        manifest["assets"] = assets
    else:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "name": name,
            "version": version,
            "channel": resolved_channel,
            "repository": repo_url,
            "license": license_id,
            "radiance_version": rad_ver,
            "radiance_abi": rad_abi,
            "assets": [asset],
        }

    errs = validate_manifest(
        manifest,
        expected_radiance_version=rad_ver,
        expected_radiance_abi=rad_abi,
        expected_tarball_name=tarball_path.name,
        expected_sha256=asset["sha256"],
    )
    if errs:
        raise ValueError("generated manifest failed validation: " + "; ".join(errs))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate or validate plugin-manifest.json for radiance-ktq releases."
    )
    ap.add_argument("--repo", default=str(REPO_ROOT), help="Repository root containing radiance-target.json")
    ap.add_argument("--version", default="", help="Release version tag (e.g. ktq-2.9.0-r0.6.7)")
    ap.add_argument("--tarball", default="", help="Path to packaged .tar.gz archive")
    ap.add_argument("--sha256", default="", help="Optional path to .tar.gz.sha256 checksum file")
    ap.add_argument("--arch", default="linux-x86_64-gfx1201", help="Archive arch tag (<os>-<arch>-<gpu>)")
    ap.add_argument("--gpu-targets", default="", help="Optional comma-separated GPU target overrides")
    ap.add_argument("--channel", default=DEFAULT_CHANNEL, choices=sorted(VALID_CHANNELS), help="Release channel (stable or experimental)")
    ap.add_argument("--requires-core", default=DEFAULT_REQUIRES_CORE, help="Core requirement (default: stock)")
    ap.add_argument("--core-image", default="", help="Optional OCI core image reference for non-stock flavors")
    ap.add_argument("--name", default=DEFAULT_NAME, help="Plugin package name")
    ap.add_argument("--repository", default=DEFAULT_REPO_URL, help="Canonical repository URL")
    ap.add_argument("--license", default=DEFAULT_LICENSE, help="SPDX license identifier")
    ap.add_argument("--merge-into", default="", help="Existing plugin-manifest.json to merge asset into")
    ap.add_argument("--out", default="", help="Output path for plugin-manifest.json")
    ap.add_argument("--validate", default="", help="Validate an existing plugin-manifest.json and exit")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()

    if args.validate:
        mpath = Path(args.validate).resolve()
        try:
            rad_ver, rad_abi = load_radiance_target(repo)
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        tb_name = Path(args.tarball).name if args.tarball else None
        tb_sha = sha256_file(Path(args.tarball).resolve()) if args.tarball else None
        errs = validate_manifest(
            manifest,
            expected_radiance_version=rad_ver,
            expected_radiance_abi=rad_abi,
            expected_tarball_name=tb_name,
            expected_sha256=tb_sha,
        )
        if errs:
            for e in errs:
                print(f"MANIFEST ERROR: {e}", file=sys.stderr)
            return 1
        print(f"MANIFEST OK: {mpath} ({len(manifest['assets'])} asset(s), ABI {rad_abi})")
        return 0

    if not args.version or not args.tarball:
        print("ERROR: --version and --tarball are required unless --validate is used", file=sys.stderr)
        return 2

    tarball_path = Path(args.tarball).resolve()
    sha_path = Path(args.sha256).resolve() if args.sha256 else Path(f"{tarball_path}.sha256")
    if not sha_path.is_file():
        sha_path = None

    gpu_list = [g.strip() for g in args.gpu_targets.split(",") if g.strip()] if args.gpu_targets else None
    existing = None
    if args.merge_into:
        mp = Path(args.merge_into).resolve()
        if mp.is_file():
            existing = json.loads(mp.read_text(encoding="utf-8"))

    try:
        manifest = build_manifest(
            repo=repo,
            version=args.version,
            tarball_path=tarball_path,
            arch_tag=args.arch,
            sha256_path=sha_path,
            name=args.name,
            repo_url=args.repository,
            license_id=args.license,
            channel=args.channel,
            requires_core=args.requires_core,
            core_image=args.core_image,
            gpu_targets=gpu_list,
            existing_manifest=existing,
        )
    except (OSError, ValueError, tarfile.TarError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    if args.out:
        out_path = Path(args.out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Manifest written: {out_path}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
