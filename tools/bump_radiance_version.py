#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Keep the target Radiance version and plugin ABI synced across the repository.

Reads radiance-target.json as the single source of truth.
- --check verifies that CMake, Dockerfiles, CI workflows, templates, and scripts match.
- --version X.Y.Z --abi N updates all tracked target files in one pass.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def load_target(root: Path) -> dict:
    path = root / "radiance-target.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    ver = str(data.get("radiance_version", "")).strip()
    abi = int(data.get("radiance_abi", 0))
    if not SEMVER_RE.match(ver):
        raise ValueError(f"{path}: invalid radiance_version {ver!r}")
    if abi <= 0:
        raise ValueError(f"{path}: invalid radiance_abi {abi!r}")
    return data


def _file_rules(ver: str, abi: int) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return ordered (relpath, [(regex_pattern, replacement), ...]) sync rules."""
    img = f"stilldeadcode/radiance:{ver}"
    return [
        (
            "CMakeLists.txt",
            [
                (r"(?m)^(find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(?m)^(ktq_require_abi\()\d+(\))$", rf"\g<1>{abi}\g<2>"),
                (r"(?m)^(# radiance-ktq -- standalone out-of-tree KTQ plugins for Radiance v)\d+\.\d+\.\d+( \(plugin ABI )\d+(\)\.)" , rf"\g<1>{ver}\g<2>{abi}\g<3>"),
                (r"(?m)^(# Builds against an installed Radiance v)\d+\.\d+\.\d+( SDK prefix)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            "cmake/KtqOotHelpers.cmake",
            [
                (r'(?m)^(set\(KTQ_RADIANCE_VERSION ")\d+\.\d+\.\d+("\))$', rf"\g<1>{ver}\g<2>"),
                (r"(?m)^(set\(KTQ_RADIANCE_ABI )\d+(\))$", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_bailing/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(installed Radiance ABI )\d+( SDK)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_deepseek41/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_hy4flash/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_qwen4moe/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_qwen4_prefill/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_ricursive/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(installed Radiance ABI )\d+( SDK)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_museglimmer/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_gemma4/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/museglimmer_ktq/CMakeLists.txt",
            [
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/libr4d_nemochonk/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/ktqi_heph/CMakeLists.txt",
            [
                (r"(?m)^(\s*find_package\(radiance )\d+( REQUIRED\))$", rf"\g<1>{abi}\g<2>"),
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "plugins/nemochonk_ktq/CMakeLists.txt",
            [
                (r"(\(ABI )\d+(\)\.)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "Dockerfile.build",
            [
                (r"(?m)^(ARG BUILDER_IMAGE=radiance-sdk:v)\d+\.\d+\.\d+$", rf"\g<1>{ver}"),
                (r"(?m)^(ARG RADIANCE_IMAGE=stilldeadcode/radiance:)\d+\.\d+\.\d+$", rf"\g<1>{ver}"),
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(Radiance v)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(radiance-v)\d+\.\d+\.\d+(-sdk-image)", rf"\g<1>{ver}\g<2>"),
                (r"(radiance-ktq:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
            ],
        ),
        (
            "Dockerfile.overlay",
            [
                (r"(?m)^(ARG RADIANCE_IMAGE=stilldeadcode/radiance:)\d+\.\d+\.\d+$", rf"\g<1>{ver}"),
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(radiance-ktq:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(ktq-)\d+\.\d+\.\d+(-r\d+\.\d+\.\d+)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            "install.sh",
            [
                (r"(stock Radiance v)\d+\.\d+\.\d+( \(ABI )\d+(\)\.)", rf"\g<1>{ver}\g<2>{abi}\g<3>"),
                (r"(Installed Radiance v)\d+\.\d+\.\d+( SDK prefix)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            ".forgejo/workflows/ci.yml",
            [
                (r"(Radiance v)\d+\.\d+\.\d+( ABI )\d+", rf"\g<1>{ver}\g<2>{abi}"),
                (r"(Radiance v)\d+\.\d+\.\d+( via rad-schemas)", rf"\g<1>{ver}\g<2>"),
                (r"(git clone --depth 1 --branch v)\d+\.\d+\.\d+( https://git\.radiance\.stilldeadco\.de/radiance/radiance-ro\.git)", rf"\g<1>{ver}\g<2>"),
                (r"(ktq-)\d+\.\d+\.\d+(-r\d+\.\d+\.\d+-ci)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            ".gitea/PULL_REQUEST_TEMPLATE.md",
            [
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
            ],
        ),
        (
            ".gitea/ISSUE_TEMPLATE/bug_report.md",
            [
                (r"(for example `v)\d+\.\d+\.\d+(`, ABI )\d+", rf"\g<1>{ver}\g<2>{abi}"),
                (r"(ktq-)\d+\.\d+\.\d+(-r\d+\.\d+\.\d+)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            "tools/auto_release_gate.sh",
            [
                (r'(2>/dev/null \|\| echo ")\d+\.\d+\.\d+("\))', rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            "tools/verify_oot.sh",
            [
                (r"(Radiance ABI )\d+( SDK prefix)", rf"\g<1>{abi}\g<2>"),
            ],
        ),
        (
            "tools/smoke_docker_oot.sh",
            [
                (r'(?m)^(IMAGE=")stilldeadcode/radiance:\d+\.\d+\.\d+(")$', rf"\g<1>{img}\g<2>"),
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(Stock Radiance v)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
            ],
        ),
        (
            "tools/release_oot.sh",
            [
                (r'(?m)^(IMAGE=")stilldeadcode/radiance:\d+\.\d+\.\d+(")$', rf"\g<1>{img}\g<2>"),
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
                (r"(Installed Radiance ABI )\d+( SDK prefix)", rf"\g<1>{abi}\g<2>"),
                (r"(ktq-)\d+\.\d+\.\d+(-r\d+\.\d+\.\d+)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
        (
            "tools/release_notes_draft.py",
            [
                (r'(radiance_image: str = ")stilldeadcode/radiance:\d+\.\d+\.\d+(")', rf"\g<1>{img}\g<2>"),
                (r'("--image", default=")stilldeadcode/radiance:\d+\.\d+\.\d+(")', rf"\g<1>{img}\g<2>"),
            ],
        ),
        (
            "tools/gpu_gate_oot.sh",
            [
                (r'(?m)^(IMAGE=")stilldeadcode/radiance:\d+\.\d+\.\d+(")$', rf"\g<1>{img}\g<2>"),
                (r"(stilldeadcode/radiance:)\d+\.\d+\.\d+", rf"\g<1>{ver}"),
            ],
        ),
        (
            "tools/validate_ci_configs.py",
            [
                (r"(stock Radiance v)\d+\.\d+\.\d+( allowed YAML keys)", rf"\g<1>{ver}\g<2>"),
            ],
        ),
    ]


def apply_bump(root: Path, ver: str, abi: int, *, dry_run: bool = False, check_only: bool = False) -> list[str]:
    """Return list of relative file paths that differ from (ver, abi).

    When check_only=False and dry_run=False, writes updated contents in place.
    """
    changed: list[str] = []

    target_path = root / "radiance-target.json"
    if target_path.is_file():
        data = json.loads(target_path.read_text(encoding="utf-8"))
        new_data = dict(data)
        new_data["radiance_version"] = ver
        new_data["radiance_abi"] = abi
        new_data["radiance_image"] = f"stilldeadcode/radiance:{ver}"
        rendered = json.dumps(new_data, indent=2) + "\n"
        old = target_path.read_text(encoding="utf-8")
        if rendered != old:
            changed.append("radiance-target.json")
            if not dry_run and not check_only:
                target_path.write_text(rendered, encoding="utf-8")

    for relpath, patterns in _file_rules(ver, abi):
        fpath = root / relpath
        if not fpath.is_file():
            continue
        old = fpath.read_text(encoding="utf-8")
        cur = old
        for pat, repl in patterns:
            cur = re.sub(pat, repl, cur)
        if cur != old:
            changed.append(relpath)
            if not dry_run and not check_only:
                fpath.write_text(cur, encoding="utf-8")

    return changed


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Sync or check Radiance target version and plugin ABI across radiance-ktq."
    )
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--version", default="", help="Target Radiance SemVer (e.g. 2.13.0)")
    ap.add_argument("--abi", type=int, default=0, help="Target Radiance plugin ABI integer (e.g. 53)")
    ap.add_argument("--check", action="store_true", help="Verify all files match radiance-target.json")
    ap.add_argument("--dry-run", action="store_true", help="Show files that would change without editing")
    args = ap.parse_args(argv[1:])

    root = Path(args.repo).resolve()
    if args.check:
        target = load_target(root)
        ver = str(target["radiance_version"])
        abi = int(target["radiance_abi"])
        drifted = apply_bump(root, ver, abi, check_only=True)
        if drifted:
            print(
                f"ERROR: Radiance target drift detected vs radiance-target.json (v{ver} / ABI {abi}):",
                file=sys.stderr,
            )
            for rel in drifted:
                print(f"  - {rel}", file=sys.stderr)
            print(
                f"Run: python3 tools/bump_radiance_version.py --version {ver} --abi {abi}",
                file=sys.stderr,
            )
            return 1
        print(f"RADIANCE TARGET SYNC OK: v{ver} (ABI {abi}, stilldeadcode/radiance:{ver})")
        return 0

    if not args.version or args.abi <= 0:
        print("ERROR: --version X.Y.Z and --abi N are required (or pass --check)", file=sys.stderr)
        return 2
    if not SEMVER_RE.match(args.version):
        print(f"ERROR: invalid --version {args.version!r} (expected X.Y.Z)", file=sys.stderr)
        return 2

    changed = apply_bump(root, args.version, args.abi, dry_run=args.dry_run)
    mode = "[dry-run] Would update" if args.dry_run else "Updated"
    if changed:
        print(f"{mode} {len(changed)} file(s) to Radiance v{args.version} (ABI {args.abi}):")
        for rel in changed:
            print(f"  - {rel}")
    else:
        print(f"All tracked files already match Radiance v{args.version} (ABI {args.abi}).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
