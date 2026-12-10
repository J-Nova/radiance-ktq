#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42
# auto_release_gate.sh -- portable end-to-end SDK extraction + release gate pipeline.
#
# Automates the post-merge / pre-tag verification loop on a ROCm gfx1201 build host:
#   1. Pulls (or checks) stock stilldeadcode/radiance:<ver> and extracts /opt/radiance SDK.
#   2. Optionally serializes via flock on --lock-file.
#   3. Runs tools/release_oot.sh (verify_oot.sh, package_release.sh, smoke_docker_oot.sh, notes draft).
#   4. Optionally runs radisa binary ISA audit on packaged gfx1201 kernel plugins.
#   5. Writes a structured Markdown gate summary without creating tags or publishing releases.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_JSON="${SRC}/radiance-target.json"

DEFAULT_VER="$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["radiance_version"])' "$TARGET_JSON" 2>/dev/null || echo "2.8.0")"
VERSION=""
RADIANCE_VER="$DEFAULT_VER"
IMAGE=""
ARCH="linux-x86_64-gfx1201"
SDK_DIR=""
WORK_DIR=""
OUT_DIR=""
LOCK_FILE=""
RADISA_DIR=""
JOBS=""
PULL_IMAGE=1
DRY_RUN=0

usage() {
  cat <<EOF
Usage: auto_release_gate.sh --version <tag> [options]

Extract the stock Radiance SDK from Docker and run the full OOT verification,
packaging, Docker smoke, and optional radisa ISA audit pipeline without tagging.

Options:
  --version TAG         OOT release tag (e.g. ktq-${DEFAULT_VER}-r0.6.6) [required]
  --radiance-ver VER    Stock Radiance SemVer (default from radiance-target.json: ${DEFAULT_VER})
  --image IMAGE         Stock Radiance image (default: stilldeadcode/radiance:<radiance-ver>)
  --arch TAG            Archive arch tag (default: linux-x86_64-gfx1201)
  --sdk-dir DIR         Target directory for extracted /opt/radiance SDK
  --work-dir DIR        Build and staging work directory
  --out-dir DIR         Output directory for tarball, .sha256, notes, and gate report
  --lock-file PATH      Optional flock path to serialize concurrent builds
  --radisa-dir DIR      Optional path to radisa checkout containing run.sh for ISA audit
  --jobs N              Parallel build jobs (default: min(nproc, 24))
  --no-pull             Skip docker pull and use an already-local stock image
  --dry-run             Print planned commands without modifying files or running Docker
  -h, --help            Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)      [ "$#" -ge 2 ] || { echo "ERROR: --version requires a value" >&2; exit 2; }; VERSION="$2"; shift 2 ;;
    --radiance-ver) [ "$#" -ge 2 ] || { echo "ERROR: --radiance-ver requires a value" >&2; exit 2; }; RADIANCE_VER="$2"; shift 2 ;;
    --image)        [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }; IMAGE="$2"; shift 2 ;;
    --arch)         [ "$#" -ge 2 ] || { echo "ERROR: --arch requires a value" >&2; exit 2; }; ARCH="$2"; shift 2 ;;
    --sdk-dir)      [ "$#" -ge 2 ] || { echo "ERROR: --sdk-dir requires a value" >&2; exit 2; }; SDK_DIR="$2"; shift 2 ;;
    --work-dir)     [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }; WORK_DIR="$2"; shift 2 ;;
    --out-dir)      [ "$#" -ge 2 ] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --lock-file)    [ "$#" -ge 2 ] || { echo "ERROR: --lock-file requires a value" >&2; exit 2; }; LOCK_FILE="$2"; shift 2 ;;
    --radisa-dir)   [ "$#" -ge 2 ] || { echo "ERROR: --radisa-dir requires a value" >&2; exit 2; }; RADISA_DIR="$2"; shift 2 ;;
    --jobs)         [ "$#" -ge 2 ] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }; JOBS="$2"; shift 2 ;;
    --no-pull)      PULL_IMAGE=0; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$VERSION" ]; then
  echo "ERROR: --version is required (e.g. ktq-${RADIANCE_VER}-r0.6.6)" >&2
  exit 2
fi

if [ -z "$IMAGE" ]; then
  IMAGE="stilldeadcode/radiance:${RADIANCE_VER}"
fi

if [ -z "$JOBS" ]; then
  JOBS="$(nproc 2>/dev/null || echo 8)"
  if [ "$JOBS" -gt 24 ]; then JOBS=24; fi
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --jobs must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

if [ -z "$WORK_DIR" ]; then
  WORK_DIR="${TMPDIR:-/tmp}/auto-release-gate-${VERSION}"
fi
if [ -z "$SDK_DIR" ]; then
  SDK_DIR="${WORK_DIR}/radiance-sdk-${RADIANCE_VER}"
fi
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="${WORK_DIR}/out"
fi

PKG="radiance-ktq-${VERSION}-${ARCH}"
TARBALL="${OUT_DIR}/${PKG}.tar.gz"
REPORT="${OUT_DIR}/GATE_REPORT_${VERSION}.md"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] Release tag   : $VERSION"
  echo "[dry-run] Stock image   : $IMAGE (pull=$PULL_IMAGE)"
  echo "[dry-run] SDK dir       : $SDK_DIR"
  echo "[dry-run] Work dir      : $WORK_DIR"
  echo "[dry-run] Output dir    : $OUT_DIR"
  echo "[dry-run] Build jobs    : $JOBS"
  echo "[dry-run] Lock file     : ${LOCK_FILE:-none}"
  echo "[dry-run] radisa dir    : ${RADISA_DIR:-none}"
  echo "[dry-run] Planned steps:"
  if [ "$PULL_IMAGE" -eq 1 ]; then
    echo "  1. docker pull $IMAGE"
  fi
  echo "  2. Extract /opt/radiance from $IMAGE into $SDK_DIR (unique container name)"
  echo "  3. ${LOCK_FILE:+flock $LOCK_FILE }bash $SRC/tools/release_oot.sh --version $VERSION --prefix $SDK_DIR --image $IMAGE --arch $ARCH --jobs $JOBS --work-dir $WORK_DIR/release --out-dir $OUT_DIR"
  if [ -n "$RADISA_DIR" ]; then
    echo "  4. Unpack $TARBALL and run bash $RADISA_DIR/run.sh <unpacked/kernels> $SRC $WORK_DIR/radisa-out"
  fi
  echo "  5. Write structured gate summary to $REPORT (never tags or publishes)"
  exit 0
fi

mkdir -p "$WORK_DIR" "$OUT_DIR"

extract_sdk() {
  if [ "$PULL_IMAGE" -eq 1 ]; then
    echo "=== 1. Pulling stock image $IMAGE ==="
    docker pull "$IMAGE"
  fi
  if [ -f "$SDK_DIR/lib/cmake/radiance/radiance-config.cmake" ] || [ -f "$SDK_DIR/lib/cmake/radiance/radianceConfig.cmake" ]; then
    echo "=== 2. Reusing extracted SDK at $SDK_DIR ==="
    return 0
  fi
  echo "=== 2. Extracting /opt/radiance SDK from $IMAGE into $SDK_DIR ==="
  rm -rf "$SDK_DIR"
  mkdir -p "$SDK_DIR"
  local cname="ktq-sdk-extract-${RADIANCE_VER}-$$"
  trap 'docker rm -f "$cname" >/dev/null 2>&1 || true' RETURN
  docker create --name "$cname" "$IMAGE" >/dev/null
  docker export "$cname" | tar -xC "$SDK_DIR" --strip-components=2 opt/radiance
  docker rm -f "$cname" >/dev/null
}

run_pipeline() {
  extract_sdk

  echo "=== 3. Running tools/release_oot.sh (verify, package, Docker smoke, notes draft) ==="
  bash "$SRC/tools/release_oot.sh" \
    --version "$VERSION" \
    --prefix "$SDK_DIR" \
    --image "$IMAGE" \
    --arch "$ARCH" \
    --jobs "$JOBS" \
    --work-dir "$WORK_DIR/release" \
    --out-dir "$OUT_DIR"

  local radisa_status="skipped (--radisa-dir not provided)"
  if [ -n "$RADISA_DIR" ]; then
    echo "=== 4. Running radisa ISA audit on packaged gfx1201 kernels ==="
    local unpack="$WORK_DIR/radisa-unpack"
    local r_out="$WORK_DIR/radisa-out"
    rm -rf "$unpack" "$r_out"
    mkdir -p "$unpack"
    tar -xzf "$TARBALL" --strip-components=1 -C "$unpack"
    bash "$RADISA_DIR/run.sh" "$unpack/kernels" "$SRC" "$r_out"
    radisa_status="PASS (report in $r_out)"
  fi

  local sha
  sha="$(awk '{print $1}' "${TARBALL}.sha256")"
  local size_bytes
  size_bytes="$(stat -c '%s' "$TARBALL")"
  cat > "$REPORT" <<EOF
# Automated Release Gate Report: ${VERSION}

- **Stock Radiance image:** \`${IMAGE}\`
- **Arch tag:** \`${ARCH}\`
- **Tarball:** \`$(basename "$TARBALL")\` (\`${size_bytes}\` bytes)
- **SHA-256:** \`${sha}\`
- **verify_oot.sh + package_release.sh + smoke_docker_oot.sh:** PASS
- **radisa ISA audit:** ${radisa_status}
- **Release notes draft:** \`${OUT_DIR}/RELEASE_NOTES_${VERSION}.md\`

Ready for maintainer review and approval before tagging and publishing.
EOF
  echo "=== GATE REPORT WRITTEN: $REPORT ==="
  cat "$REPORT"
}

if [ -n "$LOCK_FILE" ]; then
  mkdir -p "$(dirname "$LOCK_FILE")"
  exec 9>"$LOCK_FILE"
  echo "Waiting for build lock: $LOCK_FILE"
  flock 9
  run_pipeline
else
  run_pipeline
fi
