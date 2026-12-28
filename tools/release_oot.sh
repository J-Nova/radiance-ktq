#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# release_oot.sh: Run OOT release verification, packaging, smoke tests, and notes draft.
#
# Orchestrates:
#   1. tools/verify_oot.sh      (full Release build, host/claim tests, rad-info, rad-schemas, chain/spill audits, isolated builds)
#   2. tools/package_release.sh (drop-in 24-plugin .tar.gz, .sha256, and plugin-manifest.json)
#   3. tools/smoke_docker_oot.sh --tarball (bind-mount and Dockerfile.overlay on unmodified stock image)
#   4. tools/release_notes_draft.py (contributor attribution and structured release notes draft)
#
# Never creates git tags or publishes releases automatically. Review artifacts before tagging.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX=""
VERSION=""
ARCH="linux-x86_64-gfx1201"
IMAGE="stilldeadcode/radiance:2.14.0"
WORK_DIR=""
OUT_DIR=""
PREV_TAG=""
NOTES_OUT=""
NOTES_OUT_EXPLICIT=0
JOBS=""
DRY_RUN=0
EXTRA_CMAKE=()

usage() {
  cat <<'EOF'
Usage: release_oot.sh --version <tag> [options] [-- <extra-cmake-args...>]

Prepare and verify a radiance-ktq release tarball without pushing tags or publishing.

Options:
  --version TAG      Release version tag (e.g. ktq-2.14.0-r0.7.8) [required]
  --prefix DIR       Installed Radiance ABI 54 SDK prefix [required for live run]
  --arch TAG         Release archive arch tag (default: linux-x86_64-gfx1201)
  --image IMAGE      Stock Radiance image for smoke tests (default: stilldeadcode/radiance:2.14.0)
  --work-dir DIR     Temporary build/staging directory (default: ${TMPDIR:-/tmp}/release-oot-<version>)
  --out-dir DIR      Output directory for tarball, .sha256, and notes draft (default: <work-dir>/out)
  --prev-tag TAG     Previous git tag for contributor/changelog range (default: latest ktq-* or exl3-* tag)
  --notes-out FILE   Path for generated release notes draft (default: <out-dir>/RELEASE_NOTES_<version>.md)
  --jobs N           Parallel build jobs (default: min(nproc, 12))
  --dry-run          Validate options, print planned commands, and generate notes draft without building
  -h, --help         Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "ERROR: --version requires a value" >&2; exit 2; }
      VERSION="$2"; shift 2 ;;
    --prefix)
      [ "$#" -ge 2 ] || { echo "ERROR: --prefix requires a value" >&2; exit 2; }
      PREFIX="$2"; shift 2 ;;
    --arch)
      [ "$#" -ge 2 ] || { echo "ERROR: --arch requires a value" >&2; exit 2; }
      ARCH="$2"; shift 2 ;;
    --image)
      [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }
      IMAGE="$2"; shift 2 ;;
    --work-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }
      WORK_DIR="$2"; shift 2 ;;
    --out-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"; shift 2 ;;
    --prev-tag)
      [ "$#" -ge 2 ] || { echo "ERROR: --prev-tag requires a value" >&2; exit 2; }
      PREV_TAG="$2"; shift 2 ;;
    --notes-out)
      [ "$#" -ge 2 ] || { echo "ERROR: --notes-out requires a value" >&2; exit 2; }
      NOTES_OUT="$2"; NOTES_OUT_EXPLICIT=1; shift 2 ;;
    --jobs)
      [ "$#" -ge 2 ] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }
      JOBS="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    --)
      shift
      EXTRA_CMAKE=("$@")
      break ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [ -z "$VERSION" ]; then
  echo "ERROR: --version is required (e.g. ktq-2.14.0-r0.7.8)" >&2
  usage >&2
  exit 2
fi

if [ -z "$JOBS" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 12 ]; then JOBS=12; fi
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --jobs must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

if [ -z "$WORK_DIR" ]; then
  WORK_DIR="${TMPDIR:-/tmp}/release-oot-${VERSION}"
fi
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="${WORK_DIR}/out"
fi
if [ -z "$NOTES_OUT" ]; then
  NOTES_OUT="${OUT_DIR}/RELEASE_NOTES_${VERSION}.md"
fi

VERSION_STEM="${VERSION#ktq-}"
PKG="radiance-ktq-${VERSION_STEM}-${ARCH}"
TARBALL="${OUT_DIR}/${PKG}.tar.gz"

if [ "$DRY_RUN" -eq 1 ]; then
  DISP_PREFIX="${PREFIX:-<radiance-sdk-prefix>}"
  echo "[dry-run] Release version: $VERSION"
  echo "[dry-run] Target arch tag: $ARCH"
  echo "[dry-run] Target stock image: $IMAGE"
  echo "[dry-run] Build jobs: $JOBS"
  echo "[dry-run] Work dir: $WORK_DIR"
  echo "[dry-run] Output dir: $OUT_DIR"
  echo "[dry-run] Planned steps:"
  echo "  1. JOBS=$JOBS bash $SRC/tools/verify_oot.sh $DISP_PREFIX $WORK_DIR/verify ${EXTRA_CMAKE[*]:-}"
  echo "  2. bash $SRC/tools/package_release.sh $WORK_DIR/verify/home $VERSION $ARCH $OUT_DIR"
  echo "  3. bash $SRC/tools/smoke_docker_oot.sh --tarball $TARBALL --image $IMAGE --work-dir $WORK_DIR/smoke"
  echo "  4. python3 -B $SRC/tools/release_notes_draft.py --repo $SRC --version $VERSION --arch $ARCH --image $IMAGE ${PREV_TAG:+--prev-tag $PREV_TAG}"
  if [ "$NOTES_OUT_EXPLICIT" -eq 1 ]; then
    python3 -B "$SRC/tools/release_notes_draft.py" \
      --repo "$SRC" --version "$VERSION" --arch "$ARCH" --image "$IMAGE" \
      ${PREV_TAG:+--prev-tag "$PREV_TAG"} --out "$NOTES_OUT"
  else
    echo "[dry-run] Release notes preview:"
    python3 -B "$SRC/tools/release_notes_draft.py" \
      --repo "$SRC" --version "$VERSION" --arch "$ARCH" --image "$IMAGE" \
      ${PREV_TAG:+--prev-tag "$PREV_TAG"}
  fi
  exit 0
fi

if [ -z "$PREFIX" ] || [ ! -d "$PREFIX" ]; then
  echo "ERROR: --prefix must point to an existing Radiance SDK prefix (got '$PREFIX')" >&2
  exit 2
fi

mkdir -p "$WORK_DIR" "$OUT_DIR"

echo "=== 1. Verify full + isolated builds, tests, schemas, and chain audit ==="
JOBS="$JOBS" bash "$SRC/tools/verify_oot.sh" "$PREFIX" "$WORK_DIR/verify" "${EXTRA_CMAKE[@]}"

echo "=== 2. Package release tarball and SHA256SUMS ==="
bash "$SRC/tools/package_release.sh" "$WORK_DIR/verify/home" "$VERSION" "$ARCH" "$OUT_DIR"

echo "=== 3. Smoke-test release tarball against stock $IMAGE ==="
mkdir -p "$WORK_DIR/smoke"
bash "$SRC/tools/smoke_docker_oot.sh" \
  --tarball "$TARBALL" \
  --image "$IMAGE" \
  --work-dir "$WORK_DIR/smoke"

echo "=== 4. Generate release notes draft with contributor attribution ==="
python3 -B "$SRC/tools/release_notes_draft.py" \
  --repo "$SRC" \
  --version "$VERSION" \
  --arch "$ARCH" \
  --image "$IMAGE" \
  ${PREV_TAG:+--prev-tag "$PREV_TAG"} \
  --out "$NOTES_OUT"

echo "=== RELEASE ARTIFACTS READY ==="
ls -lh "$TARBALL" "${TARBALL}.sha256" "$OUT_DIR/plugin-manifest.json" "$NOTES_OUT"
echo "Review the tarball, checksum, manifest, and $NOTES_OUT before creating any git tag or publishing."
