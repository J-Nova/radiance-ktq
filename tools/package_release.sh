#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# package_release.sh: Package built radiance-ktq plugins into a release tarball,
# SHA-256 checksum file, and plugin-manifest.json.
#
# Usage:
#   bash tools/package_release.sh <radiance-home-overlay> <version> <arch-tag> <out-dir> [--channel <stable|experimental>] [--requires-core <flavor>] [--core-image <oci-ref>]
# Example:
#   bash tools/package_release.sh /tmp/oot-home ktq-2.13.0-r0.7.8 linux-x86_64-gfx1201 /tmp/release
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "usage: $0 <radiance-home-overlay> <version> <arch-tag> <out-dir> [--channel <stable|experimental>] [--requires-core <flavor>] [--core-image <oci-ref>]" >&2
  exit 2
fi

HOME_IN="$1"
VER="$2"
ARCH="$3"
OUT="$4"
shift 4

CHANNEL="stable"
REQUIRES_CORE="stock"
CORE_IMAGE=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --channel)
      [ "$#" -ge 2 ] || { echo "ERROR: --channel requires a value" >&2; exit 2; }
      CHANNEL="$2"
      shift 2
      ;;
    --requires-core)
      [ "$#" -ge 2 ] || { echo "ERROR: --requires-core requires a value" >&2; exit 2; }
      REQUIRES_CORE="$2"
      shift 2
      ;;
    --core-image)
      [ "$#" -ge 2 ] || { echo "ERROR: --core-image requires a value" >&2; exit 2; }
      CORE_IMAGE="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SRC="$(cd "$(dirname "$0")/.." && pwd)"

VER_STEM="${VER#ktq-}"
PKG="radiance-ktq-${VER_STEM}-${ARCH}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/$PKG"/{kernels,architectures,quantizers,examples,docs,LICENSES}
mkdir -p "$OUT"

# Copy only our 24 OOT plugins (never bundle stock libref.so / libr4d.so / libavx.so / libquant.so).
# Fail fast if any required plugin is missing so we never ship an incomplete release tarball.
for rel in \
  kernels/ktqi.so \
  kernels/libr4d_hy4flash.so \
  kernels/libr4d_ricursive.so \
  kernels/libr4d_qwen4moe.so \
  kernels/libr4d_qwen4_prefill.so \
  kernels/libr4d_bailing.so \
  kernels/libr4d_deepseek41.so \
  kernels/libr4d_museglimmer.so \
  kernels/libr4d_nemochonk.so \
  kernels/ktqi_heph.so \
  kernels/libr4d_gemma4.so \
  quantizers/ktqquant.so \
  architectures/qwen35_ktq.so \
  architectures/qwen4_ktq.so \
  architectures/gemma4_ktq.so \
  architectures/bailing_ktq.so \
  architectures/nemotronh_ktq.so \
  architectures/nemotron35_embed_ktq.so \
  architectures/nemotron35_decision_ktq.so \
  architectures/hyv4flash_ktq.so \
  architectures/ricursive_ktq.so \
  architectures/deepseek41_ktq.so \
  architectures/museglimmer_ktq.so \
  architectures/nemochonk_ktq.so; do
  if [ ! -f "$HOME_IN/$rel" ]; then
    echo "ERROR: required OOT plugin missing from $HOME_IN: $rel" >&2
    exit 1
  fi
  cp -aL "$HOME_IN/$rel" "$STAGE/$PKG/$rel"
done

cp -a "$SRC/README.md" "$SRC/CHANGELOG.md" "$SRC/CONTRIBUTORS.md" "$SRC/LICENSE" "$SRC/NOTICE" "$STAGE/$PKG/"
if [ -d "$SRC/examples" ]; then
  cp -a "$SRC/examples/." "$STAGE/$PKG/examples/"
fi
if [ -d "$SRC/docs" ]; then
  find "$SRC/docs" -maxdepth 1 -type f -name '*.md' -exec cp -a {} "$STAGE/$PKG/docs/" \;
fi
if [ -d "$SRC/LICENSES" ]; then
  cp -a "$SRC/LICENSES/." "$STAGE/$PKG/LICENSES/"
fi

TARBALL="$OUT/${PKG}.tar.gz"
tar -C "$STAGE" -czf "$TARBALL" "$PKG"
(
  cd "$OUT"
  sha256sum "${PKG}.tar.gz" > "${PKG}.tar.gz.sha256"
)

MANIFEST="$OUT/plugin-manifest.json"
MANIFEST_ARGS=(
  --repo "$SRC"
  --version "$VER"
  --tarball "$TARBALL"
  --sha256 "${TARBALL}.sha256"
  --arch "$ARCH"
  --channel "$CHANNEL"
  --requires-core "$REQUIRES_CORE"
  --out "$MANIFEST"
)
if [ -n "$CORE_IMAGE" ]; then
  MANIFEST_ARGS+=(--core-image "$CORE_IMAGE")
fi
if [ -f "$MANIFEST" ]; then
  MANIFEST_ARGS+=(--merge-into "$MANIFEST")
fi
python3 -B "$SRC/tools/generate_plugin_manifest.py" "${MANIFEST_ARGS[@]}"

echo "Packaged: $TARBALL"
tar -tzf "$TARBALL"
cat "$OUT/${PKG}.tar.gz.sha256"
echo "Manifest: $MANIFEST"
