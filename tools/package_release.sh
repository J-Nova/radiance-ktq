#!/usr/bin/env bash
# package_release.sh -- package built radiance-exl3-oot plugins into a drop-in release tarball + SHA256SUMS.
#
# Usage:
#   bash tools/package_release.sh <radiance-home-overlay> <version> <arch-tag> <out-dir>
# Example:
#   bash tools/package_release.sh /tmp/oot-home exl3-2.4.1-r1 linux-x86_64-gfx1201 /tmp/release
set -euo pipefail

if [ "$#" -ne 4 ]; then
  echo "usage: $0 <radiance-home-overlay> <version> <arch-tag> <out-dir>" >&2
  exit 2
fi

HOME_IN="$1"
VER="$2"
ARCH="$3"
OUT="$4"
SRC="$(cd "$(dirname "$0")/.." && pwd)"

PKG="radiance-exl3-oot-${VER}-${ARCH}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/$PKG"/{kernels,architectures,quantizers,examples}
mkdir -p "$OUT"

# Copy only our OOT plugins (never bundle stock libref.so / libr4d.so / libavx.so / libquant.so).
for f in exl3i.so libr4d_hy4flash.so; do
  [ -f "$HOME_IN/kernels/$f" ] && cp -a "$HOME_IN/kernels/$f" "$STAGE/$PKG/kernels/"
done
for f in exl3quant.so; do
  [ -f "$HOME_IN/quantizers/$f" ] && cp -a "$HOME_IN/quantizers/$f" "$STAGE/$PKG/quantizers/"
done
for f in qwen35_exl3.so qwen35moe_exl3.so gemma4_exl3.so bailing_exl3.so nemotronh_exl3.so hyv4flash.so; do
  [ -f "$HOME_IN/architectures/$f" ] && cp -a "$HOME_IN/architectures/$f" "$STAGE/$PKG/architectures/"
done

cp -a "$SRC/README.md" "$SRC/LICENSE" "$SRC/NOTICE" "$STAGE/$PKG/"
if [ -d "$SRC/examples" ]; then
  cp -a "$SRC/examples/." "$STAGE/$PKG/examples/"
fi

TARBALL="$OUT/${PKG}.tar.gz"
tar -C "$STAGE" -czf "$TARBALL" "$PKG"
(
  cd "$OUT"
  sha256sum "${PKG}.tar.gz" > "${PKG}.tar.gz.sha256"
)

echo "Packaged: $TARBALL"
tar -tzf "$TARBALL"
cat "$OUT/${PKG}.tar.gz.sha256"
