#!/usr/bin/env bash
# verify_oot.sh -- verify full and per-plugin standalone OOT builds against an installed
# Radiance ABI 46 SDK prefix, run all host tests, and verify plugin loading with rad-info.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <radiance-sdk-prefix> <build-root> [extra-cmake-args...]" >&2
  exit 2
fi

PREFIX="$1"
WORK="$2"
shift 2
EXTRA_ARGS=("$@")
SRC="$(cd "$(dirname "$0")/.." && pwd)"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

mkdir -p "$WORK"
FULL_B="$WORK/full"
HOME_OUT="$WORK/home"
rm -rf "$FULL_B" "$HOME_OUT"
mkdir -p "$HOME_OUT"/{kernels,architectures,quantizers}

echo "=== 1. Full OOT monorepo configure & build ==="
cmake -S "$SRC" -B "$FULL_B" -G Ninja \
  -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DRAD_PLUGIN_INSTALL_HOME="$HOME_OUT" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  "${EXTRA_ARGS[@]}"
cmake --build "$FULL_B" -j"$JOBS"

echo "=== 2. Host unit and claim tests ==="
ctest --test-dir "$FULL_B" -L host --output-on-failure -j"$JOBS"

echo "=== 3. Install plugins into clean overlay RADIANCE_HOME ==="
cmake --install "$FULL_B" --prefix "$WORK/install"
cp -a "$PREFIX/share/radiance/kernels/libref.so" "$HOME_OUT/kernels/" 2>/dev/null || true
cp -a "$PREFIX/share/radiance/quantizers/libquant.so" "$HOME_OUT/quantizers/" 2>/dev/null || true

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "=== 4. Verify plugin registration with rad-info ==="
  RADIANCE_HOME="$HOME_OUT" "$PREFIX/bin/rad-info" --plugins
fi

if [ -x "$PREFIX/bin/rad-schemas" ]; then
  echo "=== 5. Verify schema registration with rad-schemas ==="
  RADIANCE_HOME="$HOME_OUT" "$PREFIX/bin/rad-schemas" > "$WORK/schemas.txt"
  grep -E 'exl3i_|moe_exl3_|embed_exl3i|embed_tq' "$WORK/schemas.txt" | head -n 30
fi

echo "=== 6. Per-plugin isolated configure & build checks ==="
for p in KERNELS QUANT QWEN35 GEMMA4 BAILING; do
  PB="$WORK/only-$p"
  rm -rf "$PB"
  cmake -S "$SRC" -B "$PB" -G Ninja \
    -DCMAKE_PREFIX_PATH="$PREFIX" \
    -DRAD_PLUGIN_INSTALL_HOME="$WORK/home-$p" \
    -DEXL3_BUILD_KERNELS=OFF \
    -DEXL3_BUILD_QUANT=OFF \
    -DEXL3_BUILD_QWEN35=OFF \
    -DEXL3_BUILD_GEMMA4=OFF \
    -DEXL3_BUILD_BAILING=OFF \
    "-DEXL3_BUILD_${p}=ON" \
    "${EXTRA_ARGS[@]}"
  cmake --build "$PB" -j"$JOBS"
  ctest --test-dir "$PB" -L host --output-on-failure -j"$JOBS"
  rm -rf "$PB" "$WORK/home-$p"
done

echo "=== ALL OOT CHECKS PASSED ==="
