#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# install.sh -- one-command build and install for radiance-ktq against stock Radiance v2.10.1 (ABI 51).
#
# Usage:
#   ./install.sh [--prefix <radiance-sdk-prefix>] [--home <radiance-home>]
#                [--gpu-targets <gfx1201>] [--host-only] [--skip-tests] [--jobs N]
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)"
PREFIX="${RADIANCE_PREFIX:-}"
HOME_OUT="${RADIANCE_HOME:-}"
HOME_EXPLICIT=0
GPU_TARGETS="${KTQ_OOT_GFX12_TARGETS:-}"
HOST_ONLY=0
SKIP_TESTS=0
LINK_STOCK=1
if [ -z "${JOBS:-}" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 12 ]; then JOBS=12; fi
fi
BUILD_DIR="${SRC}/build-oot"

usage() {
  cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --prefix DIR        Installed Radiance v2.10.1 SDK prefix containing radianceConfig.cmake
  --home DIR          Destination RADIANCE_HOME for built .so plugins (default: $RADIANCE_HOME or ~/.local/share/radiance)
  --gpu-targets LIST  Semicolon-separated gfx12 targets (default: auto-detected from SDK / rocm_agent_enumerator)
  --host-only         Build architecture and quantizer plugins without HIP device kernels
  --skip-tests        Skip host unit and dlopen claim tests
  --no-stock-links    Install only OOT plugins without symlinking stock plugins from --prefix
  --build-dir DIR     CMake build directory (default: ./build-oot)
  --jobs N            Parallel build jobs (default: min(nproc, 12))
  -h, --help          Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --prefix) [ "$#" -ge 2 ] || { echo "ERROR: --prefix requires a value" >&2; exit 2; }; PREFIX="$2"; shift 2 ;;
    --home) [ "$#" -ge 2 ] || { echo "ERROR: --home requires a value" >&2; exit 2; }; HOME_OUT="$2"; HOME_EXPLICIT=1; shift 2 ;;
    --gpu-targets) [ "$#" -ge 2 ] || { echo "ERROR: --gpu-targets requires a value" >&2; exit 2; }; GPU_TARGETS="$2"; shift 2 ;;
    --host-only) HOST_ONLY=1; shift ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --no-stock-links) LINK_STOCK=0; shift ;;
    --build-dir) [ "$#" -ge 2 ] || { echo "ERROR: --build-dir requires a value" >&2; exit 2; }; BUILD_DIR="$2"; shift 2 ;;
    --jobs) [ "$#" -ge 2 ] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }; JOBS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: JOBS/--jobs must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

if [ -z "$HOME_OUT" ]; then
  if [ -z "${HOME:-}" ]; then
    echo "ERROR: HOME is unset and neither --home nor RADIANCE_HOME was provided." >&2
    exit 2
  fi
  HOME_OUT="${HOME}/.local/share/radiance"
fi

case "$HOME_OUT" in
  *:*)
    if [ "$HOME_EXPLICIT" -eq 0 ]; then
      echo "ERROR: RADIANCE_HOME contains ':' ('$HOME_OUT'). Pass --home DIR to choose a single install directory." >&2
    else
      echo "ERROR: --home must be a single directory path without ':' (got '$HOME_OUT')." >&2
    fi
    exit 2
    ;;
esac

mkdir -p "$HOME_OUT"
HOME_OUT="$(cd "$HOME_OUT" && pwd)"

# Auto-detect installed Radiance SDK prefix if not provided.
if [ -z "$PREFIX" ]; then
  for cand in \
    /usr/local \
    /opt/radiance \
    "${HOME:-}/.local" \
    "$(command -v rad-info >/dev/null 2>&1 && dirname "$(dirname "$(command -v rad-info)")" || true)"; do
    if [ -n "$cand" ] && [ -f "$cand/lib/cmake/radiance/radianceConfig.cmake" -o -f "$cand/lib64/cmake/radiance/radianceConfig.cmake" -o -f "$cand/share/cmake/radiance/radianceConfig.cmake" ]; then
      PREFIX="$cand"
      break
    fi
  done
fi

if [ -z "$PREFIX" ]; then
  echo "ERROR: could not find an installed Radiance SDK (radianceConfig.cmake)." >&2
  echo "Pass --prefix /path/to/radiance-install or set RADIANCE_PREFIX." >&2
  exit 1
fi

# Auto-detect gfx12 targets when HIP is enabled and no target was supplied.
CMAKE_ARGS=(
  -S "$SRC"
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_PREFIX_PATH="$PREFIX"
  -DRAD_PLUGIN_INSTALL_HOME="$HOME_OUT"
)

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi

if [ -n "${KTQ_GIT_REV:-}" ]; then
  CMAKE_ARGS+=(-DKTQ_GIT_REV="$KTQ_GIT_REV")
fi

if [ "$SKIP_TESTS" -eq 1 ]; then
  CMAKE_ARGS+=(-DKTQ_BUILD_TESTS=OFF)
fi

if [ "$HOST_ONLY" -eq 1 ]; then
  CMAKE_ARGS+=(-DKTQ_BUILD_HIP=OFF)
else
  CMAKE_ARGS+=(-DKTQ_BUILD_HIP=ON)
  if [ -z "$GPU_TARGETS" ] && command -v rocm_agent_enumerator >/dev/null 2>&1; then
    GPU_TARGETS="$(rocm_agent_enumerator 2>/dev/null | grep -E '^gfx12' | sort -u | paste -sd ';' - || true)"
  fi
  if [ -n "$GPU_TARGETS" ]; then
    CMAKE_ARGS+=(-DKTQ_OOT_GFX12_TARGETS="$GPU_TARGETS" -DCMAKE_HIP_ARCHITECTURES="$GPU_TARGETS")
  fi
fi

echo "==> Configuring radiance-ktq"
echo "    SDK prefix   : $PREFIX"
echo "    RADIANCE_HOME: $HOME_OUT"
echo "    HIP targets  : ${GPU_TARGETS:-auto (host-only=$HOST_ONLY)}"
cmake "${CMAKE_ARGS[@]}"

echo "==> Building plugins (-j${JOBS})"
cmake --build "$BUILD_DIR" -j"$JOBS"

if [ "$SKIP_TESTS" -eq 0 ]; then
  echo "==> Running host unit and ABI claim tests"
  ctest --test-dir "$BUILD_DIR" -L host --output-on-failure -j"$JOBS"
fi

echo "==> Installing plugins into $HOME_OUT"
mkdir -p "$HOME_OUT"/{kernels,architectures,quantizers}
cmake --install "$BUILD_DIR"

# Install license, attribution, and contributor notices alongside built binaries (Apache-2.0 Section 4(d)).
for doc in LICENSE NOTICE CONTRIBUTORS.md; do
  if [ -f "$SRC/$doc" ]; then
    cp -f "$SRC/$doc" "$HOME_OUT/$doc"
  fi
done
if [ -d "$SRC/LICENSES" ]; then
  rm -rf "$HOME_OUT/LICENSES"
  cp -a "$SRC/LICENSES" "$HOME_OUT/LICENSES"
fi

# Link any missing stock plugins (libref, libr4d, libavx, libquant, stock architectures) from the
# Radiance SDK prefix into $HOME_OUT so RADIANCE_HOME=$HOME_OUT works standalone without manual copies.
# Never overwrite OOT plugins installed above.
if [ "$LINK_STOCK" -eq 1 ] && [ -d "$PREFIX/share/radiance" ]; then
  for sub in kernels architectures quantizers; do
    if [ -d "$PREFIX/share/radiance/$sub" ]; then
      for so in "$PREFIX/share/radiance/$sub"/*.so; do
        [ -e "$so" ] || continue
        base="$(basename "$so")"
        if [ ! -e "$HOME_OUT/$sub/$base" ] && [ ! -L "$HOME_OUT/$sub/$base" ]; then
          ln -s "$so" "$HOME_OUT/$sub/$base"
        fi
      done
    fi
  done
fi

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "==> Verifying plugin registration with stock rad-info"
  if [ "$LINK_STOCK" -eq 1 ]; then
    RADIANCE_HOME="$HOME_OUT" "$PREFIX/bin/rad-info" --plugins
  else
    RADIANCE_HOME="$HOME_OUT:$PREFIX/share/radiance" "$PREFIX/bin/rad-info" --plugins
  fi
fi

echo ""
if [ "$LINK_STOCK" -eq 1 ]; then
  echo "Done. Set RADIANCE_HOME=$HOME_OUT when running stock radiance."
else
  echo "Done. Set RADIANCE_HOME=$HOME_OUT:<stock-radiance-share> when running stock radiance."
fi
