#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# verify_oot.sh: Verify full and per-plugin OOT builds against an installed
# Radiance ABI 54 SDK prefix, run host tests, and verify plugins with rad-info.
set -euo pipefail

usage() {
  cat >&2 <<EOF
usage: $0 [--skip-isolated] [--no-ccache] <radiance-sdk-prefix> <build-root> [extra-cmake-args...]

Options:
  --skip-isolated   Run steps 1-5d (full build, host tests, install, rad-info, rad-schemas,
                    chain ISA audit, recipe compile, spill audit) and skip step 6
                    (17 isolated plugin builds).
  --no-ccache       Disable automatic ccache launcher detection for C, CXX, and HIP.
  -h, --help        Show this help message.

Environment:
  JOBS                     Parallel build/test jobs (default: min(nproc, 24)).
  VERIFY_OOT_SKIP_ISOLATED Set to 1 to skip step 6 (same as --skip-isolated).
  VERIFY_OOT_NO_CCACHE     Set to 1 to disable ccache auto-detection (same as --no-ccache).
EOF
}

SKIP_ISOLATED="${VERIFY_OOT_SKIP_ISOLATED:-0}"
NO_CCACHE="${VERIFY_OOT_NO_CCACHE:-0}"
POSITIONAL=()
EXTRA_ARGS=()
PARSING_OPTS=1

while [ "$#" -gt 0 ]; do
  if [ "$PARSING_OPTS" -eq 1 ]; then
    case "$1" in
      -h|--help)
        usage
        exit 0
        ;;
      --skip-isolated)
        SKIP_ISOLATED=1
        shift
        continue
        ;;
      --no-ccache)
        NO_CCACHE=1
        shift
        continue
        ;;
      --)
        PARSING_OPTS=0
        shift
        continue
        ;;
    esac
  fi
  if [ "${#POSITIONAL[@]}" -lt 2 ]; then
    POSITIONAL+=("$1")
  else
    EXTRA_ARGS+=("$1")
  fi
  shift
done

if [ "${#POSITIONAL[@]}" -lt 2 ]; then
  usage
  exit 2
fi

PREFIX="${POSITIONAL[0]}"
WORK="${POSITIONAL[1]}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${JOBS:-}" ]; then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$JOBS" -gt 24 ]; then JOBS=24; fi
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: JOBS must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

EXPECT_HIP=1
HAS_C_LAUNCHER=0
HAS_CXX_LAUNCHER=0
HAS_HIP_LAUNCHER=0
for arg in "${EXTRA_ARGS[@]}"; do
  case "${arg^^}" in
    -DKTQ_BUILD_HIP=OFF|-DKTQ_BUILD_HIP=0|-DKTQ_BUILD_HIP=FALSE|-DKTQ_BUILD_HIP=NO|-DKTQ_BUILD_HIP:BOOL=OFF|-DKTQ_BUILD_HIP:BOOL=0|-DKTQ_BUILD_HIP:BOOL=FALSE|-DKTQ_BUILD_HIP:BOOL=NO)
      EXPECT_HIP=0 ;;
  esac
  case "$arg" in
    -DCMAKE_C_COMPILER_LAUNCHER=*|-DCMAKE_C_COMPILER_LAUNCHER:*=*)
      HAS_C_LAUNCHER=1 ;;
    -DCMAKE_CXX_COMPILER_LAUNCHER=*|-DCMAKE_CXX_COMPILER_LAUNCHER:*=*)
      HAS_CXX_LAUNCHER=1 ;;
    -DCMAKE_HIP_COMPILER_LAUNCHER=*|-DCMAKE_HIP_COMPILER_LAUNCHER:*=*)
      HAS_HIP_LAUNCHER=1 ;;
  esac
done

CCACHE_ARGS=()
if [ "$NO_CCACHE" -eq 1 ]; then
  echo "ccache: disabled (--no-ccache)"
elif CCACHE_BIN="$(command -v ccache 2>/dev/null)"; then
  export CCACHE_NOHASHDIR="${CCACHE_NOHASHDIR:-1}"
  [ "$HAS_C_LAUNCHER" -eq 0 ] && CCACHE_ARGS+=("-DCMAKE_C_COMPILER_LAUNCHER=${CCACHE_BIN}")
  [ "$HAS_CXX_LAUNCHER" -eq 0 ] && CCACHE_ARGS+=("-DCMAKE_CXX_COMPILER_LAUNCHER=${CCACHE_BIN}")
  [ "$HAS_HIP_LAUNCHER" -eq 0 ] && CCACHE_ARGS+=("-DCMAKE_HIP_COMPILER_LAUNCHER=${CCACHE_BIN}")
  echo "ccache: enabled (${CCACHE_BIN}, launchers=${#CCACHE_ARGS[@]}, nohashdir=${CCACHE_NOHASHDIR})"
else
  echo "ccache: not found on PATH (continuing without compiler cache)"
fi

mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
PREFIX="$(cd "$PREFIX" && pwd)"
FULL_B="$WORK/full"
HOME_OUT="$WORK/home"
rm -rf "$FULL_B" "$HOME_OUT"
mkdir -p "$HOME_OUT"/{kernels,architectures,quantizers}

echo "=== 1. Full OOT monorepo configure & build ==="
cmake -S "$SRC" -B "$FULL_B" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$WORK/install" \
  -DRAD_PLUGIN_INSTALL_HOME="$HOME_OUT" \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  "${CCACHE_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
cmake --build "$FULL_B" -j"$JOBS"

echo "=== 2. Host unit and claim tests ==="
ctest --test-dir "$FULL_B" -L host --output-on-failure -j"$JOBS"

echo "=== 3. Install plugins into clean overlay RADIANCE_HOME ==="
cmake --install "$FULL_B"
for rel in \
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
  if [ ! -f "$HOME_OUT/$rel" ]; then
    echo "ERROR: expected installed plugin missing: $HOME_OUT/$rel" >&2
    exit 1
  fi
done
if [ "$EXPECT_HIP" -eq 1 ]; then
  for rel in kernels/ktqi.so kernels/libr4d_hy4flash.so kernels/libr4d_ricursive.so kernels/libr4d_qwen4moe.so kernels/libr4d_qwen4_prefill.so kernels/libr4d_bailing.so kernels/libr4d_deepseek41.so kernels/libr4d_museglimmer.so kernels/libr4d_nemochonk.so kernels/ktqi_heph.so kernels/libr4d_gemma4.so; do
    if [ ! -f "$HOME_OUT/$rel" ]; then
      echo "ERROR: expected HIP kernel plugin missing: $HOME_OUT/$rel" >&2
      exit 1
    fi
  done
else
  for rel in kernels/ktqi.so kernels/libr4d_hy4flash.so kernels/libr4d_ricursive.so kernels/libr4d_qwen4moe.so kernels/libr4d_qwen4_prefill.so kernels/libr4d_bailing.so kernels/libr4d_deepseek41.so kernels/libr4d_museglimmer.so kernels/libr4d_nemochonk.so kernels/ktqi_heph.so kernels/libr4d_gemma4.so; do
    if [ -f "$FULL_B/radiance_home/$rel" ] && [ ! -f "$HOME_OUT/$rel" ]; then
      echo "ERROR: $rel was built but missing from $HOME_OUT/$rel" >&2
      exit 1
    fi
  done
fi
STOCK_KERNELS="${RADIANCE_STOCK_KERNELS:-$PREFIX/share/radiance/kernels}"

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "=== 4a. Verify combined overlay RADIANCE_HOME=<oot>:<stock> with rad-info ==="
  RADIANCE_HOME="$HOME_OUT:$PREFIX/share/radiance" "$PREFIX/bin/rad-info" --plugins | tee "$WORK/rad_info_overlay.txt"
  if grep -qiE "ABI mismatch|wrong ABI|incompatible ABI|failed to load" "$WORK/rad_info_overlay.txt"; then
    echo "ERROR: plugin load failure or ABI mismatch detected in overlay rad-info" >&2
    exit 1
  fi
fi

cp -a "$PREFIX/share/radiance/kernels/libref.so" "$HOME_OUT/kernels/" 2>/dev/null || true
cp -a "$PREFIX/share/radiance/quantizers/libquant.so" "$HOME_OUT/quantizers/" 2>/dev/null || true

if [ -x "$PREFIX/bin/rad-info" ]; then
  echo "=== 4b. Verify standalone RADIANCE_HOME with rad-info ==="
  RADIANCE_HOME="$HOME_OUT" "$PREFIX/bin/rad-info" --plugins | tee "$WORK/rad_info_standalone.txt"
  if grep -qiE "ABI mismatch|wrong ABI|incompatible ABI|failed to load" "$WORK/rad_info_standalone.txt"; then
    echo "ERROR: plugin load failure or ABI mismatch detected in standalone rad-info" >&2
    exit 1
  fi
fi

if [ -x "$PREFIX/bin/rad-schemas" ]; then
  SCHEMA_LIBS=()
  for oot_so in \
    "$HOME_OUT/kernels/ktqi.so" \
    "$HOME_OUT/kernels/libr4d_hy4flash.so" \
    "$HOME_OUT/kernels/libr4d_ricursive.so" \
    "$HOME_OUT/kernels/libr4d_qwen4moe.so" \
    "$HOME_OUT/kernels/libr4d_qwen4_prefill.so" \
    "$HOME_OUT/kernels/libr4d_bailing.so" \
    "$HOME_OUT/kernels/libr4d_deepseek41.so" \
    "$HOME_OUT/kernels/libr4d_museglimmer.so" \
    "$HOME_OUT/kernels/libr4d_nemochonk.so" \
    "$HOME_OUT/kernels/ktqi_heph.so" \
    "$HOME_OUT/kernels/libr4d_gemma4.so"; do
    [ -f "$oot_so" ] && SCHEMA_LIBS+=("$oot_so")
  done
  if [ "${#SCHEMA_LIBS[@]}" -gt 0 ]; then
    echo "=== 5. Verify schema registration and compatibility with rad-schemas ==="
    if [ -f "$HOME_OUT/kernels/ktqi.so" ]; then
      "$PREFIX/bin/rad-schemas" "$HOME_OUT/kernels/ktqi.so" > "$WORK/schemas.txt"
      grep -E 'ktqi_|moe_ktq_|embed_ktqi|embed_tq' "$WORK/schemas.txt" > "$WORK/ktq_schemas.txt" || true
      if [ ! -s "$WORK/ktq_schemas.txt" ]; then
        echo "ERROR: no KTQ schemas registered by rad-schemas" >&2
        exit 1
      fi
      head -n 30 "$WORK/ktq_schemas.txt"
    fi
    if [ -d "$STOCK_KERNELS" ]; then
      for stock_so in "$STOCK_KERNELS"/*.so; do
        [ -f "$stock_so" ] || continue
        base="$(basename "$stock_so")"
        if [ "$base" = "ktqi.so" ]; then
          continue
        fi
        SCHEMA_LIBS+=("$stock_so")
      done
    fi
    if [ "${#SCHEMA_LIBS[@]}" -gt 1 ]; then
      echo "--- rad-schemas compatibility diff against stock kernels ---"
      "$PREFIX/bin/rad-schemas" "${SCHEMA_LIBS[@]}" | tee "$WORK/rad_schemas_diff.txt"
      if ! grep -q "0 disagree" "$WORK/rad_schemas_diff.txt"; then
        echo "ERROR: rad-schemas did not report 0 disagree" >&2
        exit 1
      fi
    fi
  fi
fi

if [ "$EXPECT_HIP" -eq 1 ] && [ -f "$FULL_B/compile_commands.json" ]; then
  echo "=== 5b. Verify OOT chained scalar-load ISA audit ==="
  J="$JOBS" python3 -B "$SRC/tools/chain_scalar_audit_oot.py" "$FULL_B" "$WORK/chain-audit" --check
fi
if command -v python3 >/dev/null 2>&1; then
  echo "=== 5c. Smoke-check ktq_recipe_check.py ==="
  python3 -B -c 'import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)' \
    "$SRC/tools/ktq_recipe_check.py" "$WORK/ktq_recipe_check.pyc"
fi
if [ "$EXPECT_HIP" -eq 1 ]; then
  STRICT_SO=()
  for extra_so in \
    "$HOME_OUT/kernels/ktqi.so" \
    "$HOME_OUT/kernels/libr4d_qwen4moe.so" \
    "$HOME_OUT/kernels/libr4d_qwen4_prefill.so" \
    "$HOME_OUT/kernels/libr4d_ricursive.so" \
    "$HOME_OUT/kernels/libr4d_bailing.so" \
    "$HOME_OUT/kernels/libr4d_deepseek41.so" \
    "$HOME_OUT/kernels/libr4d_museglimmer.so" \
    "$HOME_OUT/kernels/libr4d_nemochonk.so" \
    "$HOME_OUT/kernels/ktqi_heph.so" \
    "$HOME_OUT/kernels/libr4d_gemma4.so"; do
    [ -f "$extra_so" ] && STRICT_SO+=("$extra_so")
  done
  if [ "${#STRICT_SO[@]}" -gt 0 ] || [ -f "$HOME_OUT/kernels/libr4d_hy4flash.so" ]; then
    if python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import spill_audit_oot as s; sys.exit(0 if s.find_llvm_tool("llvm-readobj") else 1)' "$SRC/tools" 2>/dev/null; then
      echo "=== 5d. Verify zero register spills, scratch, and waterfalls in pure OOT kernel plugins ==="
      if [ "${#STRICT_SO[@]}" -gt 0 ]; then
        WATERFALL_ARGS=()
        if python3 -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import spill_audit_oot as s; sys.exit(0 if s.find_llvm_tool("llvm-objdump") else 1)' "$SRC/tools" 2>/dev/null; then
          WATERFALL_ARGS=(--check-waterfall)
        fi
        python3 -B "$SRC/tools/spill_audit_oot.py" "${STRICT_SO[@]}" --check --check-scratch "${WATERFALL_ARGS[@]}"
      fi
      if [ -f "$HOME_OUT/kernels/libr4d_hy4flash.so" ]; then
        python3 -B "$SRC/tools/spill_audit_oot.py" "$HOME_OUT/kernels/libr4d_hy4flash.so" --check --check-scratch
      fi
    fi
  fi
fi

if [ "$SKIP_ISOLATED" -eq 1 ]; then
  echo "=== 6. Per-plugin isolated configure & build checks (skipped: --skip-isolated) ==="
else
  echo "=== 6. Per-plugin isolated configure & build checks ==="
  for p in KERNELS QUANT QWEN35 GEMMA4 BAILING BAILING_KERNELS NEMOTRONH NEMOTRON35_EMBED NEMOTRON35_DECISION HY4 RICURSIVE QWEN4 QWEN4_PREFILL_KERNELS DEEPSEEK41 MUSEGLIMMER NEMOCHONK HEPH; do
    PB="$WORK/only-$p"
    rm -rf "$PB"
    cmake -S "$SRC" -B "$PB" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$PREFIX" \
      -DRAD_PLUGIN_INSTALL_HOME="$WORK/home-$p" \
      -DKTQ_BUILD_KERNELS=OFF \
      -DKTQ_BUILD_QUANT=OFF \
      -DKTQ_BUILD_QWEN35=OFF \
      -DKTQ_BUILD_GEMMA4=OFF \
      -DKTQ_BUILD_BAILING=OFF \
      -DKTQ_BUILD_BAILING_KERNELS=OFF \
      -DKTQ_BUILD_NEMOTRONH=OFF \
      -DKTQ_BUILD_NEMOTRON35_EMBED=OFF \
      -DKTQ_BUILD_NEMOTRON35_DECISION=OFF \
      -DKTQ_BUILD_HY4=OFF \
      -DKTQ_BUILD_RICURSIVE=OFF \
      -DKTQ_BUILD_QWEN4=OFF \
      -DKTQ_BUILD_QWEN4_PREFILL_KERNELS=OFF \
      -DKTQ_BUILD_DEEPSEEK41=OFF \
      -DKTQ_BUILD_MUSEGLIMMER=OFF \
      -DKTQ_BUILD_NEMOCHONK=OFF \
      -DKTQ_BUILD_HEPH=OFF \
      "-DKTQ_BUILD_${p}=ON" \
      "${CCACHE_ARGS[@]}" \
      "${EXTRA_ARGS[@]}"
    cmake --build "$PB" -j"$JOBS"
    ctest --test-dir "$PB" -L host --output-on-failure -j"$JOBS"
    rm -rf "$PB" "$WORK/home-$p"
  done
fi

echo "=== ALL OOT CHECKS PASSED ==="
