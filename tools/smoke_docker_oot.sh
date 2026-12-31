#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# smoke_docker_oot.sh -- verify OOT plugins on stock stilldeadcode/radiance:2.14.0
# in both bind-mount mode and Dockerfile.overlay build/runtime mode.
set -euo pipefail

IMAGE="stilldeadcode/radiance:2.14.0"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
HOME_DIR=""
TARBALL=""
WORK_DIR=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: smoke_docker_oot.sh [options]

Verify OOT plugins on stock stilldeadcode/radiance:2.14.0 using --network none.
At least one of --home or --tarball is required for live execution.

Options:
  --home DIR         Installed OOT RADIANCE_HOME directory to test
  --tarball FILE     Release .tar.gz archive to test (overlay build + unpacked bind-mount)
  --image IMAGE      Stock Radiance runtime image (default: stilldeadcode/radiance:2.14.0)
  --src DIR          Repository root containing Dockerfile.overlay (default: parent of tools/)
  --work-dir DIR     Parent directory for temporary staging files (default: $TMPDIR or /tmp)
  --dry-run          Validate options and Dockerfile.overlay and print planned commands
  -h, --help         Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --home)
      [ "$#" -ge 2 ] || { echo "ERROR: --home requires a value" >&2; exit 2; }
      HOME_DIR="$2"; shift 2 ;;
    --tarball)
      [ "$#" -ge 2 ] || { echo "ERROR: --tarball requires a value" >&2; exit 2; }
      TARBALL="$2"; shift 2 ;;
    --image)
      [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }
      IMAGE="$2"; shift 2 ;;
    --src)
      [ "$#" -ge 2 ] || { echo "ERROR: --src requires a value" >&2; exit 2; }
      SRC="$2"; shift 2 ;;
    --work-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }
      WORK_DIR="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [ ! -f "$SRC/Dockerfile.overlay" ]; then
  echo "ERROR: Dockerfile.overlay not found under --src '$SRC'" >&2
  exit 1
fi

if [ "$DRY_RUN" -eq 0 ] && [ -z "$HOME_DIR" ] && [ -z "$TARBALL" ]; then
  echo "ERROR: pass --home DIR and/or --tarball FILE (or --dry-run)" >&2
  usage >&2
  exit 2
fi

if [ -n "$HOME_DIR" ] && [ "$DRY_RUN" -eq 0 ] && [ ! -d "$HOME_DIR" ]; then
  echo "ERROR: --home directory does not exist: $HOME_DIR" >&2
  exit 1
fi

if [ -n "$TARBALL" ] && [ "$DRY_RUN" -eq 0 ] && [ ! -f "$TARBALL" ]; then
  echo "ERROR: --tarball file does not exist: $TARBALL" >&2
  exit 1
fi

OOT_PLUGINS=(
  "kernels/ktqi.so"
  "kernels/libr4d_hy4flash.so"
  "kernels/libr4d_ricursive.so"
  "kernels/libr4d_qwen4moe.so"
  "kernels/libr4d_qwen4_prefill.so"
  "kernels/libr4d_bailing.so"
  "kernels/libr4d_deepseek41.so"
  "kernels/libr4d_museglimmer.so"
  "kernels/libr4d_nemochonk.so"
  "kernels/ktqi_heph.so"
  "kernels/libr4d_gemma4.so"
  "quantizers/ktqquant.so"
  "architectures/qwen35_ktq.so"
  "architectures/qwen4_ktq.so"
  "architectures/gemma4_ktq.so"
  "architectures/bailing_ktq.so"
  "architectures/nemotronh_ktq.so"
  "architectures/nemotron35_embed_ktq.so"
  "architectures/nemotron35_decision_ktq.so"
  "architectures/hyv4flash_ktq.so"
  "architectures/ricursive_ktq.so"
  "architectures/deepseek41_ktq.so"
  "architectures/museglimmer_ktq.so"
  "architectures/nemochonk_ktq.so"
)

STOCK_RETAINED=(
  "/opt/radiance/share/radiance/kernels/libr4d.so"
  "/opt/radiance/share/radiance/kernels/libgeneric.so"
  "/opt/radiance/share/radiance/kernels/libavx.so"
  "/opt/radiance/share/radiance/kernels/glm.so"
  "/opt/radiance/share/radiance/kernels/spechub.so"
)

# Stock Radiance v2.14.0 ships no in-tree KTQ plugins; OOT plugins load standalone without shadowing.
SHADOWED_EXPECTED=()

if [ "$DRY_RUN" -eq 1 ]; then
  DISP_HOME="${HOME_DIR:-<oot-home-dir>}"
  DISP_TAR="${TARBALL:-<release-tar.gz>}"
  DISP_WORK="${WORK_DIR:-${TMPDIR:-/tmp}}"
  echo "[dry-run] Validated Dockerfile.overlay at: $SRC/Dockerfile.overlay"
  echo "[dry-run] Target stock image: $IMAGE"
  echo "[dry-run] Work dir parent: $DISP_WORK"
  echo "[dry-run] Required OOT plugins (${#OOT_PLUGINS[@]}): ${OOT_PLUGINS[*]}"
  echo "[dry-run] Planned bind-mount checks (if --home or unpacked --tarball):"
  echo "  docker run --rm --network none -v $DISP_HOME:/plugins:ro -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --entrypoint /opt/radiance/bin/rad-info $IMAGE --plugins"
  echo "  docker run --rm --network none --user 1000:1000 -v $DISP_HOME:/plugins:ro -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --entrypoint /opt/radiance/bin/rad-info $IMAGE --plugins"
  echo "  docker run --rm --network none -v $DISP_HOME:/plugins:ro --entrypoint /bin/sh $IMAGE -c '/opt/radiance/bin/rad-schemas /plugins/kernels/*.so <stock-kernels>'"
  echo "  docker run --rm --network none --entrypoint /opt/radiance/bin/radiance $IMAGE --help"
  echo "[dry-run] Planned Dockerfile.overlay build & runtime checks:"
  echo "  docker build --network=none -f $SRC/Dockerfile.overlay --build-arg RADIANCE_IMAGE=$IMAGE --build-arg PLUGIN_SRC=oot-plugins -t radiance-ktq-smoke:dir <staged-ctx>"
  echo "  docker build --network=none -f $SRC/Dockerfile.overlay --build-arg RADIANCE_IMAGE=$IMAGE --build-arg PLUGIN_SRC=oot-plugins.tar.gz -t radiance-ktq-smoke:tar <staged-ctx>"
  echo "  (from $DISP_TAR and $DISP_HOME, checking default uid and --user 1000:1000 with rad-info --plugins, rad-schemas, radiance --help)"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker CLI not found" >&2
  exit 1
fi

TMP_BASE="${WORK_DIR:-${TMPDIR:-/tmp}}"
mkdir -p "$TMP_BASE"
RUN_DIR="$(mktemp -d "$TMP_BASE/smoke-docker-oot.XXXXXX")"
TEMP_TAGS=()

cleanup() {
  local rc=$?
  if [ "${#TEMP_TAGS[@]}" -gt 0 ]; then
    for tag in "${TEMP_TAGS[@]}"; do
      if [ -n "$tag" ]; then
        docker rmi -f "$tag" >/dev/null 2>&1 || true
      fi
    done
  fi
  rm -rf "$RUN_DIR"
  exit "$rc"
}
trap cleanup EXIT

check_rad_info_output() {
  local out_file="$1"
  local plugin_root="$2"
  local label="$3"

  if grep -qiE "ABI mismatch|wrong ABI|incompatible ABI|failed to load" "$out_file"; then
    echo "ERROR: [$label] ABI mismatch or load failure detected in rad-info output:" >&2
    grep -iE "ABI mismatch|wrong ABI|incompatible ABI|failed to load" "$out_file" >&2 || true
    return 1
  fi

  for rel in "${OOT_PLUGINS[@]}"; do
    if ! grep -Fq "${plugin_root}/${rel}" "$out_file"; then
      echo "ERROR: [$label] missing OOT plugin in rad-info output: ${plugin_root}/${rel}" >&2
      return 1
    fi
  done

  for stock in "${STOCK_RETAINED[@]}"; do
    if ! grep -Fq "$stock" "$out_file"; then
      echo "ERROR: [$label] missing retained stock plugin: $stock" >&2
      return 1
    fi
  done

  if [ "${#SHADOWED_EXPECTED[@]}" -gt 0 ]; then
    for sh in "${SHADOWED_EXPECTED[@]}"; do
      if ! grep -Fq "plugin ${sh} is shadowed by ${plugin_root}/" "$out_file"; then
        echo "ERROR: [$label] expected shadowed notice missing for $sh" >&2
        return 1
      fi
    done
  fi

  echo "[$label] rad-info --plugins OK (${#OOT_PLUGINS[@]} OOT plugins active, stock retained)"
}

verify_container_runtime() {
  local img="$1"
  local plugin_root="$2"
  local rad_home="$3"
  local mount_spec="$4"
  local label="$5"
  local require_nonroot="$6"

  local -a vol_args=()
  if [ -n "$mount_spec" ]; then
    vol_args=(-v "$mount_spec")
  fi

  local out_root="$RUN_DIR/rad-info-${label//[^a-zA-Z0-9._-]/_}-root.txt"
  echo "=== [$label] rad-info --plugins (default uid) ==="
  docker run --rm --network none "${vol_args[@]}" \
    -e "RADIANCE_HOME=$rad_home" \
    --entrypoint /opt/radiance/bin/rad-info "$img" --plugins > "$out_root" 2>&1
  check_rad_info_output "$out_root" "$plugin_root" "$label/default"

  echo "=== [$label] rad-schemas cross-plugin compatibility ==="
  local schema_out
  schema_out="$(docker run --rm --network none "${vol_args[@]}" \
    --entrypoint /bin/sh "$img" -c '
      set -eu
      LIBS=""
      for so in "'"$plugin_root"'"/kernels/*.so; do
        [ -e "$so" ] || continue
        LIBS="$LIBS $so"
      done
      for so in /opt/radiance/share/radiance/kernels/*.so; do
        [ -e "$so" ] || continue
        base="$(basename "$so")"
        [ "$base" = "ktqi.so" ] && continue
        LIBS="$LIBS $so"
      done
      /opt/radiance/bin/rad-schemas $LIBS
    ' 2>&1)"
  echo "$schema_out"
  if ! printf '%s\n' "$schema_out" | grep -q "0 disagree"; then
    echo "ERROR: [$label] rad-schemas did not report 0 disagree" >&2
    return 1
  fi

  echo "=== [$label] radiance --help ==="
  docker run --rm --network none "${vol_args[@]}" \
    --entrypoint /opt/radiance/bin/radiance "$img" --help >/dev/null

  local readable_1000=0
  if docker run --rm --network none --user 1000:1000 "${vol_args[@]}" \
    --entrypoint /bin/sh "$img" -c "test -r '$plugin_root/kernels/ktqi.so'" >/dev/null 2>&1; then
    readable_1000=1
  fi

  if [ "$readable_1000" -eq 1 ]; then
    local out_u1000="$RUN_DIR/rad-info-${label//[^a-zA-Z0-9._-]/_}-u1000.txt"
    echo "=== [$label] rad-info --plugins (--user 1000:1000) ==="
    docker run --rm --network none --user 1000:1000 "${vol_args[@]}" \
      -e "RADIANCE_HOME=$rad_home" \
      --entrypoint /opt/radiance/bin/rad-info "$img" --plugins > "$out_u1000" 2>&1
    check_rad_info_output "$out_u1000" "$plugin_root" "$label/uid1000"

    docker run --rm --network none --user 1000:1000 "${vol_args[@]}" \
      --entrypoint /bin/sh "$img" -c '
        set -eu
        LIBS=""
        for so in "'"$plugin_root"'"/kernels/*.so; do
          [ -e "$so" ] || continue
          LIBS="$LIBS $so"
        done
        for so in /opt/radiance/share/radiance/kernels/*.so; do
          [ -e "$so" ] || continue
          base="$(basename "$so")"
          [ "$base" = "ktqi.so" ] && continue
          LIBS="$LIBS $so"
        done
        /opt/radiance/bin/rad-schemas $LIBS >/dev/null
        /opt/radiance/bin/radiance --help >/dev/null
      '
    echo "[$label] --user 1000:1000 runtime checks OK"
  elif [ "$require_nonroot" -eq 1 ]; then
    echo "ERROR: [$label] $plugin_root is not readable by --user 1000:1000" >&2
    return 1
  else
    echo "[$label] INFO: bind-mount source not readable by uid 1000:1000; skipping non-root bind-mount check"
  fi
}

build_and_verify_overlay() {
  local ctx_dir="$1"
  local plugin_src_arg="$2"
  local label="$3"
  local tag="radiance-ktq-smoke:$$-${label}"
  TEMP_TAGS+=("$tag")

  echo "=== [$label] Building Dockerfile.overlay (PLUGIN_SRC=$plugin_src_arg) ==="
  docker build --network=none \
    -f "$SRC/Dockerfile.overlay" \
    --build-arg "RADIANCE_IMAGE=$IMAGE" \
    --build-arg "PLUGIN_SRC=$plugin_src_arg" \
    -t "$tag" \
    "$ctx_dir"

  verify_container_runtime \
    "$tag" \
    "/opt/radiance-ktq-home" \
    "/opt/radiance-ktq-home:/opt/radiance/share/radiance" \
    "" \
    "overlay-${label}" \
    1
}

if [ -n "$HOME_DIR" ]; then
  HOME_ABS="$(cd "$HOME_DIR" && pwd)"
  verify_container_runtime \
    "$IMAGE" \
    "/plugins" \
    "/plugins:/opt/radiance/share/radiance" \
    "$HOME_ABS:/plugins:ro" \
    "bind-home" \
    0

  CTX_HOME="$RUN_DIR/ctx-home"
  mkdir -p "$CTX_HOME/oot-plugins"
  cp -a "$HOME_ABS/." "$CTX_HOME/oot-plugins/"
  build_and_verify_overlay "$CTX_HOME" "oot-plugins" "dir"
fi

if [ -n "$TARBALL" ]; then
  TAR_ABS="$(cd "$(dirname "$TARBALL")" && pwd)/$(basename "$TARBALL")"
  UNPACK_RAW="$RUN_DIR/tar-raw"
  UNPACK_HOME="$RUN_DIR/tar-home"
  mkdir -p "$UNPACK_RAW"
  tar -xzf "$TAR_ABS" -C "$UNPACK_RAW"
  TOP_DIR="$(find "$UNPACK_RAW" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
  if [ -n "$TOP_DIR" ] && [ -d "$TOP_DIR/kernels" ]; then
    ln -s "$TOP_DIR" "$UNPACK_HOME"
  else
    ln -s "$UNPACK_RAW" "$UNPACK_HOME"
  fi
  chmod -R a+rX "$UNPACK_RAW"

  verify_container_runtime \
    "$IMAGE" \
    "/plugins" \
    "/plugins:/opt/radiance/share/radiance" \
    "$(readlink -f "$UNPACK_HOME"):/plugins:ro" \
    "bind-tarball" \
    0

  CTX_TAR="$RUN_DIR/ctx-tar"
  mkdir -p "$CTX_TAR"
  cp -a "$TAR_ABS" "$CTX_TAR/oot-plugins.tar.gz"
  build_and_verify_overlay "$CTX_TAR" "oot-plugins.tar.gz" "tarball"
fi

echo "=== ALL DOCKER SMOKE CHECKS PASSED ==="
