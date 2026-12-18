#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# run_pp2xtp2.sh -- one-command bare-metal launcher for experimental PP2xTP2 serving.
#
# Takes ONE unified model YAML, renders Stage 0 (port 8080) and Stage 1 (port 8081)
# copies in a temporary directory, starts Stage 0, waits for Stage 0 /health, starts
# Stage 1, waits for Stage 1 /health, and fronts both with tools/pp2_proxy.py on port 8000.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/../.." && pwd)"
RADIANCE_BIN="${RADIANCE_BIN:-radiance}"
STAGE0_GPUS="${STAGE0_GPUS:-0,1}"
STAGE1_GPUS="${STAGE1_GPUS:-2,3}"
STAGE0_PORT="${STAGE0_PORT:-8080}"
STAGE1_PORT="${STAGE1_PORT:-8081}"
PROXY_HOST="${PROXY_HOST:-127.0.0.1}"
PROXY_PORT="${PROXY_PORT:-8000}"
SHM_PATH="${RADIANCE_PIPE_SHM:-/dev/shm/radiance-pipe}"
RING="${RADIANCE_PIPE_RING:-4}"
HEALTH_TIMEOUT="${PP2_HEALTH_TIMEOUT:-240}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: run_pp2xtp2.sh [--dry-run] <unified-model-config.yaml>

Launches Stage 0 (0/2), Stage 1 (1/2), and tools/pp2_proxy.py from a single model YAML.

Environment overrides:
  RADIANCE_BIN        Path to patched pp2xtp2 radiance binary (default: radiance)
  RADIANCE_HOME       OOT:stock plugin path (required unless configured in YAML)
  STAGE0_GPUS         ROCR_VISIBLE_DEVICES for Stage 0 (default: 0,1)
  STAGE1_GPUS         ROCR_VISIBLE_DEVICES for Stage 1 (default: 2,3)
  STAGE0_PORT         Loopback port for Stage 0 (default: 8080)
  STAGE1_PORT         Loopback port for Stage 1 (default: 8081)
  PROXY_HOST          Listen address for pp2_proxy.py (default: 127.0.0.1)
  PROXY_PORT          Listen port for pp2_proxy.py (default: 8000)
  RADIANCE_PIPE_SHM   Shared memory base path (default: /dev/shm/radiance-pipe)
  RADIANCE_PIPE_RING  Ring slot depth 2..16 (default: 4)
EOF
}

CONFIG=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*)        echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)
      if [ -n "$CONFIG" ]; then
        echo "ERROR: unexpected extra argument: $1" >&2
        exit 2
      fi
      CONFIG="$1"
      shift
      ;;
  esac
done

if [ -z "$CONFIG" ]; then
  echo "ERROR: unified model YAML path is required" >&2
  usage >&2
  exit 2
fi
if [ ! -f "$CONFIG" ]; then
  echo "ERROR: config file not found: $CONFIG" >&2
  exit 2
fi

render_stage_yaml() {
  local src_yaml="$1"
  local dst_yaml="$2"
  local port="$3"
  python3 -B - "$src_yaml" "$dst_yaml" "$port" <<'PY'
import re, sys
from pathlib import Path

src, dst, port = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
lines = src.read_text(encoding="utf-8").splitlines()
out = []
in_server = False
replaced_host = False
replaced_port = False
for line in lines:
    stripped = line.strip()
    if stripped and not line.startswith(" ") and not stripped.startswith("#"):
        if in_server:
            if not replaced_host:
                out.append("  host: 127.0.0.1")
                replaced_host = True
            if not replaced_port:
                out.append(f"  port: {port}")
                replaced_port = True
        in_server = stripped == "server:"
    if in_server:
        if re.match(r"^\s+host\s*:", line):
            out.append("  host: 127.0.0.1")
            replaced_host = True
            continue
        if re.match(r"^\s+port\s*:", line):
            out.append(f"  port: {port}")
            replaced_port = True
            continue
    out.append(line)
if in_server:
    if not replaced_host:
        out.append("  host: 127.0.0.1")
    if not replaced_port:
        out.append(f"  port: {port}")
dst.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] Config  : $CONFIG"
  echo "[dry-run] Stage 0 : ROCR_VISIBLE_DEVICES=$STAGE0_GPUS RADIANCE_KTQ_PP2XTP2=1 RADIANCE_PIPE_STAGE=0/2 port=$STAGE0_PORT"
  echo "[dry-run] Stage 1 : ROCR_VISIBLE_DEVICES=$STAGE1_GPUS RADIANCE_KTQ_PP2XTP2=1 RADIANCE_PIPE_STAGE=1/2 port=$STAGE1_PORT"
  echo "[dry-run] SHM     : $SHM_PATH (ring=$RING)"
  echo "[dry-run] Proxy   : python3 -B $SRC/tools/pp2_proxy.py --host $PROXY_HOST --port $PROXY_PORT --stage0 http://127.0.0.1:$STAGE0_PORT --stage1 http://127.0.0.1:$STAGE1_PORT"
  exit 0
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pp2xtp2-run-XXXXXX")"
S0_CFG="$TMP_DIR/stage0.yaml"
S1_CFG="$TMP_DIR/stage1.yaml"
render_stage_yaml "$CONFIG" "$S0_CFG" "$STAGE0_PORT"
render_stage_yaml "$CONFIG" "$S1_CFG" "$STAGE1_PORT"

PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  rm -f "$SHM_PATH" "${SHM_PATH}.tok"
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

wait_stage_health() {
  local stage_name="$1"
  local stage_pid="$2"
  local stage_port="$3"
  local healthy=0
  echo "Waiting for ${stage_name} /health..."
  for _ in $(seq 1 "$HEALTH_TIMEOUT"); do
    if curl -fsS "http://127.0.0.1:${stage_port}/health" >/dev/null 2>&1; then
      healthy=1
      break
    fi
    if ! kill -0 "$stage_pid" 2>/dev/null; then
      echo "ERROR: ${stage_name} exited before becoming healthy" >&2
      exit 1
    fi
    if [ "${#PIDS[@]}" -gt 1 ] && ! kill -0 "${PIDS[0]}" 2>/dev/null; then
      echo "ERROR: Stage 0 exited while waiting for ${stage_name} /health" >&2
      exit 1
    fi
    sleep 1
  done
  if [ "$healthy" -ne 1 ]; then
    echo "ERROR: timed out after ${HEALTH_TIMEOUT}s waiting for ${stage_name} /health on 127.0.0.1:${stage_port}" >&2
    exit 1
  fi
}

rm -f "$SHM_PATH" "${SHM_PATH}.tok"

echo "Starting Stage 0 (0/2) on GPUs $STAGE0_GPUS (127.0.0.1:$STAGE0_PORT)..."
ROCR_VISIBLE_DEVICES="$STAGE0_GPUS" \
RADIANCE_KTQ_PP2XTP2=1 \
RADIANCE_PIPE_STAGE="0/2" \
RADIANCE_PIPE_SHM="$SHM_PATH" \
RADIANCE_PIPE_RING="$RING" \
  "$RADIANCE_BIN" --config "$S0_CFG" &
PIDS+=($!)

wait_stage_health "Stage 0" "${PIDS[0]}" "$STAGE0_PORT"

echo "Starting Stage 1 (1/2) on GPUs $STAGE1_GPUS (127.0.0.1:$STAGE1_PORT)..."
ROCR_VISIBLE_DEVICES="$STAGE1_GPUS" \
RADIANCE_KTQ_PP2XTP2=1 \
RADIANCE_PIPE_STAGE="1/2" \
RADIANCE_PIPE_SHM="$SHM_PATH" \
RADIANCE_PIPE_RING="$RING" \
  "$RADIANCE_BIN" --config "$S1_CFG" &
PIDS+=($!)

wait_stage_health "Stage 1" "${PIDS[1]}" "$STAGE1_PORT"

echo "Starting dual-stage proxy on http://${PROXY_HOST}:${PROXY_PORT}..."
python3 -B "$SRC/tools/pp2_proxy.py" \
  --host "$PROXY_HOST" \
  --port "$PROXY_PORT" \
  --stage0 "http://127.0.0.1:${STAGE0_PORT}" \
  --stage1 "http://127.0.0.1:${STAGE1_PORT}"
