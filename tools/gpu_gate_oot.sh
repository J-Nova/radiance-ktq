#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# gpu_gate_oot.sh -- unified RDNA 4 (gfx12) GPU test and release gate runner for radiance-ktq.
#
# Orchestrates:
#   1. ctest -L gpu (ktqi dense/MoE/embed/rerank, libr4d_ricursive, libr4d_hy4flash, libr4d_qwen4moe, libr4d_qwen4_prefill, libr4d_bailing)
#   2. tools/chain_scalar_audit_oot.py --check (in --suite full when compile_commands.json is present)
#   3. tools/smoke_docker_oot.sh (optional, when --home or --tarball is provided)
#   4. tools/gpu_check_chaining_matrix.sh --skip-ctest-gpu (optional, when --model and --home are provided)
#   5. tools/gpu_check_kda_fusion.sh (optional, in --suite full when --kda-model and --home are provided)
#   6. Optional plugin smoke parity hook (--parity-cmd)
#
# Emits structured JSON and ASCII-clean Markdown summary reports suitable for PRs and release notes.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
SUITE="quick"
BUILD_DIR=""
HOME_DIR=""
UNCHAINED_HOME=""
TARBALL=""
MODELS=()
KDA_MODEL=""
KDA_FG_MODEL=""
KDA_QKVFG_MODEL=""
TP=1
CARDS="0"
PORT=18093
IMAGE="stilldeadcode/radiance:2.10.1"
CTEST_IMAGE=""
CPUSET_CPUS=""
DIAG_TOKENS=128
DIAG_CONC="1,8"
DIAG_RUNS=2
LOCK_CMD=""
LOCK_NAMES="${RAD_GPU_LOCK_NAMES:-}"
BUILD_LOCK=""
WORK_DIR=""
WORK_DIR_EXPLICIT=0
WORK_ROOT="${RAD_GPU_WORK_ROOT:-}"
FORBID_PORTS="${RAD_GPU_FORBID_PORTS:-}"
FORBID_NAMES="${RAD_GPU_FORBID_NAMES:-}"
JSON_OUT=""
MD_OUT=""
PARITY_CMD=""
SKIP_CTEST_GPU=0
DRY_RUN=0
WRITE_DRY_REPORT=0

# Quick GPU ctest filter: fast kernel correctness checks (~1-2 min). Full runs all -L gpu tests.
QUICK_GPU_REGEX='^(ktqi_gpu_test|ktqi_ks|ktqi_r16|ktqi_aq|ktqi_rerank|embed_ktqi_gpu_test|libr4d_ricursive_gpu_test|libr4d_hy4flash_.*gpu.*|libr4d_qwen4moe_.*gpu.*|libr4d_qwen4_prefill_.*gpu.*|libr4d_bailing_.*gpu.*|libr4d_museglimmer_.*gpu.*)$'

usage() {
  cat <<'EOF'
Usage: gpu_gate_oot.sh [options]

Run the unified RDNA 4 (gfx12) GPU verification gate for radiance-ktq and
emit structured JSON and Markdown reports with clean PASS/FAIL exit codes.
Defaults target a dedicated single-GPU host (--cards 0 --tp 1, no CPU pinning,
no external card lock). Pass --lock-cmd and --lock-names on shared hosts.

Options:
  --suite quick|full         Gate suite to run (default: quick)
  --build-dir DIR            CMake HIP build directory with GPU ctest targets
  --home DIR                 OOT RADIANCE_HOME directory (for smoke/chaining/KDA checks)
  --unchained-home DIR       Optional unchained OOT RADIANCE_HOME for chaining A/B baseline
  --tarball FILE             Optional release .tar.gz for smoke_docker_oot.sh --tarball
  --model PATH               Model .rad path for gpu_check_chaining_matrix.sh (repeatable)
  --kda-model PATH           Primary bailing_ktq .rad model for gpu_check_kda_fusion.sh (full suite)
  --kda-fg-model PATH        Optional 2-way Fg .rad model for gpu_check_kda_fusion.sh
  --kda-qkvfg-model PATH     Optional 3-way QkvFg .rad model for gpu_check_kda_fusion.sh
  --tp N                     Tensor-parallel world size: 1, 2, or 4 (default: 1)
  --cards SPEC               Comma-separated GPU device indices, e.g. 0 or 0,1 (default: 0)
  --port N                   Base validation port in 1024..65534 (default: 18093; KDA uses port+1)
  --image IMAGE              Stock Radiance image (default: stilldeadcode/radiance:2.10.1)
  --ctest-image IMAGE        Optional container image for ctest -L gpu and chain audit (host if unset)
  --cpuset-cpus SPEC         Optional CPU affinity capped at <= 12 cores (unset by default)
  --diagnose-tokens N        Decode tokens per diagnose stream (default: 128)
  --diagnose-concurrency L   Concurrency list capped at <= 8 (default: 1,8)
  --diagnose-runs N          Measured diagnose runs (default: 2)
  --lock-cmd PATH            Optional card lock script supporting: status, acquire <name> <reason>, release <name>
  --lock-names CSV           Comma-separated card lock names (env: RAD_GPU_LOCK_NAMES)
  --build-lock PATH          Optional flock lock file for serialization
  --work-dir DIR             Work/staging directory (default: ${TMPDIR:-/tmp}/ktq-gpu-gate)
  --work-root DIR            Optional required prefix for work dir (env: RAD_GPU_WORK_ROOT)
  --forbid-ports CSV         Comma-separated forbidden ports (env: RAD_GPU_FORBID_PORTS)
  --forbid-names CSV         Comma-separated forbidden substrings (env: RAD_GPU_FORBID_NAMES)
  --json-out FILE            JSON summary output path (default: <work-dir>/gpu_gate_report.json)
  --md-out FILE              Markdown summary output path (default: <work-dir>/gpu_gate_report.md)
  --parity-cmd CMD           Optional plugin smoke parity hook command (bash -lc)
  --skip-ctest-gpu           Skip ctest -L gpu (for smoke/matrix-only live runs)
  --dry-run                  Validate inputs, print planned stages, and exit 0 on CPU-only hosts
  -h, --help                 Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --suite)
      [ "$#" -ge 2 ] || { echo "ERROR: --suite requires a value" >&2; exit 2; }
      SUITE="$2"; shift 2 ;;
    --build-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --build-dir requires a value" >&2; exit 2; }
      BUILD_DIR="$2"; shift 2 ;;
    --home)
      [ "$#" -ge 2 ] || { echo "ERROR: --home requires a value" >&2; exit 2; }
      HOME_DIR="$2"; shift 2 ;;
    --unchained-home)
      [ "$#" -ge 2 ] || { echo "ERROR: --unchained-home requires a value" >&2; exit 2; }
      UNCHAINED_HOME="$2"; shift 2 ;;
    --tarball)
      [ "$#" -ge 2 ] || { echo "ERROR: --tarball requires a value" >&2; exit 2; }
      TARBALL="$2"; shift 2 ;;
    --model)
      [ "$#" -ge 2 ] || { echo "ERROR: --model requires a value" >&2; exit 2; }
      MODELS+=("$2"); shift 2 ;;
    --kda-model)
      [ "$#" -ge 2 ] || { echo "ERROR: --kda-model requires a value" >&2; exit 2; }
      KDA_MODEL="$2"; shift 2 ;;
    --kda-fg-model)
      [ "$#" -ge 2 ] || { echo "ERROR: --kda-fg-model requires a value" >&2; exit 2; }
      KDA_FG_MODEL="$2"; shift 2 ;;
    --kda-qkvfg-model)
      [ "$#" -ge 2 ] || { echo "ERROR: --kda-qkvfg-model requires a value" >&2; exit 2; }
      KDA_QKVFG_MODEL="$2"; shift 2 ;;
    --tp)
      [ "$#" -ge 2 ] || { echo "ERROR: --tp requires a value" >&2; exit 2; }
      TP="$2"; shift 2 ;;
    --cards)
      [ "$#" -ge 2 ] || { echo "ERROR: --cards requires a value" >&2; exit 2; }
      CARDS="$2"; shift 2 ;;
    --port)
      [ "$#" -ge 2 ] || { echo "ERROR: --port requires a value" >&2; exit 2; }
      PORT="$2"; shift 2 ;;
    --image)
      [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }
      IMAGE="$2"; shift 2 ;;
    --ctest-image)
      [ "$#" -ge 2 ] || { echo "ERROR: --ctest-image requires a value" >&2; exit 2; }
      CTEST_IMAGE="$2"; shift 2 ;;
    --cpuset-cpus)
      [ "$#" -ge 2 ] || { echo "ERROR: --cpuset-cpus requires a value" >&2; exit 2; }
      CPUSET_CPUS="$2"; shift 2 ;;
    --diagnose-tokens)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-tokens requires a value" >&2; exit 2; }
      DIAG_TOKENS="$2"; shift 2 ;;
    --diagnose-concurrency)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-concurrency requires a value" >&2; exit 2; }
      DIAG_CONC="$2"; shift 2 ;;
    --diagnose-runs)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-runs requires a value" >&2; exit 2; }
      DIAG_RUNS="$2"; shift 2 ;;
    --lock-cmd)
      [ "$#" -ge 2 ] || { echo "ERROR: --lock-cmd requires a value" >&2; exit 2; }
      LOCK_CMD="$2"; shift 2 ;;
    --lock-names)
      [ "$#" -ge 2 ] || { echo "ERROR: --lock-names requires a value" >&2; exit 2; }
      LOCK_NAMES="$2"; shift 2 ;;
    --build-lock)
      [ "$#" -ge 2 ] || { echo "ERROR: --build-lock requires a value" >&2; exit 2; }
      BUILD_LOCK="$2"; shift 2 ;;
    --work-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }
      WORK_DIR="$2"; WORK_DIR_EXPLICIT=1; WRITE_DRY_REPORT=1; shift 2 ;;
    --work-root)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-root requires a value" >&2; exit 2; }
      WORK_ROOT="$2"; shift 2 ;;
    --forbid-ports)
      [ "$#" -ge 2 ] || { echo "ERROR: --forbid-ports requires a value" >&2; exit 2; }
      FORBID_PORTS="$2"; shift 2 ;;
    --forbid-names)
      [ "$#" -ge 2 ] || { echo "ERROR: --forbid-names requires a value" >&2; exit 2; }
      FORBID_NAMES="$2"; shift 2 ;;
    --json-out)
      [ "$#" -ge 2 ] || { echo "ERROR: --json-out requires a value" >&2; exit 2; }
      JSON_OUT="$2"; WRITE_DRY_REPORT=1; shift 2 ;;
    --md-out)
      [ "$#" -ge 2 ] || { echo "ERROR: --md-out requires a value" >&2; exit 2; }
      MD_OUT="$2"; WRITE_DRY_REPORT=1; shift 2 ;;
    --parity-cmd)
      [ "$#" -ge 2 ] || { echo "ERROR: --parity-cmd requires a value" >&2; exit 2; }
      PARITY_CMD="$2"; shift 2 ;;
    --skip-ctest-gpu)
      SKIP_CTEST_GPU=1; shift ;;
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

case "$SUITE" in
  quick|full) ;;
  *)
    echo "ERROR: --suite must be 'quick' or 'full' (got '$SUITE')" >&2
    exit 2 ;;
esac

case "$TP" in
  1|2|4) ;;
  *)
    echo "ERROR: --tp must be 1, 2, or 4 (got '$TP')" >&2
    exit 2 ;;
esac

if ! [[ "$PORT" =~ ^[1-9][0-9]*$ ]] || [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65534 ]; then
  echo "ERROR: --port must be an integer in 1024..65534 (got '$PORT')" >&2
  exit 2
fi

if ! [[ "$DIAG_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --diagnose-tokens must be a positive integer (got '$DIAG_TOKENS')" >&2
  exit 2
fi

if ! [[ "$DIAG_RUNS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --diagnose-runs must be a positive integer (got '$DIAG_RUNS')" >&2
  exit 2
fi

# Enforce non-empty c <= 8 concurrency cap across gate sweeps (rejects empty and trailing commas).
if [ -z "$DIAG_CONC" ] || [[ "$DIAG_CONC" == *, ]] || [[ "$DIAG_CONC" == ,* ]] || [[ "$DIAG_CONC" == *,,* ]]; then
  echo "ERROR: --diagnose-concurrency must be a comma-separated list of integers in 1..8 (got '$DIAG_CONC')" >&2
  exit 2
fi
IFS=',' read -r -a _CONC_ITEMS <<< "$DIAG_CONC"
for c in "${_CONC_ITEMS[@]}"; do
  c="${c//[[:space:]]/}"
  if ! [[ "$c" =~ ^[1-9][0-9]*$ ]] || [ "$c" -gt 8 ]; then
    echo "ERROR: --diagnose-concurrency values must be integers in 1..8 (got '$c' in '$DIAG_CONC')" >&2
    exit 2
  fi
done

# Validate --cpuset-cpus count <= 12 cores (base-10 arithmetic avoids leading-zero octal bugs).
count_cpuset_cores() {
  local spec="$1"
  local total=0
  local part a b
  IFS=',' read -r -a _parts <<< "$spec"
  for part in "${_parts[@]}"; do
    part="${part//[[:space:]]/}"
    if [[ "$part" =~ ^[0-9]+-[0-9]+$ ]]; then
      a="${part%-*}"
      b="${part#*-}"
      if [ "$((10#$b))" -lt "$((10#$a))" ]; then
        return 1
      fi
      total=$((total + 10#$b - 10#$a + 1))
    elif [[ "$part" =~ ^[0-9]+$ ]]; then
      total=$((total + 1))
    else
      return 1
    fi
  done
  echo "$total"
}

CPU_COUNT=0
if [ -n "$CPUSET_CPUS" ]; then
  CPU_COUNT="$(count_cpuset_cores "$CPUSET_CPUS" || echo 0)"
  if [ "$CPU_COUNT" -lt 1 ] || [ "$CPU_COUNT" -gt 12 ]; then
    echo "ERROR: --cpuset-cpus must specify 1..12 cores (got '$CPUSET_CPUS' = $CPU_COUNT cores)" >&2
    exit 2
  fi
fi

AUDIT_JOBS="$CPU_COUNT"
if [ "$AUDIT_JOBS" -lt 1 ]; then
  AUDIT_JOBS="$(nproc 2>/dev/null || echo 4)"
  if [ "$AUDIT_JOBS" -gt 12 ]; then
    AUDIT_JOBS=12
  fi
fi

if [[ "$CARDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  ROCR_DEVS="$CARDS"
else
  echo "ERROR: unsupported --cards '$CARDS' (expected comma-separated device indices, e.g. 0 or 0,1)" >&2
  exit 2
fi
FIRST_DEV="${ROCR_DEVS%%,*}"
IFS=',' read -r -a _DEV_ARR <<< "$ROCR_DEVS"
NUM_CARDS="${#_DEV_ARR[@]}"
MIN_LOCKS=$(( (NUM_CARDS + 1) / 2 ))

if [ "$TP" -gt "$NUM_CARDS" ]; then
  echo "ERROR: --tp $TP exceeds available cards in --cards '$CARDS' ($NUM_CARDS card(s))" >&2
  exit 2
fi

LOCK_LIST=()
if [ -n "$LOCK_NAMES" ]; then
  IFS=',' read -r -a _raw_locks <<< "$LOCK_NAMES"
  for _ln in "${_raw_locks[@]}"; do
    _ln="${_ln//[[:space:]]/}"
    [ -n "$_ln" ] && LOCK_LIST+=("$_ln")
  done
  if [ "${#LOCK_LIST[@]}" -lt "$MIN_LOCKS" ]; then
    echo "ERROR: --cards '$CARDS' ($NUM_CARDS card(s)) requires at least $MIN_LOCKS lock name(s) in --lock-names (got ${#LOCK_LIST[@]})" >&2
    exit 2
  fi
elif [ -n "$LOCK_CMD" ]; then
  echo "ERROR: --lock-names <csv> is required when --lock-cmd is set (need at least $MIN_LOCKS lock name(s))" >&2
  exit 2
fi

if [ -n "$FORBID_PORTS" ]; then
  IFS=',' read -r -a _FPORTS <<< "$FORBID_PORTS"
  for fp in "${_FPORTS[@]}"; do
    fp="${fp//[[:space:]]/}"
    [ -n "$fp" ] || continue
    if [ "$PORT" = "$fp" ] || [ "$((PORT + 1))" = "$fp" ]; then
      echo "ERROR: --port $PORT (or $((PORT + 1))) collides with forbidden port $fp" >&2
      exit 2
    fi
  done
fi

check_forbid_names() {
  [ -n "$FORBID_NAMES" ] || return 0
  local needle val
  IFS=',' read -r -a _FNAMES <<< "$FORBID_NAMES"
  for needle in "${_FNAMES[@]}"; do
    needle="${needle#"${needle%%[![:space:]]*}"}"
    needle="${needle%"${needle##*[![:space:]]}"}"
    [ -n "$needle" ] || continue
    for val in "$BUILD_DIR" "$HOME_DIR" "$UNCHAINED_HOME" "$TARBALL" "$KDA_MODEL" "$KDA_FG_MODEL" "$KDA_QKVFG_MODEL" "$WORK_DIR" "$JSON_OUT" "$MD_OUT" "$PARITY_CMD" "${MODELS[@]:-}"; do
      if [ -n "$val" ] && [[ "$val" == *"$needle"* ]]; then
        echo "ERROR: argument '$val' matches forbidden substring '$needle' (--forbid-names)" >&2
        exit 2
      fi
    done
  done
}
check_forbid_names

norm_abs_path() {
  python3 -B -c 'import os, sys; print(os.path.realpath(os.path.abspath(sys.argv[1])))' "$1"
}

if [ -z "$WORK_DIR" ]; then
  if [ -n "$WORK_ROOT" ]; then
    WORK_DIR="${WORK_ROOT%/}/ktq-gpu-gate"
  else
    WORK_DIR="${TMPDIR:-/tmp}/ktq-gpu-gate"
  fi
fi

WORK_DIR="$(norm_abs_path "$WORK_DIR")"
if [ -n "$WORK_ROOT" ]; then
  WORK_ROOT_NORM="$(norm_abs_path "$WORK_ROOT")"
  if [ "$DRY_RUN" -eq 0 ] || [ "$WORK_DIR_EXPLICIT" -eq 1 ]; then
    case "$WORK_DIR" in
      "$WORK_ROOT_NORM"|"$WORK_ROOT_NORM"/*) ;;
      *)
        echo "ERROR: --work-dir '$WORK_DIR' must be under --work-root '$WORK_ROOT_NORM'" >&2
        exit 2 ;;
    esac
  fi
else
  WORK_ROOT_NORM=""
fi

if [ -z "$JSON_OUT" ]; then
  JSON_OUT="${WORK_DIR}/gpu_gate_report.json"
else
  JSON_OUT="$(norm_abs_path "$JSON_OUT")"
fi
if [ -z "$MD_OUT" ]; then
  MD_OUT="${WORK_DIR}/gpu_gate_report.md"
else
  MD_OUT="$(norm_abs_path "$MD_OUT")"
fi

if [ "$DRY_RUN" -eq 0 ]; then
  if [ "$SKIP_CTEST_GPU" -eq 0 ] && [ -z "$BUILD_DIR" ]; then
    echo "ERROR: --build-dir is required for live execution (or pass --skip-ctest-gpu / --dry-run)" >&2
    exit 2
  fi
  if [ -n "$BUILD_DIR" ]; then
    [ -d "$BUILD_DIR" ] || { echo "ERROR: --build-dir does not exist: $BUILD_DIR" >&2; exit 1; }
    BUILD_DIR="$(norm_abs_path "$BUILD_DIR")"
  fi
  if [ -n "$HOME_DIR" ]; then
    [ -d "$HOME_DIR" ] || { echo "ERROR: --home directory does not exist: $HOME_DIR" >&2; exit 1; }
    HOME_DIR="$(norm_abs_path "$HOME_DIR")"
  fi
  if [ -n "$UNCHAINED_HOME" ]; then
    [ -d "$UNCHAINED_HOME" ] || { echo "ERROR: --unchained-home directory does not exist: $UNCHAINED_HOME" >&2; exit 1; }
    UNCHAINED_HOME="$(norm_abs_path "$UNCHAINED_HOME")"
  fi
  if [ -n "$TARBALL" ]; then
    [ -f "$TARBALL" ] || { echo "ERROR: --tarball file does not exist: $TARBALL" >&2; exit 1; }
    TARBALL="$(norm_abs_path "$TARBALL")"
  fi
  if [ -n "$LOCK_CMD" ]; then
    [ -f "$LOCK_CMD" ] || { echo "ERROR: --lock-cmd not found: $LOCK_CMD" >&2; exit 1; }
    LOCK_CMD="$(norm_abs_path "$LOCK_CMD")"
  fi
  if [ "${#MODELS[@]}" -gt 0 ]; then
    NORM_MODELS=()
    for m in "${MODELS[@]}"; do
      [ -f "$m" ] || { echo "ERROR: --model not found: $m" >&2; exit 1; }
      NORM_MODELS+=("$(norm_abs_path "$m")")
    done
    MODELS=("${NORM_MODELS[@]}")
  fi
  if [ -n "$KDA_MODEL" ]; then
    [ -f "$KDA_MODEL" ] || { echo "ERROR: --kda-model not found: $KDA_MODEL" >&2; exit 1; }
    KDA_MODEL="$(norm_abs_path "$KDA_MODEL")"
  fi
  if [ -n "$KDA_FG_MODEL" ]; then
    [ -f "$KDA_FG_MODEL" ] || { echo "ERROR: --kda-fg-model not found: $KDA_FG_MODEL" >&2; exit 1; }
    KDA_FG_MODEL="$(norm_abs_path "$KDA_FG_MODEL")"
  fi
  if [ -n "$KDA_QKVFG_MODEL" ]; then
    [ -f "$KDA_QKVFG_MODEL" ] || { echo "ERROR: --kda-qkvfg-model not found: $KDA_QKVFG_MODEL" >&2; exit 1; }
    KDA_QKVFG_MODEL="$(norm_abs_path "$KDA_QKVFG_MODEL")"
  fi
  if [ -z "$LOCK_CMD" ]; then
    echo "WARNING: --lock-cmd not set; running live GPU stages without external card locks (dedicated host mode)" >&2
  fi
fi

# JSON-lines stage log avoids TSV/newline injection completely.
STAGE_JSONL=""
if [ "$DRY_RUN" -eq 0 ] || [ "$WRITE_DRY_REPORT" -eq 1 ]; then
  mkdir -p "$WORK_DIR" "$WORK_DIR/tmp" "$WORK_DIR/hf" "$(dirname "$JSON_OUT")" "$(dirname "$MD_OUT")"
  STAGE_JSONL="${WORK_DIR}/stages.jsonl"
  : > "$STAGE_JSONL"
  export TMPDIR="${WORK_DIR}/tmp"
  export HF_HOME="${WORK_DIR}/hf"
fi

LOCK_OWNER="${OWNER:-${USER:-oot}}"
CTEST_CONT_NAME="rad-oot-gpu-gate-ctest-$$"
LOCK_HELD=()
cleanup() {
  local rc=$?
  docker rm -f "$CTEST_CONT_NAME" >/dev/null 2>&1 || true
  local i
  if [ "${#LOCK_HELD[@]}" -gt 0 ] && [ -n "$LOCK_CMD" ]; then
    for ((i=${#LOCK_HELD[@]} - 1; i >= 0; i--)); do
      OWNER="$LOCK_OWNER" bash "$LOCK_CMD" release "${LOCK_HELD[$i]}" >/dev/null 2>&1 || true
    done
  fi
  exit "$rc"
}
trap cleanup EXIT

acquire_locks() {
  [ -n "$LOCK_CMD" ] && [ "${#LOCK_LIST[@]}" -gt 0 ] || return 0
  bash "$LOCK_CMD" status
  local ln
  for ln in "${LOCK_LIST[@]}"; do
    OWNER="$LOCK_OWNER" bash "$LOCK_CMD" acquire "$ln" "gpu_gate_oot (${SUITE})"
    LOCK_HELD+=("$ln")
  done
}

release_locks() {
  local i
  [ "${#LOCK_HELD[@]}" -gt 0 ] && [ -n "$LOCK_CMD" ] || return 0
  for ((i=${#LOCK_HELD[@]} - 1; i >= 0; i--)); do
    OWNER="$LOCK_OWNER" bash "$LOCK_CMD" release "${LOCK_HELD[$i]}" || true
  done
  LOCK_HELD=()
}

record_stage() {
  local name="$1"
  local status="$2"
  local rc="$3"
  local dur="$4"
  local cmd="$5"
  local note="$6"
  if [ -n "$STAGE_JSONL" ]; then
    python3 -B - "$STAGE_JSONL" "$name" "$status" "$rc" "$dur" "$cmd" "$note" <<'PY'
import json, sys
path, name, status, rc, dur, cmd, note = sys.argv[1:8]
rec = {
    "name": name,
    "status": status,
    "exit_code": int(rc),
    "duration_sec": float(dur),
    "command": cmd,
    "note": note,
}
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(rec) + "\n")
PY
  fi
}

FAILURES=0

run_stage_cmd() {
  local name="$1"
  local note="$2"
  local disp_cmd="$3"
  shift 3

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] stage=${name}: ${disp_cmd}"
    record_stage "$name" "DRY_RUN" "0" "0.00" "$disp_cmd" "$note"
    return 0
  fi

  echo "=== [${name}] ${note} ==="
  local t0 t1 dur rc
  t0="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"
  set +e
  "$@"
  rc=$?
  set -e
  t1="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"
  dur="$(python3 -B -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}")' "$t0" "$t1")"
  if [ "$rc" -eq 0 ]; then
    echo "=== [${name}] PASS (${dur}s) ==="
    record_stage "$name" "PASS" "0" "$dur" "$disp_cmd" "$note"
  else
    echo "=== [${name}] FAIL (rc=${rc}, ${dur}s) ===" >&2
    record_stage "$name" "FAIL" "$rc" "$dur" "$disp_cmd" "$note"
    FAILURES=$((FAILURES + 1))
  fi
}

skip_stage() {
  local name="$1"
  local reason="$2"
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] stage=${name}: SKIP (${reason})"
  else
    echo "=== [${name}] SKIP (${reason}) ==="
  fi
  record_stage "$name" "SKIP" "0" "0.00" "" "$reason"
}

build_ctest_cmd() {
  local bdir="$1"
  CTEST_CMD=()
  if [ -n "$BUILD_LOCK" ]; then
    CTEST_CMD+=(flock "$BUILD_LOCK")
  fi
  if [ -n "$CTEST_IMAGE" ]; then
    CTEST_CMD+=(
      docker run --rm --name "$CTEST_CONT_NAME" --network none --init
      -u "$(id -u):$(id -g)" --group-add 44 --group-add 992
    )
    [ -n "$CPUSET_CPUS" ] && CTEST_CMD+=(--cpuset-cpus "$CPUSET_CPUS")
    CTEST_CMD+=(
      --device=/dev/kfd --device=/dev/dri
      --security-opt seccomp=unconfined --ulimit memlock=-1:-1
      -v "$bdir:$bdir"
      -v "${WORK_DIR}/tmp:${WORK_DIR}/tmp"
      -e "ROCR_VISIBLE_DEVICES=$FIRST_DEV"
      -e "TMPDIR=${WORK_DIR}/tmp"
      --entrypoint ctest "$CTEST_IMAGE"
      --test-dir "$bdir" -L gpu --output-on-failure
    )
  else
    CTEST_CMD+=(env "ROCR_VISIBLE_DEVICES=$FIRST_DEV" ctest --test-dir "$bdir" -L gpu --output-on-failure)
  fi
  if [ "$SUITE" = "quick" ]; then
    CTEST_CMD+=(-R "$QUICK_GPU_REGEX")
  fi
}

build_audit_cmd() {
  local bdir="$1"
  AUDIT_CMD=()
  if [ -n "$BUILD_LOCK" ]; then
    AUDIT_CMD+=(flock "$BUILD_LOCK")
  fi
  if [ -n "$CTEST_IMAGE" ]; then
    AUDIT_CMD+=(
      docker run --rm --network none
      -u "$(id -u):$(id -g)"
    )
    [ -n "$CPUSET_CPUS" ] && AUDIT_CMD+=(--cpuset-cpus "$CPUSET_CPUS")
    AUDIT_CMD+=(
      -v "$SRC:$SRC:ro"
      -v "$bdir:$bdir:ro"
      -v "${WORK_DIR}:${WORK_DIR}"
      -e "J=$AUDIT_JOBS"
      -e "TMPDIR=${WORK_DIR}/tmp"
      --entrypoint python3 "$CTEST_IMAGE"
      -B "$SRC/tools/chain_scalar_audit_oot.py" "$bdir" "${WORK_DIR}/chain-audit" --check
    )
  else
    AUDIT_CMD+=(env "J=$AUDIT_JOBS" python3 -B "$SRC/tools/chain_scalar_audit_oot.py" "$bdir" "${WORK_DIR}/chain-audit" --check)
  fi
}

build_spill_audit_cmd() {
  local kdir="$1"
  shift
  SPILL_CMD=()
  if [ -n "$BUILD_LOCK" ]; then
    SPILL_CMD+=(flock "$BUILD_LOCK")
  fi
  if [ -n "$CTEST_IMAGE" ]; then
    SPILL_CMD+=(
      docker run --rm --network none
      -u "$(id -u):$(id -g)"
    )
    [ -n "$CPUSET_CPUS" ] && SPILL_CMD+=(--cpuset-cpus "$CPUSET_CPUS")
    SPILL_CMD+=(
      -v "$SRC:$SRC:ro"
      -v "$kdir:$kdir:ro"
      -e "TMPDIR=${WORK_DIR}/tmp"
      -v "${WORK_DIR}/tmp:${WORK_DIR}/tmp"
      --entrypoint python3 "$CTEST_IMAGE"
      -B "$SRC/tools/spill_audit_oot.py" "$@" --check --check-scratch --check-waterfall
    )
  else
    SPILL_CMD+=(python3 -B "$SRC/tools/spill_audit_oot.py" "$@" --check --check-scratch --check-waterfall)
  fi
}

run_parity_hook() {
  KTQ_GATE_SUITE="$SUITE" \
  KTQ_GATE_HOME="$HOME_DIR" \
  KTQ_GATE_IMAGE="$IMAGE" \
  KTQ_GATE_CARDS="$CARDS" \
  KTQ_GATE_TP="$TP" \
  KTQ_GATE_PORT="$PORT" \
  KTQ_GATE_WORK_DIR="$WORK_DIR" \
  KTQ_GATE_LOCK_CMD="$LOCK_CMD" \
  KTQ_GATE_LOCK_NAMES="$LOCK_NAMES" \
    bash -lc "$PARITY_CMD"
}

GATE_T0="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] gpu_gate_oot.sh suite=${SUITE} cards=${CARDS} (devs=${ROCR_DEVS}) tp=${TP} cpuset=${CPUSET_CPUS:-unset} conc=${DIAG_CONC}"
  echo "[dry-run] target image: ${IMAGE} (ctest_image=${CTEST_IMAGE:-host})"
  if [ -n "$LOCK_CMD" ]; then
    echo "[dry-run] card locks: cmd=${LOCK_CMD} names=${LOCK_LIST[*]} verbs=status/acquire/release"
  else
    echo "[dry-run] card locks: none (dedicated host mode)"
  fi
  echo "[dry-run] reports: json=${JSON_OUT} md=${MD_OUT}"
fi

# 1. GPU CTest suite (ktqi + libr4d_ricursive + libr4d_hy4flash + libr4d_qwen4moe + libr4d_qwen4_prefill + libr4d_bailing)
if [ "$SKIP_CTEST_GPU" -eq 1 ]; then
  skip_stage "ctest_gpu_${SUITE}" "skipped via --skip-ctest-gpu"
else
  DISP_BUILD="${BUILD_DIR:-<build-dir>}"
  build_ctest_cmd "$DISP_BUILD"
  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$SUITE" = "quick" ]; then
      run_stage_cmd "ctest_gpu_quick" "fast GPU ctest subset (ktqi + libr4d_*)" "${CTEST_CMD[*]}" "${CTEST_CMD[@]}"
    else
      run_stage_cmd "ctest_gpu_full" "full GPU ctest matrix (all -L gpu targets)" "${CTEST_CMD[*]}" "${CTEST_CMD[@]}"
    fi
  else
    acquire_locks
    if [ "$SUITE" = "quick" ]; then
      run_stage_cmd "ctest_gpu_quick" "fast GPU ctest subset (ktqi + libr4d_*)" "${CTEST_CMD[*]}" "${CTEST_CMD[@]}"
    else
      run_stage_cmd "ctest_gpu_full" "full GPU ctest matrix (all -L gpu targets)" "${CTEST_CMD[*]}" "${CTEST_CMD[@]}"
    fi
    release_locks
  fi
fi

# 2. Chained scalar-load ISA audit (full suite when compile_commands.json is available)
if [ "$SUITE" = "full" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    build_audit_cmd "${BUILD_DIR:-<build-dir>}"
    run_stage_cmd "chain_scalar_audit" "ISA scalar-load audit across all OOT HIP units" "${AUDIT_CMD[*]}" "${AUDIT_CMD[@]}"
  elif [ -n "$BUILD_DIR" ] && [ -f "$BUILD_DIR/compile_commands.json" ]; then
    build_audit_cmd "$BUILD_DIR"
    run_stage_cmd "chain_scalar_audit" "ISA scalar-load audit across all OOT HIP units" "${AUDIT_CMD[*]}" "${AUDIT_CMD[@]}"
  else
    skip_stage "chain_scalar_audit" "compile_commands.json not present in --build-dir"
  fi
fi

# 2b. Register spill, private scratch, and waterfall audit (full suite when kernel plugins are available)
if [ "$SUITE" = "full" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    DISP_KDIR="${HOME_DIR:-<home-dir>}/kernels"
    build_spill_audit_cmd "$DISP_KDIR" \
      "${DISP_KDIR}/ktqi.so" "${DISP_KDIR}/libr4d_qwen4moe.so" "${DISP_KDIR}/libr4d_ricursive.so"
    run_stage_cmd "spill_audit" "register spill, scratch, and waterfall audit across strict OOT kernel plugins" "${SPILL_CMD[*]}" "${SPILL_CMD[@]}"
  elif [ -n "$HOME_DIR" ] && [ -d "$HOME_DIR/kernels" ]; then
    SPILL_TARGETS=()
    for kso in ktqi.so libr4d_qwen4moe.so libr4d_ricursive.so; do
      [ -f "$HOME_DIR/kernels/$kso" ] && SPILL_TARGETS+=("$HOME_DIR/kernels/$kso")
    done
    if [ "${#SPILL_TARGETS[@]}" -gt 0 ]; then
      build_spill_audit_cmd "$HOME_DIR/kernels" "${SPILL_TARGETS[@]}"
      run_stage_cmd "spill_audit" "register spill, scratch, and waterfall audit across strict OOT kernel plugins" "${SPILL_CMD[*]}" "${SPILL_CMD[@]}"
    else
      skip_stage "spill_audit" "no strict OOT kernel plugins found under --home/kernels"
    fi
  else
    skip_stage "spill_audit" "no --home/kernels directory supplied"
  fi
fi

# 3. Stock Docker plugin smoke check (when --home or --tarball is provided)
if [ -n "$HOME_DIR" ] || [ -n "$TARBALL" ]; then
  SMOKE_ARGS=(bash "$SRC/tools/smoke_docker_oot.sh" --image "$IMAGE" --src "$SRC" --work-dir "${WORK_DIR}/smoke")
  [ -n "$HOME_DIR" ] && SMOKE_ARGS+=(--home "$HOME_DIR")
  [ -n "$TARBALL" ] && SMOKE_ARGS+=(--tarball "$TARBALL")
  run_stage_cmd "plugin_smoke_docker" "stock container rad-info, rad-schemas, and overlay smoke" "${SMOKE_ARGS[*]}" "${SMOKE_ARGS[@]}"
else
  skip_stage "plugin_smoke_docker" "no --home or --tarball supplied"
fi

# 4. ABI 48 chaining matrix check (always --skip-ctest-gpu since Stage 1 owns ctest -L gpu)
if [ "${#MODELS[@]}" -gt 0 ] && [ -n "$HOME_DIR" ]; then
  CHAIN_ARGS=(
    bash "$SRC/tools/gpu_check_chaining_matrix.sh"
    --skip-ctest-gpu
    --home "$HOME_DIR"
    --tp "$TP"
    --cards "$CARDS"
    --port "$PORT"
    --image "$IMAGE"
    --diagnose-tokens "$DIAG_TOKENS"
    --diagnose-concurrency "$DIAG_CONC"
    --diagnose-runs "$DIAG_RUNS"
    --work-dir "${WORK_DIR}/chaining-matrix"
  )
  [ -n "$CPUSET_CPUS" ] && CHAIN_ARGS+=(--cpuset-cpus "$CPUSET_CPUS")
  [ -n "$UNCHAINED_HOME" ] && CHAIN_ARGS+=(--unchained-home "$UNCHAINED_HOME")
  [ -n "$LOCK_CMD" ] && CHAIN_ARGS+=(--lock-cmd "$LOCK_CMD")
  [ -n "$LOCK_NAMES" ] && CHAIN_ARGS+=(--lock-names "$LOCK_NAMES")
  [ -n "$BUILD_LOCK" ] && CHAIN_ARGS+=(--build-lock "$BUILD_LOCK")
  [ -n "$WORK_ROOT_NORM" ] && CHAIN_ARGS+=(--work-root "$WORK_ROOT_NORM")
  [ -n "$FORBID_PORTS" ] && CHAIN_ARGS+=(--forbid-ports "$FORBID_PORTS")
  [ -n "$FORBID_NAMES" ] && CHAIN_ARGS+=(--forbid-names "$FORBID_NAMES")
  for m in "${MODELS[@]}"; do
    CHAIN_ARGS+=(--model "$m")
  done
  run_stage_cmd "gpu_check_chaining_matrix" "ABI 48 chaining c1/c8 A/B and greedy parity matrix" "${CHAIN_ARGS[*]}" "${CHAIN_ARGS[@]}"
else
  skip_stage "gpu_check_chaining_matrix" "requires --home and at least one --model"
fi

# 5. bailing_ktq KDA fusion parity & speed check (full suite when --kda-model and --home are provided)
if [ "$SUITE" = "full" ]; then
  if [ -n "$KDA_MODEL" ] && [ -n "$HOME_DIR" ]; then
    KDA_ARGS=(
      bash "$SRC/tools/gpu_check_kda_fusion.sh"
      --model "$KDA_MODEL"
      --home "$HOME_DIR"
      --tp "$TP"
      --cards "$CARDS"
      --port "$((PORT + 1))"
      --image "$IMAGE"
      --diagnose-tokens "$DIAG_TOKENS"
      --diagnose-concurrency "1"
      --diagnose-runs "$DIAG_RUNS"
      --work-dir "${WORK_DIR}/kda-fusion"
    )
    [ -n "$CPUSET_CPUS" ] && KDA_ARGS+=(--cpuset-cpus "$CPUSET_CPUS")
    [ -n "$KDA_FG_MODEL" ] && KDA_ARGS+=(--fg-model "$KDA_FG_MODEL")
    [ -n "$KDA_QKVFG_MODEL" ] && KDA_ARGS+=(--qkvfg-model "$KDA_QKVFG_MODEL")
    [ -n "$LOCK_CMD" ] && KDA_ARGS+=(--lock-cmd "$LOCK_CMD")
    [ -n "$LOCK_NAMES" ] && KDA_ARGS+=(--lock-names "$LOCK_NAMES")
    [ -n "$BUILD_LOCK" ] && KDA_ARGS+=(--build-lock "$BUILD_LOCK")
    [ -n "$WORK_ROOT_NORM" ] && KDA_ARGS+=(--work-root "$WORK_ROOT_NORM")
    [ -n "$FORBID_PORTS" ] && KDA_ARGS+=(--forbid-ports "$FORBID_PORTS")
    [ -n "$FORBID_NAMES" ] && KDA_ARGS+=(--forbid-names "$FORBID_NAMES")
    run_stage_cmd "gpu_check_kda_fusion" "bailing_ktq KDA fusion parity and A/B speed check" "${KDA_ARGS[*]}" "${KDA_ARGS[@]}"
  else
    skip_stage "gpu_check_kda_fusion" "requires --home and --kda-model"
  fi
fi

# 6. Optional plugin smoke parity hook
if [ -n "$PARITY_CMD" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    run_stage_cmd "plugin_parity_hook" "custom plugin smoke parity hook" "$PARITY_CMD" bash -lc "$PARITY_CMD"
  else
    run_stage_cmd "plugin_parity_hook" "custom plugin smoke parity hook" "$PARITY_CMD" run_parity_hook
  fi
else
  skip_stage "plugin_parity_hook" "no --parity-cmd supplied"
fi

GATE_T1="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"
GATE_DUR="$(python3 -B -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}")' "$GATE_T0" "$GATE_T1")"

if [ "$DRY_RUN" -eq 1 ]; then
  OVERALL_STATUS="DRY_RUN"
elif [ "$FAILURES" -eq 0 ]; then
  OVERALL_STATUS="PASS"
else
  OVERALL_STATUS="FAIL"
fi

if [ -n "$STAGE_JSONL" ]; then
  python3 -B - "$STAGE_JSONL" "$JSON_OUT" "$MD_OUT" "$SUITE" "$OVERALL_STATUS" "$DRY_RUN" "$IMAGE" "$CARDS" "$TP" "$CPUSET_CPUS" "$DIAG_CONC" "$GATE_DUR" <<'PY'
import datetime
import json
import sys
from pathlib import Path

(
    stage_jsonl,
    json_out,
    md_out,
    suite,
    overall,
    dry_run,
    image,
    cards,
    tp,
    cpuset,
    conc,
    dur,
) = sys.argv[1:13]

stages = []
for raw in Path(stage_jsonl).read_text(encoding="utf-8").splitlines():
    if not raw.strip():
        continue
    stages.append(json.loads(raw))

ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
report = {
    "schema_version": 1,
    "tool": "gpu_gate_oot.sh",
    "timestamp_utc": ts,
    "mode": "dry_run" if dry_run == "1" else "live",
    "suite": suite,
    "status": overall,
    "duration_sec": float(dur),
    "config": {
        "image": image,
        "cards": cards,
        "tp": int(tp),
        "cpuset_cpus": cpuset or None,
        "diagnose_concurrency": conc,
    },
    "stages": stages,
}

Path(json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

md_lines = [
    f"# GPU Gate Report (`{suite}`: {overall})",
    "",
    f"- Timestamp (UTC): `{ts}`",
    f"- Mode: `{report['mode']}`",
    f"- Image: `{image}`",
    f"- Cards / TP: `{cards}` / `TP{tp}` (cpuset `{cpuset or 'unset'}`, conc `{conc}`)",
    f"- Total duration: `{float(dur):.2f}s`",
    "",
    "| Stage | Status | Exit | Duration (s) | Notes |",
    "|---|---|---:|---:|---|",
]
for st in stages:
    note_clean = st["note"].replace("|", "/").replace("\n", " ")
    md_lines.append(
        f"| `{st['name']}` | **{st['status']}** | {st['exit_code']} | {st['duration_sec']:.2f} | {note_clean} |"
    )
md_lines.append("")
Path(md_out).write_text("\n".join(md_lines), encoding="utf-8")
PY
  echo "Wrote JSON report: ${JSON_OUT}"
  echo "Wrote Markdown report: ${MD_OUT}"
fi

if [ "$OVERALL_STATUS" = "FAIL" ]; then
  echo "=== GPU GATE FAILED (${FAILURES} stage(s) failed) ===" >&2
  exit 1
elif [ "$OVERALL_STATUS" = "DRY_RUN" ]; then
  echo "=== GPU GATE DRY-RUN OK (suite=${SUITE}) ==="
  exit 0
else
  echo "=== GPU GATE PASSED (suite=${SUITE}, ${GATE_DUR}s) ==="
  exit 0
fi
