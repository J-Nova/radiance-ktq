#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# gpu_check_kda_fusion.sh -- parameterized RDNA 4 GPU host parity and A/B speed check
# for bailing_ktq KDA projection fusion modes (Unfused / Fg / QkvFg).
set -euo pipefail

MODEL=""
FG_MODEL=""
QKVFG_MODEL=""
HOME_DIR=""
TP=1
PORT=18092
CARDS="0"
LOCK_CMD=""
LOCK_NAMES="${RAD_GPU_LOCK_NAMES:-}"
BUILD_LOCK=""
IMAGE="stilldeadcode/radiance:2.10.1"
CPUSET_CPUS=""
WORK_DIR=""
WORK_ROOT="${RAD_GPU_WORK_ROOT:-}"
FORBID_PORTS="${RAD_GPU_FORBID_PORTS:-}"
FORBID_NAMES="${RAD_GPU_FORBID_NAMES:-}"
DIAG_TOKENS=128
DIAG_PREFILL="1024,4096"
DIAG_CONC="1"
DIAG_RUNS=2
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: gpu_check_kda_fusion.sh [options]

Run parameterized RDNA 4 GPU parity and decode/prefill A/B checks across
bailing_ktq KDA projection modes (Unfused, 2-way Fg, 3-way QkvFg).

Options:
  --model PATH             Primary .rad model path (baseline, typically Unfused)
  --fg-model PATH          Optional 2-way attn_fg .rad model path for A/B parity
  --qkvfg-model PATH       Optional 3-way attn_qkvfg .rad model path for A/B parity
  --home DIR               OOT RADIANCE_HOME directory (or colon-separated search path)
  --tp N                   Tensor-parallel world size: 1, 2, or 4 (default: 1)
  --port N                 Validation port (default: 18092)
  --cards SPEC             Comma-separated GPU device indices, e.g. 0, 0,1, 0,1,2,3 (default: 0)
  --lock-cmd PATH          Optional card lock script supporting: status, acquire <name> <reason>, release <name>
  --lock-names CSV         Comma-separated lock names to acquire/release (env: RAD_GPU_LOCK_NAMES)
  --build-lock PATH        Optional flock lock file for serialization
  --image IMAGE            Runtime container image (default: stilldeadcode/radiance:2.10.1)
  --cpuset-cpus SPEC       Optional CPU affinity capped at <= 12 cores (unset by default)
  --work-dir DIR           Output and temp directory (default: $RAD_GPU_WORK_DIR or $TMPDIR/rad-oot-gpu-check)
  --work-root DIR          Optional required prefix for work/TMPDIR/HF_HOME (env: RAD_GPU_WORK_ROOT)
  --forbid-ports CSV       Comma-separated forbidden ports (env: RAD_GPU_FORBID_PORTS)
  --forbid-names CSV       Comma-separated forbidden path/name substrings (env: RAD_GPU_FORBID_NAMES)
  --diagnose-tokens N      Decode tokens per diagnose point (default: 128)
  --diagnose-prefill LIST  Prefill lengths (default: 1024,4096)
  --diagnose-concurrency L Concurrency sweep (default: 1)
  --diagnose-runs N        Measured diagnose runs (default: 2)
  --dry-run                Validate inputs and print planned commands without running GPU work
  -h, --help               Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --model)
      [ "$#" -ge 2 ] || { echo "ERROR: --model requires a value" >&2; exit 2; }
      MODEL="$2"; shift 2 ;;
    --fg-model)
      [ "$#" -ge 2 ] || { echo "ERROR: --fg-model requires a value" >&2; exit 2; }
      FG_MODEL="$2"; shift 2 ;;
    --qkvfg-model)
      [ "$#" -ge 2 ] || { echo "ERROR: --qkvfg-model requires a value" >&2; exit 2; }
      QKVFG_MODEL="$2"; shift 2 ;;
    --home)
      [ "$#" -ge 2 ] || { echo "ERROR: --home requires a value" >&2; exit 2; }
      HOME_DIR="$2"; shift 2 ;;
    --tp)
      [ "$#" -ge 2 ] || { echo "ERROR: --tp requires a value" >&2; exit 2; }
      TP="$2"; shift 2 ;;
    --port)
      [ "$#" -ge 2 ] || { echo "ERROR: --port requires a value" >&2; exit 2; }
      PORT="$2"; shift 2 ;;
    --cards)
      [ "$#" -ge 2 ] || { echo "ERROR: --cards requires a value" >&2; exit 2; }
      CARDS="$2"; shift 2 ;;
    --lock-cmd)
      [ "$#" -ge 2 ] || { echo "ERROR: --lock-cmd requires a value" >&2; exit 2; }
      LOCK_CMD="$2"; shift 2 ;;
    --lock-names)
      [ "$#" -ge 2 ] || { echo "ERROR: --lock-names requires a value" >&2; exit 2; }
      LOCK_NAMES="$2"; shift 2 ;;
    --build-lock)
      [ "$#" -ge 2 ] || { echo "ERROR: --build-lock requires a value" >&2; exit 2; }
      BUILD_LOCK="$2"; shift 2 ;;
    --image)
      [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }
      IMAGE="$2"; shift 2 ;;
    --cpuset-cpus)
      [ "$#" -ge 2 ] || { echo "ERROR: --cpuset-cpus requires a value" >&2; exit 2; }
      CPUSET_CPUS="$2"; shift 2 ;;
    --work-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }
      WORK_DIR="$2"; shift 2 ;;
    --work-root)
      [ "$#" -ge 2 ] || { echo "ERROR: --work-root requires a value" >&2; exit 2; }
      WORK_ROOT="$2"; shift 2 ;;
    --forbid-ports)
      [ "$#" -ge 2 ] || { echo "ERROR: --forbid-ports requires a value" >&2; exit 2; }
      FORBID_PORTS="$2"; shift 2 ;;
    --forbid-names)
      [ "$#" -ge 2 ] || { echo "ERROR: --forbid-names requires a value" >&2; exit 2; }
      FORBID_NAMES="$2"; shift 2 ;;
    --diagnose-tokens)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-tokens requires a value" >&2; exit 2; }
      DIAG_TOKENS="$2"; shift 2 ;;
    --diagnose-prefill)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-prefill requires a value" >&2; exit 2; }
      DIAG_PREFILL="$2"; shift 2 ;;
    --diagnose-concurrency)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-concurrency requires a value" >&2; exit 2; }
      DIAG_CONC="$2"; shift 2 ;;
    --diagnose-runs)
      [ "$#" -ge 2 ] || { echo "ERROR: --diagnose-runs requires a value" >&2; exit 2; }
      DIAG_RUNS="$2"; shift 2 ;;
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

WORK_DIR="${WORK_DIR:-${RAD_GPU_WORK_DIR:-${TMPDIR:-/tmp}/rad-oot-gpu-check}}"

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65535 ]; then
  echo "ERROR: --port must be between 1024 and 65535 (got '$PORT')" >&2
  exit 2
fi

if [ -n "$FORBID_PORTS" ]; then
  IFS=',' read -ra _fp_list <<< "$FORBID_PORTS"
  for _fp in "${_fp_list[@]}"; do
    _fp="${_fp//[[:space:]]/}"
    [ -n "$_fp" ] || continue
    if [ "$PORT" = "$_fp" ]; then
      echo "ERROR: refusing forbidden port $PORT (from --forbid-ports)" >&2
      exit 2
    fi
  done
fi

if [ -n "$FORBID_NAMES" ]; then
  _check_str="$MODEL|$FG_MODEL|$QKVFG_MODEL|$HOME_DIR|$LOCK_CMD|$BUILD_LOCK|$IMAGE|$WORK_DIR|$WORK_ROOT"
  IFS=',' read -ra _fn_list <<< "$FORBID_NAMES"
  for _fn in "${_fn_list[@]}"; do
    [ -n "$_fn" ] || continue
    if [[ "$_check_str" == *"$_fn"* ]]; then
      echo "ERROR: refusing forbidden reference '$_fn' (from --forbid-names)" >&2
      exit 2
    fi
  done
fi

case "$TP" in
  1|2|4) ;;
  *)
    echo "ERROR: --tp must be 1, 2, or 4 (got '$TP')" >&2
    exit 2 ;;
esac

count_cpuset() {
  local spec="$1"
  local total=0
  local part lo hi
  IFS=',' read -ra parts <<< "$spec"
  for part in "${parts[@]}"; do
    if [[ "$part" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      lo="${BASH_REMATCH[1]}"
      hi="${BASH_REMATCH[2]}"
      if [ "$((10#$hi))" -lt "$((10#$lo))" ]; then
        return 1
      fi
      total=$((total + 10#$hi - 10#$lo + 1))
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
  CPU_COUNT="$(count_cpuset "$CPUSET_CPUS" || echo 0)"
  if [ "$CPU_COUNT" -le 0 ] || [ "$CPU_COUNT" -gt 12 ]; then
    echo "ERROR: --cpuset-cpus must select 1..12 cores (got '$CPUSET_CPUS' -> $CPU_COUNT cores)" >&2
    exit 2
  fi
fi

if [[ "$CARDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  ROCR_DEVS="$CARDS"
else
  echo "ERROR: unsupported --cards '$CARDS' (expected comma-separated device indices, e.g. 0 or 0,1)" >&2
  exit 2
fi

IFS=',' read -ra _dev_arr <<< "$ROCR_DEVS"
NUM_CARDS="${#_dev_arr[@]}"
MIN_LOCKS=$(( (NUM_CARDS + 1) / 2 ))

if [ "$TP" -gt "$NUM_CARDS" ]; then
  echo "ERROR: --tp $TP exceeds available cards in --cards '$CARDS' ($NUM_CARDS card(s))" >&2
  exit 2
fi

LOCK_LIST=()
if [ -n "$LOCK_NAMES" ]; then
  IFS=',' read -ra _raw_locks <<< "$LOCK_NAMES"
  for _ln in "${_raw_locks[@]}"; do
    _ln="${_ln//[[:space:]]/}"
    if [ -n "$_ln" ]; then
      LOCK_LIST+=("$_ln")
    fi
  done
  if [ "${#LOCK_LIST[@]}" -lt "$MIN_LOCKS" ]; then
    echo "ERROR: --cards $ROCR_DEVS ($NUM_CARDS card(s)) requires at least $MIN_LOCKS lock name(s) in --lock-names, got ${#LOCK_LIST[@]}" >&2
    exit 2
  fi
elif [ -n "$LOCK_CMD" ]; then
  echo "ERROR: --lock-names <csv> is required when --lock-cmd is set (need at least $MIN_LOCKS lock name(s) for --cards $ROCR_DEVS)" >&2
  exit 2
fi

if [ "$DRY_RUN" -eq 1 ]; then
  DISP_MODEL="${MODEL:-<model-unfused.rad>}"
  DISP_FG="${FG_MODEL:-<optional-model-fg.rad>}"
  DISP_QKVFG="${QKVFG_MODEL:-<optional-model-qkvfg.rad>}"
  DISP_HOME="${HOME_DIR:-<oot-home>}"
  DISP_WORK="$WORK_DIR"
  DISP_CPUSET="${CPUSET_CPUS:+--cpuset-cpus $CPUSET_CPUS }"
  if [ "${#LOCK_LIST[@]}" -gt 0 ]; then
    DISP_LOCKS="${LOCK_LIST[*]}"
  else
    DISP_LOCKS="none"
  fi
  echo "[dry-run] Validated KDA fusion GPU check parameters:"
  echo "  image=$IMAGE tp=$TP port=$PORT cards=$CARDS (devs=$ROCR_DEVS, locks=$DISP_LOCKS)"
  if [ -n "$CPUSET_CPUS" ]; then
    echo "  cpuset-cpus=$CPUSET_CPUS ($CPU_COUNT cores <= 12) work-dir=$DISP_WORK"
  else
    echo "  cpuset-cpus=unset work-dir=$DISP_WORK"
  fi
  if [ -n "$WORK_ROOT" ]; then
    echo "  work-root=$WORK_ROOT"
  fi
  echo "[dry-run] Planned lock sequence:"
  if [ -n "$LOCK_CMD" ]; then
    echo "  bash $LOCK_CMD status"
    for _ln in "${LOCK_LIST[@]}"; do
      echo "  OWNER=\${OWNER:-\${USER:-oot}} bash $LOCK_CMD acquire $_ln \"kda_fusion gpu check\""
    done
    echo "  trap (EXIT): release acquired locks in reverse order: ${LOCK_LIST[*]}"
  else
    echo "  none (dedicated host mode; pass --lock-cmd and --lock-names on shared hosts)"
  fi
  echo "[dry-run] Planned model runs (Unfused / Fg / QkvFg):"
  echo "  1. baseline ($DISP_MODEL): diagnose -> $DISP_WORK/diag-base/diagnose.json"
  echo "  2. fg ($DISP_FG): diagnose + diagnose-baseline=$DISP_WORK/diag-base/diagnose.json"
  echo "  3. qkvfg ($DISP_QKVFG): diagnose + diagnose-baseline=$DISP_WORK/diag-base/diagnose.json"
  echo "[dry-run] Planned docker invocation template:"
  echo "  docker run --rm --network host --init --user $(id -u):$(id -g) --group-add 44 --group-add 992 \\"
  echo "    --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \\"
  echo "    ${DISP_CPUSET}-e ROCR_VISIBLE_DEVICES=$ROCR_DEVS -e HSA_ENABLE_IPC_MODE_LEGACY=1 \\"
  echo "    -e RADIANCE_HOME=$DISP_HOME:/opt/radiance/share/radiance \\"
  echo "    -e TMPDIR=$DISP_WORK/tmp -e HF_HOME=$DISP_WORK/hf \\"
  echo "    --entrypoint /opt/radiance/bin/radiance $IMAGE --config $DISP_WORK/<tag>.yaml"
  exit 0
fi

[ -n "$MODEL" ] || { echo "ERROR: --model is required" >&2; exit 2; }
[ -n "$HOME_DIR" ] || { echo "ERROR: --home is required" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "ERROR: --model not found: $MODEL" >&2; exit 1; }
if [ -n "$LOCK_CMD" ]; then
  [ -f "$LOCK_CMD" ] || { echo "ERROR: --lock-cmd not found: $LOCK_CMD" >&2; exit 1; }
else
  echo "WARNING: --lock-cmd not set; running without external card locks (dedicated host mode)" >&2
fi
if [ -n "$FG_MODEL" ] && [ ! -f "$FG_MODEL" ]; then
  echo "ERROR: --fg-model not found: $FG_MODEL" >&2; exit 1
fi
if [ -n "$QKVFG_MODEL" ] && [ ! -f "$QKVFG_MODEL" ]; then
  echo "ERROR: --qkvfg-model not found: $QKVFG_MODEL" >&2; exit 1
fi

TMPDIR="${TMPDIR:-$WORK_DIR/tmp}"
HF_HOME="${HF_HOME:-$WORK_DIR/hf}"

if [ -n "$WORK_ROOT" ]; then
  WORK_ROOT_NORM="${WORK_ROOT%/}"
  case "$WORK_DIR" in
    "$WORK_ROOT_NORM"|"$WORK_ROOT_NORM"/*) ;;
    *) echo "ERROR: --work-dir must be under --work-root '$WORK_ROOT_NORM' (got '$WORK_DIR')" >&2; exit 2 ;;
  esac
  case "$TMPDIR" in
    "$WORK_ROOT_NORM"|"$WORK_ROOT_NORM"/*) ;;
    *) echo "ERROR: TMPDIR must be under --work-root '$WORK_ROOT_NORM' (got '$TMPDIR')" >&2; exit 2 ;;
  esac
  case "$HF_HOME" in
    "$WORK_ROOT_NORM"|"$WORK_ROOT_NORM"/*) ;;
    *) echo "ERROR: HF_HOME must be under --work-root '$WORK_ROOT_NORM' (got '$HF_HOME')" >&2; exit 2 ;;
  esac
fi

mkdir -p "$WORK_DIR" "$TMPDIR" "$HF_HOME"
RUN_DIR="$(mktemp -d "$WORK_DIR/kda-fusion.XXXXXX")"
mkdir -p "$RUN_DIR/home"

LOCK_OWNER="${OWNER:-${USER:-oot}}"
CONT_NAME="rad-oot-check-kda-$$"
LOCK_HELD=()

cleanup() {
  local rc=$?
  docker rm -f "$CONT_NAME" >/dev/null 2>&1 || true
  local i
  if [ "${#LOCK_HELD[@]}" -gt 0 ] && [ -n "$LOCK_CMD" ]; then
    for ((i = ${#LOCK_HELD[@]} - 1; i >= 0; --i)); do
      OWNER="$LOCK_OWNER" bash "$LOCK_CMD" release "${LOCK_HELD[$i]}" || true
    done
  fi
  exit "$rc"
}
trap cleanup EXIT

if [ -n "$LOCK_CMD" ]; then
  echo "=== Checking card locks ==="
  bash "$LOCK_CMD" status
  for _ln in "${LOCK_LIST[@]}"; do
    OWNER="$LOCK_OWNER" bash "$LOCK_CMD" acquire "$_ln" "kda_fusion gpu parity and A/B"
    LOCK_HELD+=("$_ln")
  done
fi

HOST_UID_GID="$(id -u):$(id -g)"

RAD_HOME_CONT="$HOME_DIR"
case "$RAD_HOME_CONT" in
  *:/opt/radiance/share/radiance*) ;;
  *) RAD_HOME_CONT="${RAD_HOME_CONT}:/opt/radiance/share/radiance" ;;
esac

VOL_ARGS=()
add_mount() {
  local p="$1"
  local ro="${2:-0}"
  [ -n "$p" ] || return 0
  local spec="$p:$p"
  if [ "$ro" -eq 1 ]; then
    spec="$spec:ro"
  fi
  local existing
  for existing in "${VOL_ARGS[@]:-}"; do
    if [ "$existing" = "$spec" ] || [ "$existing" = "$p:$p" ]; then
      return 0
    fi
  done
  VOL_ARGS+=(-v "$spec")
}

add_mount "$RUN_DIR" 0
add_mount "$TMPDIR" 0
add_mount "$HF_HOME" 0
if [ -n "$WORK_ROOT" ]; then
  add_mount "${WORK_ROOT%/}" 0
fi
IFS=':' read -ra _hparts <<< "$HOME_DIR"
for _hp in "${_hparts[@]}"; do
  [ -d "$_hp" ] && add_mount "$_hp" 1
done
for _mp in "$MODEL" "$FG_MODEL" "$QKVFG_MODEL"; do
  [ -n "$_mp" ] && add_mount "$(dirname "$_mp")" 1
done

run_variant() {
  local tag="$1"
  local model_path="$2"
  local baseline_json="$3"
  local diag_dir="$RUN_DIR/diag-$tag"
  local yaml_path="$RUN_DIR/$tag.yaml"
  local log_path="$RUN_DIR/$tag.log"

  mkdir -p "$diag_dir"
  {
    echo "server:"
    echo "  host: 127.0.0.1"
    echo "  port: $PORT"
    echo "  kernels: \"libr4d,libavx,ktqi\""
    echo "models:"
    echo "  bailing-check:"
    echo "    model: $model_path"
    echo "    tp: $TP"
    if [ "$TP" -gt 1 ]; then
      echo "    p2p: on"
      echo "    tp-wire: exact"
    fi
    echo "    kv-cache-dtype: bf16"
    echo "    max-model-len: 8192"
    echo "    max-num-seqs: 4"
    echo "    max-num-batched-tokens: 4096"
    echo "    diagnose: $diag_dir"
    echo "    diagnose-tokens: $DIAG_TOKENS"
    echo "    diagnose-prefill: $DIAG_PREFILL"
    echo "    diagnose-concurrency: $DIAG_CONC"
    echo "    diagnose-runs: $DIAG_RUNS"
    if [ -n "$baseline_json" ]; then
      echo "    diagnose-baseline: $baseline_json"
    fi
  } > "$yaml_path"

  local -a lock_prefix=()
  if [ -n "$BUILD_LOCK" ]; then
    lock_prefix=(flock "$BUILD_LOCK")
  fi

  local -a cpuset_args=()
  if [ -n "$CPUSET_CPUS" ]; then
    cpuset_args=(--cpuset-cpus "$CPUSET_CPUS")
  fi

  echo "=== Running KDA variant [$tag]: $model_path ==="
  "${lock_prefix[@]}" docker run --rm --name "$CONT_NAME" --network host --init \
    --user "$HOST_UID_GID" --group-add 44 --group-add 992 \
    --device /dev/kfd --device /dev/dri \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    "${cpuset_args[@]}" \
    -e "ROCR_VISIBLE_DEVICES=$ROCR_DEVS" \
    -e HSA_ENABLE_IPC_MODE_LEGACY=1 \
    -e "HOME=$RUN_DIR/home" \
    -e "TMPDIR=$TMPDIR" \
    -e "HF_HOME=$HF_HOME" \
    -e "RADIANCE_HOME=$RAD_HOME_CONT" \
    "${VOL_ARGS[@]}" \
    --entrypoint /opt/radiance/bin/radiance \
    "$IMAGE" --config "$yaml_path" 2>&1 | tee "$log_path"

  grep -E "kda_fusion|bailing_ktq" "$log_path" | head -n 5 || true
}

BASE_TAG="base"
run_variant "$BASE_TAG" "$MODEL" ""
BASE_JSON="$RUN_DIR/diag-$BASE_TAG/diagnose.json"

if [ -n "$FG_MODEL" ]; then
  run_variant "fg" "$FG_MODEL" "$BASE_JSON"
fi
if [ -n "$QKVFG_MODEL" ]; then
  run_variant "qkvfg" "$QKVFG_MODEL" "$BASE_JSON"
fi

echo "=== KDA FUSION GPU CHECK COMPLETE (artifacts: $RUN_DIR) ==="
