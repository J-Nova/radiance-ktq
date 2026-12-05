#!/usr/bin/env bash
# gpu_gate_oot.sh -- unified RDNA 4 (gfx12) GPU test and release gate runner for radiance-ktq-oot.
#
# Orchestrates:
#   1. ctest -L gpu (ktqi dense/MoE/embed/rerank, libr4d_ricursive, libr4d_hy4flash, libr4d_qwen4moe)
#   2. tools/chain_scalar_audit_oot.py --check (in --suite full when compile_commands.json is present)
#   3. tools/smoke_docker_oot.sh (optional, when --home or --tarball is provided)
#   4. tools/gpu_check_chaining_matrix.sh (optional, when --model and --home are provided)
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
TP=2
CARDS="2,3"
PORT=18093
IMAGE="stilldeadcode/radiance:2.5.0"
CTEST_IMAGE=""
CPUSET_CPUS="8-19"
DIAG_TOKENS=128
DIAG_CONC="1,8"
DIAG_RUNS=2
LOCK_CMD=""
LOCK_NAMES="${RAD_GPU_LOCK_NAMES:-}"
BUILD_LOCK=""
WORK_DIR=""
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
QUICK_GPU_REGEX='^(ktqi_gpu_test|ktqi_ks|ktqi_r16|ktqi_aq|ktqi_rerank|embed_ktqi_gpu_test|libr4d_ricursive_gpu_test|libr4d_hy4flash_.*gpu.*|libr4d_qwen4moe_.*gpu.*)$'

usage() {
  cat <<'EOF'
Usage: gpu_gate_oot.sh [options]

Run the unified RDNA 4 (gfx12) GPU verification gate for radiance-ktq-oot and
emit structured JSON and Markdown reports with clean PASS/FAIL exit codes.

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
  --tp N                     Tensor-parallel world size: 1, 2, or 4 (default: 2)
  --cards SPEC               GPU card list/pair, e.g. 0,1 or 2,3 (default: 2,3)
  --port N                   Base validation port (default: 18093; KDA uses port+1)
  --image IMAGE              Stock Radiance image (default: stilldeadcode/radiance:2.5.0)
  --ctest-image IMAGE        Optional container image for ctest -L gpu (host ctest if unset)
  --cpuset-cpus SPEC         CPU affinity capped at <= 12 cores (default: 8-19)
  --diagnose-tokens N        Decode tokens per diagnose stream (default: 128)
  --diagnose-concurrency L   Concurrency list capped at <= 8 (default: 1,8)
  --diagnose-runs N          Measured diagnose runs (default: 2)
  --lock-cmd PATH            Card lock script supporting zeig, nimm, gib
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
      WORK_DIR="$2"; WRITE_DRY_REPORT=1; shift 2 ;;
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

if ! [[ "$PORT" =~ ^[1-9][0-9]*$ ]] || [ "$PORT" -gt 65534 ]; then
  echo "ERROR: --port must be an integer in 1..65534 (got '$PORT')" >&2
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

# Enforce c <= 8 concurrency cap across gate sweeps.
IFS=',' read -r -a _CONC_ITEMS <<< "$DIAG_CONC"
for c in "${_CONC_ITEMS[@]}"; do
  if ! [[ "$c" =~ ^[1-9][0-9]*$ ]] || [ "$c" -gt 8 ]; then
    echo "ERROR: --diagnose-concurrency values must be integers in 1..8 (got '$c' in '$DIAG_CONC')" >&2
    exit 2
  fi
done

# Validate --cpuset-cpus count <= 12 cores to protect co-located inference services.
count_cpuset_cores() {
  local spec="$1"
  local total=0
  local part a b
  IFS=',' read -r -a _parts <<< "$spec"
  for part in "${_parts[@]}"; do
    if [[ "$part" =~ ^[0-9]+-[0-9]+$ ]]; then
      a="${part%-*}"
      b="${part#*-}"
      if [ "$b" -lt "$a" ]; then
        return 1
      fi
      total=$((total + b - a + 1))
    elif [[ "$part" =~ ^[0-9]+$ ]]; then
      total=$((total + 1))
    else
      return 1
    fi
  done
  echo "$total"
}

CPU_COUNT="$(count_cpuset_cores "$CPUSET_CPUS" || echo 0)"
if [ "$CPU_COUNT" -lt 1 ] || [ "$CPU_COUNT" -gt 12 ]; then
  echo "ERROR: --cpuset-cpus must specify 1..12 cores (got '$CPUSET_CPUS' = $CPU_COUNT cores)" >&2
  exit 2
fi

ROCR_DEVS=""
case "$CARDS" in
  k01) ROCR_DEVS="0,1" ;;
  k23) ROCR_DEVS="2,3" ;;
  k0)  ROCR_DEVS="0" ;;
  k1)  ROCR_DEVS="1" ;;
  k2)  ROCR_DEVS="2" ;;
  k3)  ROCR_DEVS="3" ;;
  *)
    if [[ "$CARDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
      ROCR_DEVS="$CARDS"
    else
      echo "ERROR: unsupported --cards '$CARDS' (expected comma-separated device indices, k01, k23, or k0..k3)" >&2
      exit 2
    fi
    ;;
esac
FIRST_DEV="${ROCR_DEVS%%,*}"

if [ -n "$FORBID_PORTS" ]; then
  IFS=',' read -r -a _FPORTS <<< "$FORBID_PORTS"
  for fp in "${_FPORTS[@]}"; do
    if [ "$PORT" = "$fp" ] || [ "$((PORT + 1))" = "$fp" ]; then
      echo "ERROR: --port $PORT (or $((PORT + 1))) collides with forbidden port $fp" >&2
      exit 2
    fi
  done
fi

if [ -z "$WORK_DIR" ]; then
  WORK_DIR="${TMPDIR:-/tmp}/ktq-gpu-gate"
fi

if [ -n "$WORK_ROOT" ]; then
  case "$WORK_DIR" in
    "$WORK_ROOT"|"$WORK_ROOT"/*) ;;
    *)
      echo "ERROR: --work-dir '$WORK_DIR' must be under --work-root '$WORK_ROOT'" >&2
      exit 2 ;;
  esac
fi

if [ -z "$JSON_OUT" ]; then
  JSON_OUT="${WORK_DIR}/gpu_gate_report.json"
fi
if [ -z "$MD_OUT" ]; then
  MD_OUT="${WORK_DIR}/gpu_gate_report.md"
fi

if [ "$DRY_RUN" -eq 0 ]; then
  if [ "$SKIP_CTEST_GPU" -eq 0 ] && [ -z "$BUILD_DIR" ]; then
    echo "ERROR: --build-dir is required for live execution (or pass --skip-ctest-gpu / --dry-run)" >&2
    exit 2
  fi
  if [ -n "$BUILD_DIR" ] && [ ! -d "$BUILD_DIR" ]; then
    echo "ERROR: --build-dir does not exist: $BUILD_DIR" >&2
    exit 1
  fi
  if [ -n "$HOME_DIR" ] && [ ! -d "$HOME_DIR" ]; then
    echo "ERROR: --home directory does not exist: $HOME_DIR" >&2
    exit 1
  fi
  if [ -n "$TARBALL" ] && [ ! -f "$TARBALL" ]; then
    echo "ERROR: --tarball file does not exist: $TARBALL" >&2
    exit 1
  fi
fi

# Track stage results as tab-separated lines: name \t status \t exit_code \t duration_sec \t command \t note
STAGE_LOG=""
if [ "$DRY_RUN" -eq 0 ] || [ "$WRITE_DRY_REPORT" -eq 1 ]; then
  mkdir -p "$WORK_DIR" "$(dirname "$JSON_OUT")" "$(dirname "$MD_OUT")"
  STAGE_LOG="${WORK_DIR}/stages.tsv"
  : > "$STAGE_LOG"
fi

LOCK_OWNER="${OWNER:-${USER:-oot}}"
LOCK_HELD=()
cleanup() {
  local rc=$?
  local i
  if [ "${#LOCK_HELD[@]}" -gt 0 ] && [ -n "$LOCK_CMD" ]; then
    for ((i=${#LOCK_HELD[@]} - 1; i >= 0; i--)); do
      OWNER="$LOCK_OWNER" bash "$LOCK_CMD" gib "${LOCK_HELD[$i]}" >/dev/null 2>&1 || true
    done
  fi
  exit "$rc"
}
trap cleanup EXIT

acquire_locks() {
  if [ -z "$LOCK_CMD" ] || [ -z "$LOCK_NAMES" ]; then
    return 0
  fi
  IFS=',' read -r -a _lnames <<< "$LOCK_NAMES"
  for ln in "${_lnames[@]}"; do
    ln="${ln//[[:space:]]/}"
    [ -n "$ln" ] || continue
    OWNER="$LOCK_OWNER" bash "$LOCK_CMD" nimm "$ln" "gpu_gate_oot (${SUITE})"
    LOCK_HELD+=("$ln")
  done
}

release_locks() {
  local i
  if [ "${#LOCK_HELD[@]}" -eq 0 ] || [ -z "$LOCK_CMD" ]; then
    return 0
  fi
  for ((i=${#LOCK_HELD[@]} - 1; i >= 0; i--)); do
    OWNER="$LOCK_OWNER" bash "$LOCK_CMD" gib "${LOCK_HELD[$i]}" || true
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
  if [ -n "$STAGE_LOG" ]; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$status" "$rc" "$dur" "$cmd" "$note" >> "$STAGE_LOG"
  fi
}

FAILURES=0

run_stage() {
  local name="$1"
  local note="$2"
  shift 2
  local cmd_str="$*"

  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] stage=${name}: ${cmd_str}"
    record_stage "$name" "DRY_RUN" "0" "0.00" "$cmd_str" "$note"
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
  dur="$(python3 -B -c "print(f'{float(${t1}) - float(${t0}):.2f}')")"
  if [ "$rc" -eq 0 ]; then
    echo "=== [${name}] PASS (${dur}s) ==="
    record_stage "$name" "PASS" "0" "$dur" "$cmd_str" "$note"
  else
    echo "=== [${name}] FAIL (rc=${rc}, ${dur}s) ===" >&2
    record_stage "$name" "FAIL" "$rc" "$dur" "$cmd_str" "$note"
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

run_ctest_gpu() {
  local -a ctest_args=(ctest --test-dir "$BUILD_DIR" -L gpu --output-on-failure)
  if [ "$SUITE" = "quick" ]; then
    ctest_args+=(-R "$QUICK_GPU_REGEX")
  fi
  if [ -n "$CTEST_IMAGE" ]; then
    local -a dargs=(
      docker run --rm --network none --init
      -u "$(id -u):$(id -g)" --group-add 44 --group-add 992
      --cpuset-cpus "$CPUSET_CPUS"
      --device=/dev/kfd --device=/dev/dri
      --security-opt seccomp=unconfined --ulimit memlock=-1:-1
      -v "$BUILD_DIR:$BUILD_DIR"
      -e "ROCR_VISIBLE_DEVICES=$FIRST_DEV"
      -e "TMPDIR=$WORK_DIR/tmp"
      --entrypoint ctest "$CTEST_IMAGE"
      --test-dir "$BUILD_DIR" -L gpu --output-on-failure
    )
    if [ "$SUITE" = "quick" ]; then
      dargs+=(-R "$QUICK_GPU_REGEX")
    fi
    mkdir -p "$WORK_DIR/tmp"
    "${dargs[@]}"
  else
    ROCR_VISIBLE_DEVICES="$FIRST_DEV" "${ctest_args[@]}"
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
    bash -lc "$PARITY_CMD"
}

GATE_T0="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] gpu_gate_oot.sh suite=${SUITE} cards=${CARDS} tp=${TP} cpuset=${CPUSET_CPUS} conc=${DIAG_CONC}"
  echo "[dry-run] target image: ${IMAGE}"
  echo "[dry-run] reports: json=${JSON_OUT} md=${MD_OUT}"
fi

# 1. GPU CTest suite (ktqi + libr4d_ricursive + libr4d_hy4flash + libr4d_qwen4moe)
if [ "$SKIP_CTEST_GPU" -eq 1 ]; then
  skip_stage "ctest_gpu_${SUITE}" "skipped via --skip-ctest-gpu"
else
  DISP_BUILD="${BUILD_DIR:-<build-dir>}"
  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$SUITE" = "quick" ]; then
      run_stage "ctest_gpu_quick" "fast GPU ctest subset (ktqi + libr4d_*)" \
        ctest --test-dir "$DISP_BUILD" -L gpu -R "$QUICK_GPU_REGEX" --output-on-failure
    else
      run_stage "ctest_gpu_full" "full GPU ctest matrix (all -L gpu targets)" \
        ctest --test-dir "$DISP_BUILD" -L gpu --output-on-failure
    fi
  else
    acquire_locks
    if [ "$SUITE" = "quick" ]; then
      run_stage "ctest_gpu_quick" "fast GPU ctest subset (ktqi + libr4d_*)" run_ctest_gpu
    else
      run_stage "ctest_gpu_full" "full GPU ctest matrix (all -L gpu targets)" run_ctest_gpu
    fi
    release_locks
  fi
fi

# 2. Chained scalar-load ISA audit (full suite when compile_commands.json is available)
if [ "$SUITE" = "full" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    run_stage "chain_scalar_audit" "ISA scalar-load audit across all OOT HIP units" \
      python3 -B "$SRC/tools/chain_scalar_audit_oot.py" "${BUILD_DIR:-<build-dir>}" "${WORK_DIR}/chain-audit" --check
  elif [ -n "$BUILD_DIR" ] && [ -f "$BUILD_DIR/compile_commands.json" ]; then
    run_stage "chain_scalar_audit" "ISA scalar-load audit across all OOT HIP units" \
      env J="$CPU_COUNT" python3 -B "$SRC/tools/chain_scalar_audit_oot.py" "$BUILD_DIR" "${WORK_DIR}/chain-audit" --check
  else
    skip_stage "chain_scalar_audit" "compile_commands.json not present in --build-dir"
  fi
fi

# 3. Stock Docker plugin smoke check (when --home or --tarball is provided)
if [ -n "$HOME_DIR" ] || [ -n "$TARBALL" ]; then
  SMOKE_ARGS=(bash "$SRC/tools/smoke_docker_oot.sh" --image "$IMAGE" --src "$SRC" --work-dir "${WORK_DIR}/smoke")
  [ -n "$HOME_DIR" ] && SMOKE_ARGS+=(--home "$HOME_DIR")
  [ -n "$TARBALL" ] && SMOKE_ARGS+=(--tarball "$TARBALL")
  run_stage "plugin_smoke_docker" "stock container rad-info, rad-schemas, and overlay smoke" "${SMOKE_ARGS[@]}"
else
  skip_stage "plugin_smoke_docker" "no --home or --tarball supplied"
fi

# 4. ABI 47 chaining matrix check (when --model and --home are provided)
if [ "${#MODELS[@]}" -gt 0 ] && [ -n "$HOME_DIR" ]; then
  CHAIN_ARGS=(
    bash "$SRC/tools/gpu_check_chaining_matrix.sh"
    --home "$HOME_DIR"
    --tp "$TP"
    --cards "$CARDS"
    --port "$PORT"
    --image "$IMAGE"
    --cpuset-cpus "$CPUSET_CPUS"
    --diagnose-tokens "$DIAG_TOKENS"
    --diagnose-concurrency "$DIAG_CONC"
    --diagnose-runs "$DIAG_RUNS"
    --work-dir "${WORK_DIR}/chaining-matrix"
  )
  [ -n "$BUILD_DIR" ] && CHAIN_ARGS+=(--build-dir "$BUILD_DIR")
  [ -n "$UNCHAINED_HOME" ] && CHAIN_ARGS+=(--unchained-home "$UNCHAINED_HOME")
  [ -n "$CTEST_IMAGE" ] && CHAIN_ARGS+=(--ctest-image "$CTEST_IMAGE")
  [ -n "$LOCK_CMD" ] && CHAIN_ARGS+=(--lock-cmd "$LOCK_CMD")
  [ -n "$LOCK_NAMES" ] && CHAIN_ARGS+=(--lock-names "$LOCK_NAMES")
  [ -n "$BUILD_LOCK" ] && CHAIN_ARGS+=(--build-lock "$BUILD_LOCK")
  [ -n "$WORK_ROOT" ] && CHAIN_ARGS+=(--work-root "$WORK_ROOT")
  [ -n "$FORBID_PORTS" ] && CHAIN_ARGS+=(--forbid-ports "$FORBID_PORTS")
  [ -n "$FORBID_NAMES" ] && CHAIN_ARGS+=(--forbid-names "$FORBID_NAMES")
  for m in "${MODELS[@]}"; do
    CHAIN_ARGS+=(--model "$m")
  done
  run_stage "gpu_check_chaining_matrix" "ABI 47 chaining c1/c8 A/B and greedy parity matrix" "${CHAIN_ARGS[@]}"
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
      --cpuset-cpus "$CPUSET_CPUS"
      --diagnose-tokens "$DIAG_TOKENS"
      --diagnose-concurrency "1"
      --diagnose-runs "$DIAG_RUNS"
      --work-dir "${WORK_DIR}/kda-fusion"
    )
    [ -n "$KDA_FG_MODEL" ] && KDA_ARGS+=(--fg-model "$KDA_FG_MODEL")
    [ -n "$KDA_QKVFG_MODEL" ] && KDA_ARGS+=(--qkvfg-model "$KDA_QKVFG_MODEL")
    [ -n "$LOCK_CMD" ] && KDA_ARGS+=(--lock-cmd "$LOCK_CMD")
    [ -n "$LOCK_NAMES" ] && KDA_ARGS+=(--lock-names "$LOCK_NAMES")
    [ -n "$BUILD_LOCK" ] && KDA_ARGS+=(--build-lock "$BUILD_LOCK")
    [ -n "$WORK_ROOT" ] && KDA_ARGS+=(--work-root "$WORK_ROOT")
    [ -n "$FORBID_PORTS" ] && KDA_ARGS+=(--forbid-ports "$FORBID_PORTS")
    [ -n "$FORBID_NAMES" ] && KDA_ARGS+=(--forbid-names "$FORBID_NAMES")
    run_stage "gpu_check_kda_fusion" "bailing_ktq KDA fusion parity and A/B speed check" "${KDA_ARGS[@]}"
  else
    skip_stage "gpu_check_kda_fusion" "requires --home and --kda-model"
  fi
fi

# 6. Optional plugin smoke parity hook
if [ -n "$PARITY_CMD" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    run_stage "plugin_parity_hook" "custom plugin smoke parity hook" bash -lc "$PARITY_CMD"
  else
    run_stage "plugin_parity_hook" "custom plugin smoke parity hook" run_parity_hook
  fi
else
  skip_stage "plugin_parity_hook" "no --parity-cmd supplied"
fi

GATE_T1="$(python3 -B -c 'import time; print(f"{time.monotonic():.6f}")')"
GATE_DUR="$(python3 -B -c "print(f'{float(${GATE_T1}) - float(${GATE_T0}):.2f}')")"

if [ "$DRY_RUN" -eq 1 ]; then
  OVERALL_STATUS="DRY_RUN"
elif [ "$FAILURES" -eq 0 ]; then
  OVERALL_STATUS="PASS"
else
  OVERALL_STATUS="FAIL"
fi

if [ -n "$STAGE_LOG" ]; then
  python3 -B - "$STAGE_LOG" "$JSON_OUT" "$MD_OUT" "$SUITE" "$OVERALL_STATUS" "$DRY_RUN" "$IMAGE" "$CARDS" "$TP" "$CPUSET_CPUS" "$DIAG_CONC" "$GATE_DUR" <<'PY'
import datetime
import json
import sys
from pathlib import Path

(
    stage_log,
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
for raw in Path(stage_log).read_text(encoding="utf-8").splitlines():
    if not raw.strip():
        continue
    parts = raw.split("\t")
    while len(parts) < 6:
        parts.append("")
    name, status, rc, sdur, cmd, note = parts[:6]
    stages.append(
        {
            "name": name,
            "status": status,
            "exit_code": int(rc),
            "duration_sec": float(sdur),
            "command": cmd,
            "note": note,
        }
    )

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
        "cpuset_cpus": cpuset,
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
    f"- Cards / TP: `{cards}` / `TP{tp}` (cpuset `{cpuset}`, conc `{conc}`)",
    f"- Total duration: `{float(dur):.2f}s`",
    "",
    "| Stage | Status | Exit | Duration (s) | Notes |",
    "|---|---|---:|---:|---|",
]
for st in stages:
    note_clean = st["note"].replace("|", "/")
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
