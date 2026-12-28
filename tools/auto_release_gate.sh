#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# auto_release_gate.sh: Run SDK extraction and the end-to-end OOT release gate.
#
# Runs the pre-tag verification pipeline on a ROCm gfx1201 build host:
#   1. Pulls stock stilldeadcode/radiance:<ver> and extracts /opt/radiance (unlocked).
#   2. Acquires optional --lock-file strictly for tools/verify_oot.sh and tools/package_release.sh.
#   3. Releases the build lock and runs smoke_docker_oot.sh --tarball, optional radisa ISA audit
#      (strict radisa_audit_oot.py or legacy run.sh coverage.json), and release_notes_draft.py
#      in parallel.
#   4. Writes structured Markdown and JSON gate reports without tagging or publishing releases.
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_JSON="${SRC}/radiance-target.json"

DEFAULT_VER="$(python3 -B -c 'import json, pathlib, sys; print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["radiance_version"])' "$TARGET_JSON" 2>/dev/null || echo "2.14.0")"
VERSION=""
RADIANCE_VER="$DEFAULT_VER"
IMAGE=""
ARCH="linux-x86_64-gfx1201"
SDK_DIR=""
WORK_DIR=""
OUT_DIR=""
LOCK_FILE=""
RADISA_DIR=""
RADISA_JOBS=""
RADISA_CACHE_DIR=""
JOBS=""
PULL_IMAGE=1
SKIP_ISOLATED=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: auto_release_gate.sh --version <tag> [options]

Extract the stock Radiance SDK from Docker and run the full OOT verification,
packaging, parallel Docker smoke + optional radisa ISA audit pipeline without tagging.

Options:
  --version TAG         OOT release tag (e.g. ktq-${DEFAULT_VER}-r0.7.8) [required]
  --radiance-ver VER    Stock Radiance SemVer (default from radiance-target.json: ${DEFAULT_VER})
  --image IMAGE         Stock Radiance image (default: stilldeadcode/radiance:<radiance-ver>)
  --arch TAG            Archive arch tag (default: linux-x86_64-gfx1201)
  --sdk-dir DIR         Target directory for extracted /opt/radiance SDK
  --work-dir DIR        Build and staging work directory
  --out-dir DIR         Output directory for tarball, .sha256, notes, and gate reports
  --lock-file PATH      Optional flock path scoped strictly to verify_oot.sh + package_release.sh
  --radisa-dir DIR      Optional path to radisa checkout for parallel ISA audit (radisa_audit_oot.py or run.sh)
  --radisa-jobs N       Parallel worker processes for radisa_audit_oot.py (default: min(nproc, 16))
  --radisa-cache-dir D  Optional SHA-256 ELF cache directory for radisa_audit_oot.py
  --jobs N              Parallel build jobs (default: min(nproc, 24))
  --skip-isolated       Pass --skip-isolated to tools/verify_oot.sh (fast PR check only)
  --no-pull             Skip docker pull and use an already-local stock image
  --dry-run             Print planned commands without modifying files or running Docker
  -h, --help            Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)       [ "$#" -ge 2 ] || { echo "ERROR: --version requires a value" >&2; exit 2; }; VERSION="$2"; shift 2 ;;
    --radiance-ver)  [ "$#" -ge 2 ] || { echo "ERROR: --radiance-ver requires a value" >&2; exit 2; }; RADIANCE_VER="$2"; shift 2 ;;
    --image)         [ "$#" -ge 2 ] || { echo "ERROR: --image requires a value" >&2; exit 2; }; IMAGE="$2"; shift 2 ;;
    --arch)          [ "$#" -ge 2 ] || { echo "ERROR: --arch requires a value" >&2; exit 2; }; ARCH="$2"; shift 2 ;;
    --sdk-dir)       [ "$#" -ge 2 ] || { echo "ERROR: --sdk-dir requires a value" >&2; exit 2; }; SDK_DIR="$2"; shift 2 ;;
    --work-dir)      [ "$#" -ge 2 ] || { echo "ERROR: --work-dir requires a value" >&2; exit 2; }; WORK_DIR="$2"; shift 2 ;;
    --out-dir)       [ "$#" -ge 2 ] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }; OUT_DIR="$2"; shift 2 ;;
    --lock-file)     [ "$#" -ge 2 ] || { echo "ERROR: --lock-file requires a value" >&2; exit 2; }; LOCK_FILE="$2"; shift 2 ;;
    --radisa-dir)       [ "$#" -ge 2 ] || { echo "ERROR: --radisa-dir requires a value" >&2; exit 2; }; RADISA_DIR="$2"; shift 2 ;;
    --radisa-jobs)      [ "$#" -ge 2 ] || { echo "ERROR: --radisa-jobs requires a value" >&2; exit 2; }; RADISA_JOBS="$2"; shift 2 ;;
    --radisa-cache-dir) [ "$#" -ge 2 ] || { echo "ERROR: --radisa-cache-dir requires a value" >&2; exit 2; }; RADISA_CACHE_DIR="$2"; shift 2 ;;
    --jobs)          [ "$#" -ge 2 ] || { echo "ERROR: --jobs requires a value" >&2; exit 2; }; JOBS="$2"; shift 2 ;;
    --skip-isolated) SKIP_ISOLATED=1; shift ;;
    --no-pull)       PULL_IMAGE=0; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$VERSION" ]; then
  echo "ERROR: --version is required (e.g. ktq-${RADIANCE_VER}-r0.7.8)" >&2
  exit 2
fi

if [ -z "$IMAGE" ]; then
  IMAGE="stilldeadcode/radiance:${RADIANCE_VER}"
fi

if [ -z "$JOBS" ]; then
  JOBS="$(nproc 2>/dev/null || echo 8)"
  if [ "$JOBS" -gt 24 ]; then JOBS=24; fi
fi
if ! [[ "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --jobs must be a positive integer (got '$JOBS')" >&2
  exit 2
fi

if [ -z "$WORK_DIR" ]; then
  WORK_DIR="${TMPDIR:-/tmp}/auto-release-gate-${VERSION}"
fi
if [ -z "$SDK_DIR" ]; then
  SDK_DIR="${WORK_DIR}/radiance-sdk-${RADIANCE_VER}"
fi
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="${WORK_DIR}/out"
fi

VERSION_STEM="${VERSION#ktq-}"
PKG="radiance-ktq-${VERSION_STEM}-${ARCH}"
TARBALL="${OUT_DIR}/${PKG}.tar.gz"
NOTES_OUT="${OUT_DIR}/RELEASE_NOTES_${VERSION}.md"
REPORT="${OUT_DIR}/GATE_REPORT_${VERSION}.md"
REPORT_JSON="${OUT_DIR}/GATE_REPORT_${VERSION}.json"

VERIFY_FLAGS=()
if [ "$SKIP_ISOLATED" -eq 1 ]; then
  VERIFY_FLAGS+=(--skip-isolated)
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] Release tag   : $VERSION"
  echo "[dry-run] Stock image   : $IMAGE (pull=$PULL_IMAGE)"
  echo "[dry-run] SDK dir       : $SDK_DIR"
  echo "[dry-run] Work dir      : $WORK_DIR"
  echo "[dry-run] Output dir    : $OUT_DIR"
  echo "[dry-run] Build jobs    : $JOBS"
  echo "[dry-run] Skip isolated : $SKIP_ISOLATED"
  echo "[dry-run] Lock file     : ${LOCK_FILE:-none} (build/package only)"
  echo "[dry-run] radisa dir    : ${RADISA_DIR:-none}"
  echo "[dry-run] Planned steps:"
  if [ "$PULL_IMAGE" -eq 1 ]; then
    echo "  1. [unlocked] docker pull $IMAGE"
  fi
  echo "  2. [unlocked] Extract /opt/radiance from $IMAGE into $SDK_DIR via docker export | tar"
  echo "  3. [${LOCK_FILE:+flock $LOCK_FILE / }build] JOBS=$JOBS bash $SRC/tools/verify_oot.sh $SDK_DIR $WORK_DIR/verify ${VERIFY_FLAGS[*]:-}"
  echo "  4. [${LOCK_FILE:+flock $LOCK_FILE / }package] bash $SRC/tools/package_release.sh $WORK_DIR/verify/home $VERSION $ARCH $OUT_DIR"
  echo "  5a. [unlocked, parallel] bash $SRC/tools/smoke_docker_oot.sh --tarball $TARBALL --image $IMAGE --work-dir $WORK_DIR/smoke"
  if [ -n "$RADISA_DIR" ]; then
    echo "  5b. [unlocked, parallel] Unpack $TARBALL and run parallel radisa ISA audit (tools/radisa_audit_oot.py or run.sh, error=0, incomplete=0)"
  fi
  echo "  5c. [unlocked, parallel] python3 -B $SRC/tools/release_notes_draft.py --repo $SRC --version $VERSION --arch $ARCH --image $IMAGE --out $NOTES_OUT"
  echo "  6. Write structured gate reports to $REPORT and $REPORT_JSON (never tags or publishes)"
  exit 0
fi

mkdir -p "$WORK_DIR" "$OUT_DIR"

SDK_EXTRACT_CNAME=""
cleanup_gate() {
  if [ -n "$SDK_EXTRACT_CNAME" ]; then
    docker rm -f "$SDK_EXTRACT_CNAME" >/dev/null 2>&1 || true
    SDK_EXTRACT_CNAME=""
  fi
}
trap cleanup_gate EXIT

extract_sdk() {
  if [ "$PULL_IMAGE" -eq 1 ]; then
    echo "=== 1. Pulling stock image $IMAGE ==="
    docker pull "$IMAGE"
  fi
  if [ -f "$SDK_DIR/lib/cmake/radiance/radiance-config.cmake" ] || [ -f "$SDK_DIR/lib/cmake/radiance/radianceConfig.cmake" ]; then
    echo "=== 2. Reusing extracted SDK at $SDK_DIR ==="
    return 0
  fi
  echo "=== 2. Extracting /opt/radiance SDK from $IMAGE into $SDK_DIR ==="
  rm -rf "$SDK_DIR"
  mkdir -p "$SDK_DIR"
  SDK_EXTRACT_CNAME="ktq-sdk-extract-${RADIANCE_VER}-$$"
  docker create --name "$SDK_EXTRACT_CNAME" "$IMAGE" >/dev/null
  docker export "$SDK_EXTRACT_CNAME" | tar -xC "$SDK_DIR" --strip-components=2 opt/radiance
  docker rm -f "$SDK_EXTRACT_CNAME" >/dev/null
  SDK_EXTRACT_CNAME=""
}

run_build_and_package() {
  echo "=== 3. Running tools/verify_oot.sh (JOBS=$JOBS) ==="
  JOBS="$JOBS" bash "$SRC/tools/verify_oot.sh" "$SDK_DIR" "$WORK_DIR/verify" "${VERIFY_FLAGS[@]}"

  echo "=== 4. Running tools/package_release.sh ==="
  bash "$SRC/tools/package_release.sh" "$WORK_DIR/verify/home" "$VERSION" "$ARCH" "$OUT_DIR"
}

run_radisa_and_check() {
  local unpack="$WORK_DIR/radisa-unpack"
  local r_out="$WORK_DIR/radisa-out"
  local summary_json="$WORK_DIR/radisa-summary.json"
  rm -rf "$unpack" "$r_out" "$summary_json"
  mkdir -p "$unpack"
  tar -xzf "$TARBALL" --strip-components=1 -C "$unpack"
  if [ -f "$RADISA_DIR/radisa/check.py" ]; then
    local raw_json="$WORK_DIR/radisa-parallel.json"
    local r_args=(
      "$unpack/kernels"
      --radisa-dir "$RADISA_DIR"
      --strict
      --json-out "$raw_json"
    )
    [ -n "$RADISA_JOBS" ] && r_args+=(--jobs "$RADISA_JOBS")
    [ -n "$RADISA_CACHE_DIR" ] && r_args+=(--cache-dir "$RADISA_CACHE_DIR")
    set +e
    python3 -B "$SRC/tools/radisa_audit_oot.py" "${r_args[@]}"
    local rc=$?
    set -e
    python3 -B - "$raw_json" "$summary_json" "$rc" <<'PY'
import json, pathlib, sys

raw_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
if not raw_path.is_file():
    print(f"ERROR: radisa_audit_oot.py JSON output missing at {raw_path} (rc={rc})", file=sys.stderr)
    sys.exit(1)

raw = json.loads(raw_path.read_text(encoding="utf-8"))
counts = raw.get("counts") or {}
errors = int(counts.get("error", 0))
incomplete = int(counts.get("incomplete", 0))
review = int(counts.get("review", 0)) + int(counts.get("warning", 0))
info = int(counts.get("info", 0))
exp_k = int(raw.get("total_kernels", 0))
known = int(raw.get("instructions_known", 0))
unknown = int(raw.get("instructions_unknown", 0))
objs = int(raw.get("unique_objects", 0))

ok = (rc == 0 and raw.get("status") == "PASS" and exp_k > 0 and errors == 0 and incomplete == 0 and unknown == 0)
summary = {
    "status": "PASS" if ok else "FAIL",
    "raw_exit_code": rc,
    "unique_objects": objs,
    "fully_decoded_kernels": exp_k if ok else 0,
    "expected_kernels": exp_k,
    "instructions_known": known,
    "instructions_unknown": unknown,
    "decoded_bytes": known,
    "expected_bytes": known + unknown,
    "errors": errors,
    "incomplete": incomplete,
    "review": review,
    "info": info,
    "elapsed_sec": raw.get("elapsed_sec"),
    "cached_hits": int(raw.get("cached_hits", 0)),
}
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
sys.exit(0 if ok else 1)
PY
    return $?
  fi
  # Fallback for older radisa checkouts without radisa/check.py:
  # radisa/run.sh returns exit code 2 when review > 0 even if error == 0 and incomplete == 0.
  set +e
  bash "$RADISA_DIR/run.sh" "$unpack/kernels" "$SRC" "$r_out"
  local rc=$?
  set -e
  python3 -B - "$r_out/coverage.json" "$summary_json" "$rc" <<'PY'
import json, pathlib, sys

cov_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
rc = int(sys.argv[3])
if not cov_path.is_file():
    print(f"ERROR: radisa coverage.json missing at {cov_path} (rc={rc})", file=sys.stderr)
    sys.exit(1)

cov = json.loads(cov_path.read_text(encoding="utf-8"))
findings = cov.get("findings") or {}
errors = int(findings.get("error", -1))
incomplete = int(findings.get("incomplete", -1))
review = int(findings.get("review", 0))
info = int(findings.get("info", 0))
exp_k = int(cov.get("expected_kernels", 0))
dec_k = int(cov.get("fully_decoded_kernels", 0))
exp_b = int(cov.get("expected_bytes", 0))
dec_b = int(cov.get("decoded_bytes", 0))
objs = int(cov.get("unique_objects", 0))

ok = (exp_k > 0 and dec_k == exp_k and dec_b == exp_b and errors == 0 and incomplete == 0)
summary = {
    "status": "PASS" if ok else "FAIL",
    "raw_exit_code": rc,
    "unique_objects": objs,
    "fully_decoded_kernels": dec_k,
    "expected_kernels": exp_k,
    "decoded_bytes": dec_b,
    "expected_bytes": exp_b,
    "errors": errors,
    "incomplete": incomplete,
    "review": review,
    "info": info,
}
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(
    f"RADISA COVERAGE: status={summary['status']} objects={objs} "
    f"kernels={dec_k}/{exp_k} bytes={dec_b}/{exp_b} "
    f"error={errors} incomplete={incomplete} review={review}"
)
sys.exit(0 if ok else 1)
PY
}

# Stage A: Unlocked SDK extraction
extract_sdk

# Stage B: Build and package under optional flock (released immediately after packaging)
if [ -n "$LOCK_FILE" ]; then
  mkdir -p "$(dirname "$LOCK_FILE")"
  echo "Waiting for build lock: $LOCK_FILE"
  (
    exec 9>"$LOCK_FILE"
    flock 9
    run_build_and_package
  )
  echo "=== Released build lock: $LOCK_FILE ==="
else
  run_build_and_package
fi

# Stage C: Unlocked parallel verification (Docker smoke + optional radisa + notes draft)
echo "=== 5. Running Docker smoke, notes draft, and optional radisa ISA audit in parallel ==="
mkdir -p "$WORK_DIR/smoke"
SMOKE_LOG="$WORK_DIR/smoke.log"
RADISA_LOG="$WORK_DIR/radisa.log"
NOTES_LOG="$WORK_DIR/notes.log"

bash "$SRC/tools/smoke_docker_oot.sh" \
  --tarball "$TARBALL" \
  --image "$IMAGE" \
  --work-dir "$WORK_DIR/smoke" >"$SMOKE_LOG" 2>&1 &
PID_SMOKE=$!

python3 -B "$SRC/tools/release_notes_draft.py" \
  --repo "$SRC" \
  --version "$VERSION" \
  --arch "$ARCH" \
  --image "$IMAGE" \
  --out "$NOTES_OUT" >"$NOTES_LOG" 2>&1 &
PID_NOTES=$!

PID_RADISA=""
if [ -n "$RADISA_DIR" ]; then
  run_radisa_and_check >"$RADISA_LOG" 2>&1 &
  PID_RADISA=$!
fi

FAIL=0
if ! wait "$PID_SMOKE"; then
  echo "ERROR: smoke_docker_oot.sh failed; see $SMOKE_LOG" >&2
  tail -n 40 "$SMOKE_LOG" >&2 || true
  FAIL=1
else
  echo "--- Docker smoke PASS ---"
fi

if ! wait "$PID_NOTES"; then
  echo "ERROR: release_notes_draft.py failed; see $NOTES_LOG" >&2
  tail -n 40 "$NOTES_LOG" >&2 || true
  FAIL=1
else
  echo "--- Release notes draft PASS ---"
fi

RADISA_STATUS="skipped"
if [ -n "$PID_RADISA" ]; then
  if ! wait "$PID_RADISA"; then
    echo "ERROR: radisa ISA audit failed; see $RADISA_LOG" >&2
    tail -n 40 "$RADISA_LOG" >&2 || true
    FAIL=1
    RADISA_STATUS="FAIL"
  else
    echo "--- radisa ISA audit PASS ---"
    RADISA_STATUS="PASS"
  fi
fi

if [ "$FAIL" -ne 0 ]; then
  exit 1
fi

SHA="$(awk '{print $1}' "${TARBALL}.sha256")"
SIZE_BYTES="$(stat -c '%s' "$TARBALL")"
GIT_SHA="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)"

python3 -B - "$REPORT" "$REPORT_JSON" "$VERSION" "$IMAGE" "$ARCH" "$(basename "$TARBALL")" "$SIZE_BYTES" "$SHA" "$GIT_SHA" "$NOTES_OUT" "$RADISA_STATUS" "$WORK_DIR/radisa-summary.json" "$SKIP_ISOLATED" <<'PY'
import json, pathlib, sys

md_path = pathlib.Path(sys.argv[1])
json_path = pathlib.Path(sys.argv[2])
version, image, arch, tarball_name = sys.argv[3:7]
size_bytes = int(sys.argv[7])
sha, git_sha, notes_out, radisa_status = sys.argv[8:12]
radisa_json_path = pathlib.Path(sys.argv[12])
skip_isolated = sys.argv[13] == "1"

radisa_data = None
if radisa_json_path.is_file():
    radisa_data = json.loads(radisa_json_path.read_text(encoding="utf-8"))

payload = {
    "version": version,
    "git_sha": git_sha,
    "stock_image": image,
    "arch": arch,
    "tarball_name": tarball_name,
    "size_bytes": size_bytes,
    "sha256": sha,
    "verify_oot": "PASS",
    "isolated_builds": "skipped" if skip_isolated else "PASS",
    "smoke_docker": "PASS",
    "radisa_status": radisa_status,
    "radisa": radisa_data,
    "notes_draft": notes_out,
    "overall_pass": (radisa_status in ("PASS", "skipped")),
}
json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

radisa_line = radisa_status
if radisa_data:
    if "instructions_known" in radisa_data:
        inst_tot = int(radisa_data["instructions_known"]) + int(radisa_data.get("instructions_unknown", 0))
        radisa_line = (
            f"{radisa_status} ({radisa_data['unique_objects']} unique objects, "
            f"{radisa_data['fully_decoded_kernels']}/{radisa_data['expected_kernels']} kernels decoded, "
            f"{radisa_data['instructions_known']}/{inst_tot} instructions, {radisa_data['errors']} ISA errors)"
        )
    else:
        radisa_line = (
            f"{radisa_status} ({radisa_data['unique_objects']} unique objects, "
            f"{radisa_data['fully_decoded_kernels']}/{radisa_data['expected_kernels']} kernels decoded, "
            f"{radisa_data['decoded_bytes']} bytes, {radisa_data['errors']} ISA errors)"
        )

md = f"""# Automated Release Gate Report: {version}

- **Commit:** `{git_sha}`
- **Stock Radiance image:** `{image}`
- **Arch tag:** `{arch}`
- **Tarball:** `{tarball_name}` (`{size_bytes}` bytes)
- **SHA-256:** `{sha}`
- **verify_oot.sh:** PASS (isolated builds: `{payload['isolated_builds']}`)
- **smoke_docker_oot.sh --tarball:** PASS
- **radisa ISA audit:** {radisa_line}
- **Release notes draft:** `{notes_out}`

Ready for maintainer review and Draft release staging before publishing.
"""
md_path.write_text(md, encoding="utf-8")
PY

echo "=== GATE REPORTS WRITTEN ==="
echo "Markdown: $REPORT"
echo "JSON    : $REPORT_JSON"
cat "$REPORT"
