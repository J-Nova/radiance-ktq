# Building and Verifying `radiance-ktq`

This guide covers manual CMake builds, per-plugin toggles, host and GPU test suites, release packaging, and recipe tools.
For a one-command install, see [`install.sh`](../install.sh) in the [root README](../README.md).

## Prerequisites

### Build Tools

| Tool | Minimum Version | Notes |
|---|---|---|
| CMake | `>= 3.24` | Required by root `CMakeLists.txt` |
| Ninja | any recent | Recommended generator (`-G Ninja`) |
| C / C++ compiler | GCC `>= 12` or Clang `>= 16` | C11 and C++20 support required |
| Python | `>= 3.10` | Used for recipe validation, level stamping, and host tool tests |
| ROCm / `hipcc` | `>= 6.4` (RDNA 4 `gfx1201`) | Required only when `-DKTQ_BUILD_HIP=ON` (host-only builds work without ROCm) |

### Radiance `v2.9.0` (Plugin ABI 50) SDK Prefix

No Radiance core source tree is required at build time. CMake only needs `<sdk-prefix>` containing `radianceConfig.cmake` and the ABI 50 headers.

**Option A: Extract `/opt/radiance` from the official Docker image (fastest):**

```bash
mkdir -p /path/to/radiance-sdk
docker create --name rad-sdk-tmp stilldeadcode/radiance:2.9.0
docker cp rad-sdk-tmp:/opt/radiance/. /path/to/radiance-sdk/
docker rm rad-sdk-tmp
```

**Option B: Install from upstream [Radiance](https://codeberg.org/StillDeadcode/radiance) source (`v2.9.0`):**

```bash
git clone --branch v2.9.0 https://codeberg.org/StillDeadcode/radiance.git
cmake -S radiance -B radiance/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/path/to/radiance-sdk
cmake --build radiance/build -j
cmake --install radiance/build
```

Then pass `-DCMAKE_PREFIX_PATH=/path/to/radiance-sdk` when configuring `radiance-ktq`.

See also [docs/ENVIRONMENT.md](ENVIRONMENT.md) for runtime environment variables and [docs/GLOSSARY.md](GLOSSARY.md) for KTQ and Radiance terminology.

## Repository Layout

- `cmake/`: Shared ABI 50 guard (`KtqOotHelpers.cmake`).
- `common/ktqimport/`: KTQ wire format (with legacy `exl3i` compatibility), `mad` codebook headers, bit-exact C99 reference decoder (`-ffp-contract=off`), and `ktqi` ABI (`KTQI_IFACE_VERSION = 10`, `KTQI_MOE_IFACE_VERSION = 7`).
- `common/ktq_arch/`: Shared C++20 KTQ architecture helpers (`ktq_dense_op.h`, `ktq_fuse.h`, `rad_block_mlp_ktq.h`, `rad_block_moe_q_ktq.h`, `rad_block_dflash2_ktq.h`).
- `common/tests/`: Standalone host test harness (`rad_test.h`, `arch_fakes.h`, `oot_claim_stubs.cpp`, `ktq_arch_m1_test.cpp`).
- `plugins/`: One directory per plugin (`ktqi`, `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `ktqquant`, `qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash_ktq`, `ricursive_ktq`, `deepseek41_ktq`).
- `examples/`: Copy-paste serving configs and legacy `hy4-chat-template.jinja`.
- `tools/`: Recipe checker (`ktq_recipe_check.py`), level stamp helper (`ktq_level_stamp.py`), release packager (`package_release.sh`), release pipeline (`release_oot.sh`), Docker smoke check (`smoke_docker_oot.sh`), unified GPU gate (`gpu_gate_oot.sh`), benchmark/KL runner and A/B comparator (`bench_oot.py`, `bench_compare.py`), and end-to-end verification (`verify_oot.sh`).

## Manual CMake Builds

### Host-only build and unit tests (no ROCm required)

```bash
cmake -S . -B build-host -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-host -j
ctest --test-dir build-host -L host --output-on-failure
```

### Full RDNA 4 (`gfx12`) build, install, and plugin check

```bash
cmake -S . -B build-hip -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DRAD_PLUGIN_INSTALL_HOME=<radiance-home> \
  -DKTQ_BUILD_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hip -j
ctest --test-dir build-hip -L host --output-on-failure
cmake --install build-hip
```

Verify registration against stock Radiance:

```bash
RADIANCE_HOME=<radiance-home> <sdk-prefix>/bin/rad-info --plugins
```

On a machine with a `gfx12` GPU, run the device selftests or the unified GPU gate runner (`--suite quick|full`, emits JSON and Markdown reports).
Defaults target a dedicated single-GPU host (`--cards 0 --tp 1`, no CPU pinning, no external card lock):

```bash
ctest --test-dir build-hip -L gpu --output-on-failure

# Dry-run on CPU-only machines
bash tools/gpu_gate_oot.sh --dry-run

# Unified RDNA 4 GPU gate on a dedicated single-GPU host
bash tools/gpu_gate_oot.sh \
  --suite full \
  --build-dir build-hip \
  --home <radiance-home> \
  --cards 0 \
  --tp 1 \
  --work-dir <work-dir>

# Reproducible microbench, BetterBench c1..c8 + KL runner, and A/B comparator
python3 -B tools/bench_oot.py micro --dry-run
python3 -B tools/bench_oot.py serving --dry-run
python3 -B tools/bench_compare.py --baseline base.json --candidate cand.json --fail-on-regress
```

### GPU gate on your own host

`tools/gpu_gate_oot.sh`, `tools/gpu_check_chaining_matrix.sh`, and `tools/gpu_check_kda_fusion.sh` run on any dedicated single- or multi-GPU RDNA 4 host without a custom lock script:

- **Dedicated single-GPU host (default):** pass `--build-dir` (and optionally `--home` / `--model`). `--cards` defaults to `0`, `--tp` defaults to `1`, `--cpuset-cpus` is unset, and `--lock-cmd` is optional (the script prints a warning when running live without external card locks).
- **Dedicated multi-GPU host (TP2 or TP4):** pass explicit comma-separated ROCm device indices and matching `--tp`, for example `--cards 0,1 --tp 2` (or `--cards 0,1,2,3 --tp 4`). Add `--cpuset-cpus 0-7` if you want to pin Docker containers to specific CPU cores (up to 12 cores).
- **Shared multi-tenant host (`--lock-cmd`):** pass `--lock-cmd <script>` and `--lock-names <csv>` (at least `ceil(num_cards / 2)` lock names) to coordinate GPU access. The lock script must accept three neutral subcommands:
  - `<lock-cmd> status` (inspect current lock state)
  - `OWNER=<user> <lock-cmd> acquire <name> "<reason>"` (claim `<name>`)
  - `OWNER=<user> <lock-cmd> release <name>` (release `<name>`, also called in reverse order on exit)

Example TP2 run with a custom lock wrapper on a shared host:

```bash
bash tools/gpu_gate_oot.sh \
  --suite full \
  --build-dir build-hip \
  --home <radiance-home> \
  --model /path/to/model.rad \
  --cards 0,1 \
  --tp 2 \
  --cpuset-cpus 0-7 \
  --lock-cmd /path/to/card-lock.sh \
  --lock-names pair01 \
  --work-dir /tmp/ktq-gpu-gate
```

### Single-plugin iteration

Disable unused plugins to rebuild only the plugin you are editing:

```bash
cmake -S . -B build-gemma4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_NEMOTRONH=OFF \
  -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF \
  -DKTQ_BUILD_GEMMA4=ON
cmake --build build-gemma4 -j
ctest --test-dir build-gemma4 -L host --output-on-failure
```

## CMake Options

| Option | Default | Description |
|---|---|---|
| `KTQ_BUILD_TESTS` | `ON` | Build host unit, `dlopen` claim, and (when HIP is enabled) GPU tests |
| `KTQ_BUILD_HIP` | `ON` | Build `gfx12` HIP kernel plugins (`ktqi.so`, `libr4d_bailing.so`, `libr4d_hy4flash.so`, `libr4d_ricursive.so`, `libr4d_qwen4moe.so`, `libr4d_qwen4_prefill.so`) when ROCm is available |
| `KTQ_BUILD_KERNELS` | `ON` | Build `plugins/ktqi` (`ktqi.so` and host/GPU kernel tests) |
| `KTQ_BUILD_QUANT` | `ON` | Build `plugins/ktqquant` (`ktqquant.so`) |
| `KTQ_BUILD_QWEN35` | `ON` | Build `plugins/qwen35_ktq` (`qwen35_ktq.so`, multi-claim `qwen35` + `qwen35moe`) |
| `KTQ_BUILD_QWEN4` | `ON` | Build `plugins/qwen4_ktq` (`qwen4_ktq.so`, multi-claim `qwen4exp` + `qwen4moe` + `qwen4`) and `plugins/libr4d_qwen4moe` (`libr4d_qwen4moe.so`) |
| `KTQ_BUILD_QWEN4_PREFILL_KERNELS` | `${KTQ_BUILD_HIP}` | Build `plugins/libr4d_qwen4_prefill` (`libr4d_qwen4_prefill.so`) |
| `KTQ_BUILD_GEMMA4` | `ON` | Build `plugins/gemma4_ktq` (`gemma4_ktq.so`) |
| `KTQ_BUILD_BAILING` | `ON` | Build `plugins/bailing_ktq` (`bailing_ktq.so`) |
| `KTQ_BUILD_BAILING_KERNELS` | `${KTQ_BUILD_HIP}` | Build `plugins/libr4d_bailing` (`libr4d_bailing.so`) |
| `KTQ_BUILD_NEMOTRONH` | `ON` | Build `plugins/nemotronh_ktq` (`nemotronh_ktq.so`) |
| `KTQ_BUILD_NEMOTRON35_EMBED` | `ON` | Build `plugins/nemotron35_embed_ktq` (`nemotron35_embed_ktq.so`) |
| `KTQ_BUILD_HY4` | `ON` | Build `plugins/hyv4flash_ktq` (`hyv4flash.so`) and `plugins/libr4d_hy4flash` (`libr4d_hy4flash.so`) |
| `KTQ_BUILD_RICURSIVE` | `ON` | Build `plugins/ricursive_ktq` (`ricursive_ktq.so`) and `plugins/libr4d_ricursive` (`libr4d_ricursive.so`) |
| `KTQ_BUILD_DEEPSEEK41` | `ON` | Build `plugins/deepseek41_ktq` (`deepseek41_ktq.so`) |
| `KTQ_ENABLE_PP2XTP2` | `ON` | Compile opt-in experimental `PP2xTP2` pipeline stage support (still requires `RADIANCE_KTQ_PP2XTP2=1` at runtime; set `OFF` to compile out activation) |
| `KTQ_OOT_GFX12_TARGETS` | auto | Explicit `gfx12` target list (falls back to `RAD_GPU_TARGETS`, then `CMAKE_HIP_ARCHITECTURES`) |
| `KTQI_ALIGN_PAGE` | `ON` | Align `ktqi` HIP device functions to 4 KiB (`-falign-functions=4096`) |
| `KTQI_BUILD_ID` | git hash | Override build ID reported by `ktqi.so` in `rad_plugin_info` |
| `RAD_PLUGIN_INSTALL_HOME` | SDK default | Destination `RADIANCE_HOME` directory used by `cmake --install` |

## Docker Builds

- **Runtime overlay (`Dockerfile.overlay`):** Layers a prebuilt release `.tar.gz` or locally built plugin directory onto the minimal `stilldeadcode/radiance:2.9.0` runtime image (`RADIANCE_HOME=/opt/radiance-ktq-home:/opt/radiance/share/radiance`).
- **Source build (`Dockerfile.build`):** Compiles all plugins inside a Radiance `v2.9.0` SDK builder image (`CMake` + `ROCm/HIP` + `radianceConfig.cmake`) using `./install.sh --no-stock-links`, then copies `/opt/radiance-ktq-home` into `stilldeadcode/radiance:2.9.0`:

```bash
docker build -f Dockerfile.build \
  --build-arg BUILDER_IMAGE=<your-radiance-v2.9.0-sdk-image> \
  --build-arg RADIANCE_PREFIX=/usr/local \
  --build-arg RADIANCE_IMAGE=stilldeadcode/radiance:2.9.0 \
  --build-arg GPU_TARGETS=gfx1201 \
  -t radiance-ktq:2.9.0 .
```

## End-to-End Verification and Release Packaging

Run the full out-of-tree gate (full build, host and `dlopen(RTLD_NOW)` claim tests, `cmake --install`, combined `RADIANCE_HOME=<oot>:<stock>` `rad-info --plugins`, `rad-schemas` 0-disagree check against all stock kernel plugins, chained scalar-load ISA audit, and isolated per-plugin builds):

```bash
bash tools/verify_oot.sh <sdk-prefix> <work-dir>
```

### Fast PR Verification, `ccache`, and RAM Temp Files

For day-to-day PR iteration, pass `--skip-isolated` to run steps 1 to 5c (full build, host tests, `cmake --install`, `rad-info`, `rad-schemas`, chained scalar-load ISA audit, and recipe compile) while skipping step 6 (the 12 isolated per-plugin rebuilds). Run the full `verify_oot.sh` (without `--skip-isolated`) before releases or after editing shared headers or CMake files.

```bash
# Fast PR check (skips step 6 isolated rebuilds)
JOBS=24 bash tools/verify_oot.sh --skip-isolated <sdk-prefix> <work-dir>

# Disable automatic ccache launcher wiring if needed
bash tools/verify_oot.sh --no-ccache <sdk-prefix> <work-dir>
```

Build-time tips for ROCm/HIP (`gfx1201`) builds:

- **`ccache` auto-detection:** `tools/verify_oot.sh` automatically enables `ccache` via `CMAKE_C_COMPILER_LAUNCHER`, `CMAKE_CXX_COMPILER_LAUNCHER`, and `CMAKE_HIP_COMPILER_LAUNCHER` whenever `ccache` is on `PATH` (unless `--no-ccache` or an explicit launcher flag is passed). Point `CCACHE_DIR` to fast local NVMe storage so cached objects persist across clean-room runs and container restarts.
- **Keep active build trees on NVMe:** Place `<work-dir>` and `CCACHE_DIR` on local NVMe storage instead of spinning disks; HIP device compilation generates many intermediate objects and link files.
- **Compiler temp files in RAM (`TMPDIR=/dev/shm`):** Inside Docker build containers, mount sufficient shared memory (`--shm-size=8g`) and set `-e TMPDIR=/dev/shm` so `clang` and `lld` keep temporary files in RAM.
- **Thread budget (`JOBS`):** `tools/verify_oot.sh` defaults to `min(nproc, 24)`. Override with `JOBS=<N>` (and `--cpuset-cpus` in Docker) on shared hosts to leave cores free for serving workloads.

Package built `.so` plugins into a drop-in release tarball with `<pkg>.tar.gz.sha256`:

```bash
bash tools/package_release.sh <radiance-home-overlay> ktq-2.9.0-r0.6.7 linux-x86_64-gfx1201 <out-dir>
```

Or run the automated end-to-end release pipeline (`verify_oot.sh` -> `package_release.sh` -> `smoke_docker_oot.sh --tarball` -> contributor attribution and release notes draft via `release_notes_draft.py`, without pushing tags or publishing):

```bash
# Dry-run on CPU (prints planned commands and release notes preview)
bash tools/release_oot.sh --dry-run --version ktq-2.9.0-r0.6.7

# Full build, verify, package, and Docker smoke run
bash tools/release_oot.sh --version ktq-2.9.0-r0.6.7 --prefix <sdk-prefix> --work-dir <work-dir>
```

Run the CPU CI config, workflow, and recipe checks locally:

```bash
python3 -B tools/validate_ci_configs.py
python3 -B -m unittest discover -s tools/tests -p 'test_*.py' -v
```

## Recipe and Level Tools

Check a recipe against a KTQ (or legacy EXL3) level directory and checkpoint:

```bash
python3 -B -I tools/ktq_recipe_check.py \
  --recipe plugins/ktqquant/recipes/<model>.recipe <level-dir> <checkpoint-dir>
```

Write a `mad` codebook `stamp.json` to a level directory that does not have one:

```bash
python3 -I tools/ktq_level_stamp.py <level-dir>
```
