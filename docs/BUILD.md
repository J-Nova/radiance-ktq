# Build, Test, and Packaging Guide

This guide covers building `radiance-ktq` against a Radiance `v2.13.0` (Plugin ABI 53) SDK prefix, running verification gates, and packaging release tarballs.

## Prerequisites

- CMake `>= 3.24`, Ninja, and a C++20 compiler (GCC or Clang)
- ROCm/HIP for RDNA 4 (`gfx1201`, `gfx1200`, or `gfx12-generic`) to build GPU kernel plugins (optional for host-only builds)
- Installed **Radiance `v2.13.0`** SDK prefix containing `radianceConfig.cmake`, `rad_abi.h` (Plugin ABI 53), `rad-info`, and `rad-schemas`

### Obtaining a Radiance `v2.13.0` SDK Prefix

**Option A: Extract `/opt/radiance` from `stilldeadcode/radiance:2.13.0` (fastest):**

```bash
mkdir -p /path/to/radiance-sdk
cid="$(docker create stilldeadcode/radiance:2.13.0 /bin/true)"
docker export "$cid" | tar -x -C /path/to/radiance-sdk --strip-components=2 opt/radiance
docker rm "$cid"
```

**Option B: Build and install from upstream source (`v2.13.0`):**

```bash
git clone --branch v2.13.0 https://git.radiance.stilldeadco.de/radiance/radiance-ro.git radiance
cmake -S radiance -B radiance/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/path/to/radiance-sdk
cmake --build radiance/build -j
cmake --install radiance/build
```

Pass `-DCMAKE_PREFIX_PATH=/path/to/radiance-sdk` when configuring `radiance-ktq`.
See [docs/ENVIRONMENT.md](ENVIRONMENT.md) for runtime variables and [docs/GLOSSARY.md](GLOSSARY.md) for terminology.

## Repository Layout

- `cmake/`: Shared ABI 53 guard (`KtqOotHelpers.cmake`).
- `common/ktqimport/`: KTQ wire format (with legacy `exl3i` compatibility), `mad` codebook headers, bit-exact C99 reference decoder (`-ffp-contract=off`), and `ktqi` ABI (`KTQI_IFACE_VERSION = 10`, `KTQI_MOE_IFACE_VERSION = 8`).
- `common/ktq_arch/`: Shared C++20 architecture helpers, fused dense/MoE/DFlash2 blocks, and kernel option resolvers.
- `common/r4d_chain.h`: Shared ABI 53 GPU kernel chaining helpers.
- `common/tests/`: Shared host unit test harness and claim stubs.
- `plugins/`: One directory per plugin (`ktqi`, `ktqi_heph`, `ktquant`, `libr4d_bailing`, `libr4d_deepseek41`, `libr4d_gemma4`, `libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_ricursive`, `bailing_ktq`, `deepseek41_ktq`, `gemma4_ktq`, `hyv4flash_ktq`, `museglimmer_ktq`, `nemochonk_ktq`, `nemotron35_decision_ktq`, `nemotron35_embed_ktq`, `nemotronh_ktq`, `qwen35_ktq`, `qwen4_ktq`, `ricursive_ktq`).
- `examples/`: Serving YAMLs for unmodified stock Radiance `v2.13.0`.
- `tools/`: Recipe/level tools, `verify_oot.sh`, `package_release.sh`, `release_oot.sh`, `smoke_docker_oot.sh`, `gpu_gate_oot.sh`, and ISA/spill audits.

## Manual CMake Builds

### Host-Only Build and Unit Tests (No ROCm Required)

```bash
cmake -S . -B build-host -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DCMAKE_BUILD_TYPE=Release \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-host -j
ctest --test-dir build-host -L host --output-on-failure
```

### Full RDNA 4 (`gfx12`) Build, Install, and Plugin Check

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
RADIANCE_HOME=<radiance-home> <sdk-prefix>/bin/rad-info --plugins
```

### GPU Tests and Benchmarks (RDNA 4 Host)

```bash
ctest --test-dir build-hip -L gpu --output-on-failure

# Unified GPU gate (defaults: --cards 0 --tp 1, no lock required on dedicated hosts)
bash tools/gpu_gate_oot.sh --dry-run
bash tools/gpu_gate_oot.sh --suite full --build-dir build-hip --home <radiance-home> \
  --cards 0 --tp 1 --work-dir <work-dir>
```

For microbenchmarks, BetterBench `c1..c8` + KL runs, and A/B regression comparison (`eval/bench_oot.py` and `eval/bench_compare.py`), use [`ktquant/ktq-tooling`](https://git.radiance.stilldeadco.de/ktquant/ktq-tooling).

On multi-GPU hosts, pass explicit device indices and matching `--tp` (for example `--cards 0,1 --tp 2` and optional `--cpuset-cpus 0-7`).
On shared multi-tenant hosts, pass `--lock-cmd <script>` and `--lock-names <csv>` where `<script>` supports `status`, `OWNER=<user> <script> acquire <name> "<reason>"`, and `OWNER=<user> <script> release <name>`.

### Single-Plugin Iteration

Build and test a single target from an existing build directory, or disable unused plugins at configure time:

```bash
# Fast target build inside an existing build directory:
cmake --build build-host -j --target gemma4_ktq gemma4_ktq_test
ctest --test-dir build-host -R 'gemma4_ktq' --output-on-failure

# Or isolated CMake configure for a single plugin:
cmake -S . -B build-gemma4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<sdk-prefix> \
  -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_QWEN4=OFF -DKTQ_BUILD_QWEN4_PREFILL_KERNELS=OFF \
  -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_BAILING_KERNELS=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_NEMOTRON35_EMBED=OFF -DKTQ_BUILD_NEMOTRON35_DECISION=OFF \
  -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_RICURSIVE=OFF \
  -DKTQ_BUILD_DEEPSEEK41=OFF -DKTQ_BUILD_MUSEGLIMMER=OFF \
  -DKTQ_BUILD_NEMOCHONK=OFF -DKTQ_BUILD_GEMMA4=ON
cmake --build build-gemma4 -j
ctest --test-dir build-gemma4 -L host --output-on-failure
```

## CMake Options

| Option | Default | Description |
|---|---|---|
| `KTQ_BUILD_TESTS` | `ON` | Build host unit, `dlopen` claim, and GPU tests |
| `KTQ_BUILD_HIP` | `ON` | Build `gfx12` HIP kernel plugins when ROCm is available |
| `KTQ_BUILD_KERNELS` | `ON` | Build `plugins/ktqi` (`ktqi.so`) |
| `KTQ_BUILD_QUANT` | `ON` | Build `plugins/ktquant` (`ktqquant.so`) |
| `KTQ_BUILD_QWEN35` | `ON` | Build `plugins/qwen35_ktq` (`qwen35_ktq.so`) |
| `KTQ_BUILD_QWEN4` | `ON` | Build `plugins/qwen4_ktq` (`qwen4_ktq.so`) and `plugins/libr4d_qwen4moe` (`libr4d_qwen4moe.so`) |
| `KTQ_BUILD_QWEN4_PREFILL_KERNELS` | `${KTQ_BUILD_HIP}` | Build `plugins/libr4d_qwen4_prefill` (`libr4d_qwen4_prefill.so`) |
| `KTQ_BUILD_GEMMA4` | `ON` | Build `plugins/gemma4_ktq` (`gemma4_ktq.so`) and `plugins/libr4d_gemma4` (`libr4d_gemma4.so`) |
| `KTQ_BUILD_BAILING` | `ON` | Build `plugins/bailing_ktq` (`bailing_ktq.so`) |
| `KTQ_BUILD_BAILING_KERNELS` | `${KTQ_BUILD_HIP}` | Build `plugins/libr4d_bailing` (`libr4d_bailing.so`) |
| `KTQ_BUILD_NEMOTRONH` | `ON` | Build `plugins/nemotronh_ktq` (`nemotronh_ktq.so`) |
| `KTQ_BUILD_NEMOTRON35_EMBED` | `ON` | Build `plugins/nemotron35_embed_ktq` (`nemotron35_embed_ktq.so`) |
| `KTQ_BUILD_NEMOTRON35_DECISION` | `ON` | Build `plugins/nemotron35_decision_ktq` (`nemotron35_decision_ktq.so`) |
| `KTQ_BUILD_HY4` | `ON` | Build `plugins/hyv4flash_ktq` (`hyv4flash.so`) and `plugins/libr4d_hy4flash` (`libr4d_hy4flash.so`) |
| `KTQ_BUILD_RICURSIVE` | `ON` | Build `plugins/ricursive_ktq` (`ricursive_ktq.so`) and `plugins/libr4d_ricursive` (`libr4d_ricursive.so`) |
| `KTQ_BUILD_DEEPSEEK41` | `ON` | Build `plugins/deepseek41_ktq` (`deepseek41_ktq.so`) and `plugins/libr4d_deepseek41` (`libr4d_deepseek41.so`) |
| `KTQ_BUILD_MUSEGLIMMER` | `ON` | Build `plugins/museglimmer_ktq` (`museglimmer_ktq.so`) and `plugins/libr4d_museglimmer` (`libr4d_museglimmer.so`) |
| `KTQ_BUILD_NEMOCHONK` | `ON` | Build `plugins/nemochonk_ktq` (`nemochonk_ktq.so`) and `plugins/libr4d_nemochonk` (`libr4d_nemochonk.so`) |
| `KTQ_BUILD_HEPH` | `${KTQ_BUILD_HIP}` | Build `plugins/ktqi_heph` (`ktqi_heph.so`), kernels for trellis-coded MXFP4 (HEPH) experts |
| `KTQ_OOT_GFX12_TARGETS` | auto | Explicit `gfx12` target list (falls back to `RAD_GPU_TARGETS`, then `CMAKE_HIP_ARCHITECTURES`) |
| `KTQI_ALIGN_PAGE` | `ON` | Align `ktqi` device functions to 4 KiB (`-falign-functions=4096`) |
| `KTQI_BUILD_ID` | git hash | Override build ID reported by `ktqi.so` in `rad_plugin_info` |
| `RAD_PLUGIN_INSTALL_HOME` | SDK default | Destination `RADIANCE_HOME` for `cmake --install` |

## Docker Builds

- **Runtime overlay (`Dockerfile.overlay`):** Layers a release tarball or plugin directory onto `stilldeadcode/radiance:2.13.0`.
- **Source build (`Dockerfile.build`):** Compiles plugins inside an SDK builder image and copies `/opt/radiance-ktq-home` into `stilldeadcode/radiance:2.13.0`:

```bash
docker build -f Dockerfile.build \
  --build-arg BUILDER_IMAGE=<your-radiance-v2.13.0-sdk-image> \
  --build-arg RADIANCE_PREFIX=/usr/local \
  --build-arg RADIANCE_IMAGE=stilldeadcode/radiance:2.13.0 \
  --build-arg GPU_TARGETS=gfx1201 \
  -t radiance-ktq:2.13.0 .
```

## Verification and Release Packaging

Run the full out-of-tree gate (build, host/claim tests, install, `rad-info`, `rad-schemas` `0 disagree`, chain scalar-load ISA audit, and isolated per-plugin builds):

```bash
bash tools/verify_oot.sh <sdk-prefix> <work-dir>
```

For fast PR iteration, pass `--skip-isolated` to skip step 6 (the isolated per-plugin rebuilds). Run the full pass before releases or after changing shared headers or CMake files:

```bash
JOBS=24 bash tools/verify_oot.sh --skip-isolated <sdk-prefix> <work-dir>
bash tools/verify_oot.sh --no-ccache <sdk-prefix> <work-dir>
```

ROCm build tips:
- **`ccache`:** Auto-enabled when `ccache` is on `PATH`; store `CCACHE_DIR` and `<work-dir>` on NVMe.
- **RAM temp files:** Pass `--shm-size=8g -e TMPDIR=/dev/shm` in Docker containers.
- **Thread budget:** `JOBS` defaults to `min(nproc, 24)`. Lower `JOBS` or set `--cpuset-cpus` on shared hosts.

Package a release tarball and SHA-256 checksum, or run the full release pipeline:

```bash
bash tools/package_release.sh <radiance-home-overlay> ktq-2.13.0-r0.7.8 linux-x86_64-gfx1201 <out-dir>
bash tools/release_oot.sh --dry-run --version ktq-2.13.0-r0.7.8
bash tools/release_oot.sh --version ktq-2.13.0-r0.7.8 --prefix <sdk-prefix> --work-dir <work-dir>
```

Run CPU CI checks locally:

```bash
python3 -B tools/validate_ci_configs.py
python3 -B tools/lint_repo.py --privacy
python3 -B -m unittest discover -s tools/tests -p 'test_*.py' -v
```

## Recipe and Level Tools

```bash
python3 -B -I tools/ktq_level_stamp.py <level-dir>
python3 -B -I tools/ktq_recipe_check.py \
  --recipe plugins/ktquant/recipes/<model>.recipe <level-dir> <checkpoint-dir>
```
