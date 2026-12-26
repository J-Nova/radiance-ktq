# radup: Multi-Profile Radiance and OOT Plugin Lifecycle Manager

> **Status: Archived / Superseded.** `tools/rad-pm/` has been retired from `radiance-ktq`, and `radup` lives in its own standalone repository. The 2026-12-11 design sections below are kept as historical reference.

*   **Author:** keptn42
*   **Status:** Archived / Superseded (2026-12-11 proposal)
*   **Date:** 2026-12-11
*   **Repositories:** `codeberg.org/keptn42/radup` (primary Go CLI); `https://git.radiance.stilldeadco.de/ktquant/radiance-ktq` (OOT plugin manifest generator; legacy `tools/rad-pm/` retired)

--------------------------------------------------------------------------------

## Overview

`radup` is a Linux-only static Go CLI that manages fresh-install and multi-profile deployments of [Radiance](https://codeberg.org/StillDeadcode/radiance) (an LLM inference server for AMD and CPU/GPU backends) together with ABI-checked out-of-tree (OOT) plugins such as [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq) (Knapsack Trellis Quant, KTQ, quantization and architecture plugins).

`radup` lives in its own lightweight repository (`codeberg.org/keptn42/radup`) and replaces the transitional `tools/rad-pm/` overlay CLI in `radiance-ktq` after v1 passes all gates so users maintain a single tool. Version 1 targets **Podman (`>= 4.4`) Quadlets and Linux `systemd`** in both user scope (default) and `--system` scope. Docker `.service` units, host-compiled SDK overlays (`host-sdk`), custom non-curated Core flavors, built-in notification engines, and remote signed registry sync (including Post-Quantum signing) are deferred to Tier 2 (`## Future Improvements`).

## The Problem

Operating Radiance with OOT plugins currently forces users to coordinate four error-prone steps by hand on every release:

1. **Fragile container setup:** Starting Radiance on AMD GPUs requires 10 to 15 host-specific ROCm flags (`/dev/kfd`, `/dev/dri` render nodes, `video`/`render` groups, `--ipc=host`, `RLIMIT_MEMLOCK`, `seccomp=unconfined`, `HSA_ENABLE_IPC_MODE_LEGACY=1`, `ROCR_VISIBLE_DEVICES`, and `RADIANCE_HOME`). Clean container hosts also lack host ROCm userspace utilities such as `rocm_agent_enumerator`.
2. **ABI skew between Core and OOT plugins:** Radiance enforces a strict plugin C-ABI (`RAD_ABI_VERSION`, ABI 50 in Radiance `2.9.0`). Updating the Core container image before every installed OOT plugin publishes matching ABI binaries breaks server startup.
3. **Unsafe in-place upgrades and unreliable rollbacks:** Replacing `.so` files in place or tracking floating container tags (such as the experimental pipeline-parallel `pp2xtp2` image) breaks rollbacks when an upgrade regresses a live workload. The transitional `tools/rad-pm/` MVP also used symlinks that escape container bind mounts, lacked file locking, and had unvalidated remote download URLs.
4. **Multi-profile and multi-flavor friction:** Operators on multi-GPU servers run separate Radiance instances for different tensor-parallel splits (`tp1` vs. `tp2`), TCP ports, or Core flavors (`stock` vs. experimental `pp2xtp2`, a patched Core image supporting 2-stage pipeline + tensor parallelism). Without profile isolation, overlapping GPU assignments, port collisions, or mixed plugin overlays disrupt running services.

`radup` solves these problems by managing each profile as an isolated, digest-pinned generation of **(Core image digest + hardlinked OOT plugin tree)** paired with a user-owned `radiance.yaml` bind mount, an embedded curated repository registry, pull-quota-exempt compatibility checks, hardened GPU-free dry preflight verification, atomic unit switching, and offline rollback.

## Goals

*   **Guided fresh install on Linux:** Enable a user on a clean Linux host (with host `amdgpu`/`amdkfd` kernel driver and Podman `>= 4.4`) to detect AMD GPUs via `/sys/class/kfd`, initialize a `default` profile (generating a starter `radiance.yaml` when `--model` is provided without `--config`), install curated OOT plugins, and start Radiance with native `systemd` Quadlets.
*   **Multi-profile isolation:** Run multiple independent profiles on one host with PCI-addressed GPU device paths mapped explicitly to `/dev/dri/renderD<minor>` (reconciled on `radup up` if `drm_render_minor` shifts across reboots), container-local `ROCR_VISIBLE_DEVICES`, non-overlapping TCP ports, direct read-only mounts of user-owned `radiance.yaml`, and independent Core flavors (`stock` or `pp2xtp2`).
*   **Coordinated Core and OOT compatibility checking:** Query upstream Radiance releases, pull-quota-exempt OCI `HEAD` manifests, `RAD_ABI_VERSION` from git-tag `abi/rad_abi.h`, and each installed OOT's `plugin-manifest.json` to emit a per-profile readiness table and JSON report (`[OK]` / `[WAIT]` / `[REVOKED]`) without pulling multi-GB container layers.
*   **Verified atomic upgrades and offline rollbacks:** Run hardened GPU-free dry preflight (`rad-info --plugins`, dynamic stock-plugin collision checks across all three plugin directories, explicit-arg `rad-schemas`, and `radiance.yaml` validation) in an isolated staging directory before committing an immutable generation, atomically rewriting the Quadlet unit to that generation and pinned `@sha256` digest, verifying live `/health` with fail-fast crash detection, and supporting offline `radup rollback` and local-only `radup gc`.
*   **Composable monitoring via `systemd`:** Provide `radup check --json` and stable exit codes (`0`, `1`, `2`, `10`, `11`, `12`) paired with a documented `systemd` timer template so operators can wire alerts or scheduling using standard Linux tooling without embedding notification SDKs in the binary.
*   **Strict download and archive safety:** Enforce HTTPS, `allowed_hosts` with redirect validation, SHA-256 checksum verification, and safe tar extraction on every downloaded OOT archive.

## Non-Goals

*   **Non-Linux platforms in v1:** `radup` targets Linux only; Windows and macOS hosts are out of scope.
*   **Bare-metal OCI binary extraction:** `radup` does not extract `/opt/radiance` binaries onto host filesystems because glibc and ROCm userspace drift across Linux distributions causes high maintenance cost.
*   **Upstream allowlist hosting:** `radup` does not require `StillDeadcode/radiance` to host the third-party OOT allowlist; curation lives in `codeberg.org/keptn42/radup`.
*   **Custom Radiance engine YAML DSL:** `radup` does not wrap Radiance serving options in a new config language; users own and edit `radiance.yaml` directly.
*   **Background daemon or built-in notification engine in v1:** `radup` runs no persistent daemon, embeds no chat/webhook SDKs, never prefetches multi-GB images automatically, and never silently restarts active services.
*   **Docker `.service`, `host-sdk`, `flavor: custom`, and remote signed registry PKI in v1:** These capabilities are deferred to Tier 2 (`## Future Improvements`) to keep v1 focused, auditable, and testable.

## Critical User Journeys (CUJs)

### CUJ 1: Fresh Linux Host Single-Profile Setup

*   **Given:** A fresh Linux host with an AMD RDNA 4 GPU, working host `amdgpu`/`amdkfd` kernel driver, Podman `>= 4.4`, and no host ROCm userspace tools.
*   **When:** The user runs `radup init --plugin radiance-ktq --model /mnt/models/qwen4.rad` followed by `radup up`.
*   **Then:** `radup` reads `/sys/class/kfd` to detect `gfx1201`, its PCI BDF (`/dev/dri/by-path/pci-...-render`), `drm_render_minor`, and `unique_id`; pulls `stilldeadcode/radiance:2.9.0` pinned to its OCI digest; downloads and SHA-256 verifies the matching `gfx1201` archive from `radiance-ktq`; generates a starter `radiance.yaml` referencing `/models/qwen4.rad` and the installed OOT kernels if no `--config` path is supplied; passes GPU-free dry preflight in a temporary staging directory; commits immutable generation `0001` with hardlinked plugins, sets `current -> generations/0001`, and renders `radup-default.container`; then `radup up` reloads `systemd`, starts the unit, and verifies HTTP 200 on `/health`.

### CUJ 2: Multi-Profile Isolation on a Multi-GPU Server

*   **Given:** A 4-GPU Linux host running profile `gemma-ab` (`tp: 2`, GPUs 0-1, port `8091`, Core flavor `stock`).
*   **When:** The operator adds profile `qwen-cd` (`tp: 2`, GPUs 2-3, port `8081`, Core flavor `stock`, plugin `radiance-ktq`) and a disabled lab profile `exp-cd` (Core flavor `pp2xtp2`, `enabled: false`).
*   **Then:** `radup` verifies that active profiles do not collide on GPU `unique_id` values or TCP ports, isolates each profile's generation tree and `radiance.yaml`, blocks `pp2xtp2` plugins from installing into `stock` profiles, and shows all profiles in `radup status`.

### CUJ 3: Coordinated Core + OOT Upgrade Check and Safe Upgrade

*   **Given:** A host running Radiance `2.9.0` (ABI 50) with `radiance-ktq` installed, and upstream releases Radiance `2.10.0` (ABI 51).
*   **When:** The user or a `systemd` timer runs `radup check` before `radiance-ktq` ships ABI 51, and again after `radiance-ktq` publishes ABI 51.
*   **Then:** On the first check, `radup` reads `RAD_ABI_VERSION` from git-tag `abi/rad_abi.h` and checks the OCI manifest via `HEAD` without pulling layers, prints `[WAIT]` naming `radiance-ktq`, and exits `11`. After `radiance-ktq` ships ABI 51, `radup check` prints `[OK]` and exits `10`. Running `radup upgrade` stages and validates generation `N+1` via dry preflight, commits generation `N+1`, atomically updates the Quadlet unit, verifies `/health`, and retains generation `N` for offline rollback.

### CUJ 4: Revoked OOT Plugin Handling

*   **Given:** A running profile includes an OOT plugin that moves to `status: revoked` (with a reason) in a newer `radup` release's embedded registry.
*   **When:** The user runs `radup check` or `radup upgrade`.
*   **Then:** `radup` flags the plugin `[REVOKED]`, prints the reason, blocks automatic upgrades for that plugin, leaves the active generation untouched on disk, exits `12`, and prints `radup profile remove-plugin <profile> <plugin> && radup upgrade <profile>`. After removing the plugin from profile YAML, `radup check` detects the plugin-set diff against active `generation.json` (`OK_OOT_PATCH`) so `radup upgrade <profile>` builds and activates a clean generation without the revoked `.so`.

### CUJ 5: Failed Live Upgrade and Offline Rollback

*   **Given:** An operator upgrades profile `qwen-cd` from generation `0003` (Radiance `2.9.0`) to generation `0004` (Radiance `2.10.0`). Dry preflight passes, but live startup exits non-zero or times out on `/health`.
*   **When:** `WaitHealth` detects container failure (with `--auto-rollback`) or the operator runs `radup rollback qwen-cd`.
*   **Then:** `radup` verifies that generation `0003`'s local plugin directory and pinned OCI image digest are present in Podman storage (aborting before stopping `0004` if missing), atomically rewrites the Quadlet unit back to generation `0003`, reloads and restarts the unit, updates `current`, and verifies `/health`.

## Technical Plan (Architecture)

### 1. System Overview and Component Boundaries

`radup` MUST build as a single static `CGO_ENABLED=0` Linux executable (Go `1.24+`, target size `< 15 MiB`) using the Go standard library plus one pure-Go external module: `go.yaml.in/yaml/v3` (pinned at `v3.0.4`, zero indirect dependencies). `radup` runs no background daemon; long-running inference servers and periodic checks run under Linux `systemd`.

```text
                       +-------------------------------------------+
                       |           radup CLI (static Go)           |
                       +-----+------+--------+--------+------+-----+
                             |      |        |        |      |
        +--------------------+      |        |        |      +--------------------+
        v                           v        v        v                           v
+---------------+   +-------------------+ +------+ +------------------+   +---------------+
| internal/kfd  |   | internal/registry | |compat| | internal/store   |   | internal/     |
| /sys/class/kfd|   | embedded curated  | |solver| | short flock +    |   | runtime &     |
| PCI BDF + IDs |   | cores + allowlist | |OCI   | | sha256 hardlinks |   | systemd       |
+---------------+   +-------------------+ |HEAD  | +------------------+   | Podman 4.4+   |
                                          |ETag  |          |             | Quadlets      |
                                          +------+          v             +-------+-------+
                                                  +-------------------+           |
                                                  | internal/preflight|           v
                                                  | hardened GPU-free |   +---------------+
                                                  | rad-info + schemas|   | systemd units |
                                                  +-------------------+   +---------------+
```

### 2. Scope, On-Disk Layout, and Locking

`radup` defaults to **user scope** (no root required) and supports `--system` (automatically selected when `euid == 0` unless overridden by env vars).

| Role | User Scope (default) | System Scope (`--system`) |
| --- | --- | --- |
| Global and profile configs | `$XDG_CONFIG_HOME/radup/` (default `~/.config/radup/`) | `/etc/radup/` |
| Store, generations, cache, lock | `$XDG_DATA_HOME/radup/` (default `~/.local/share/radup/`) | `/var/lib/radup/` |
| Podman Quadlets (`.container`) | `$XDG_CONFIG_HOME/containers/systemd/` | `/etc/containers/systemd/` |
| `systemctl` invocation | `systemctl --user` | `systemctl` |

Path override precedence:

1. `RADUP_CONFIG_DIR`, `RADUP_DATA_DIR`, and `RADUP_QUADLET_DIR` override `--system` and XDG defaults (for isolated testing). When `RADUP_CONFIG_DIR` is set and `RADUP_QUADLET_DIR` is unset, `QuadletDir` defaults to `<RADUP_CONFIG_DIR>/containers/systemd` (and `SystemScope` is `false` unless `--system` is explicitly passed) so tests never write to host `systemd` directories.
2. Read-only commands (`status`, `check --offline`, `doctor`, `logs`, `profile list`, `registry show`) are permitted with `--system` when `euid != 0` if files are readable; mutating commands under `--system` require `euid == 0`.

Directory layout under `<data_root>`:

```text
<data_root>/
  .radup.lock                                  # short-lived flock(2) lock for commits and gc
  cache/
    http/<url-sha256>.json                     # per-URL atomic ETag + cached response payload
    abi_by_tag.json                            # persistent git tag -> RAD_ABI_VERSION cache
    stock_plugins_by_digest.json               # Core image digest -> relative <cat>/<file>.so list
  store/
    .tmp/<pid>-<rand>/                         # unlocked staging/preflight dir (gc ignores mtime < 1h)
    sha256/<archive-sha256>/                   # immutable extracted OOT payload (mode 0755/0644)
      plugin-manifest.json
      kernels/*.so
      architectures/*.so
      quantizers/*.so
  profiles/
    <name>/
      current -> generations/0004              # post-commit metadata pointer
      generations/
        0003/
          generation.json                      # Core image@sha256, ABI, OOT digests, timestamp
          plugins/                             # hardlinked from store/sha256/* (copy fallback cross-FS)
            kernels/*.so
            architectures/*.so
            quantizers/*.so
        0004/ ...
```

#### Hardlinked Generations, Permissions, and Coherent SELinux Model

Bind-mounting `<data_root>/profiles/<name>/generations/<NNNN>/plugins:/plugins:ro` exposes regular `.so` files to Podman with zero symlink escapes. Because plugin `.so` files are hardlinked from `store/sha256/<digest>/`, multiple generations and profiles share the same underlying disk blocks on the same filesystem while keeping `generation.json` separate per generation.

Permission and SELinux rules (applied end to end without contradictions):

1. Store extraction MUST `chmod 0755` every directory and `.so` file and `0644` every metadata file (never leaving Go `os.MkdirTemp`'s default `0700` mode).
2. Quadlets MUST NEVER emit `:Z` (which relabels shared host inodes to a private MCS category and breaks concurrent profiles) and MUST NEVER emit `:z` on user-owned paths outside `<data_root>` (such as `/etc/radiance/*.yaml`, which fails with `EPERM` in rootless mode and mutates `/etc` labels in `--system` mode).
3. **Runtime GPU Quadlets on SELinux-enforcing hosts (`/sys/fs/selinux/enforce == 1`):** Emit `--security-opt label=disable` in `PodmanArgs` (runtime GPU containers already require `--ipc=host`, `Network=host`, `seccomp=unconfined`, and `/dev/kfd`). This allows confined-free read access to `/dev/kfd`, `/dev/dri/renderD*`, user model mounts (`/mnt/models:/models:ro`), `/etc/radiance/*.yaml`, and shared hardlinked `generations/<NNNN>/plugins` without relabeling host directories.
4. **GPU-free dry preflight containers on SELinux-enforcing hosts:** Keep SELinux confinement active (`label=disable` is NOT passed) and mount the temporary preflight staging directory (which contains copied or staging-only files under `store/.tmp/preflight-.../plugins/`, never hardlinked from `store/sha256/` when SELinux is enforcing) with `:ro,z` so untrusted `.so` code runs confined without touching `store/sha256/` xattrs. On non-SELinux hosts, preflight mounts plain `:ro`.

#### Short-Lived Locking (`flock`) and Staging-Before-Commit

All slow network and container operations (`podman pull`, archive downloads, stock-plugin discovery, dry preflight, `/health` polling) run **unlocked** into unique staging directories (`store/.tmp/<pid>-<rand>/`) and atomic temp files (`cache/*.tmp.<pid>`).

`radup` acquires `<data_root>/.radup.lock` (10-second timeout, reporting lock path and timeout on contention) ONLY for fast local metadata commits:

1. Moving verified archive extracts into `store/sha256/<digest>/`.
2. Committing a **preflight-verified** generation into `profiles/<name>/generations/<NNNN>/` (with `generation.json`), atomically replacing `<quadlet_dir>/radup-<profile>.container`, and updating `current`. Failed preflights delete their `store/.tmp/` staging dir and never leave broken entries in `generations/`.
3. Running `radup gc` (which ignores `store/.tmp/` entries younger than 1 hour).

### 3. Configuration and Persisted Schemas

User-owned configuration lives at `<config_root>/config.yaml` and `<config_root>/profiles/<name>.yaml`, parsed with `go.yaml.in/yaml/v3`. Radiance serving settings stay in the user's own `radiance.yaml`, which is bind-mounted directly (`:ro`) so user edits take effect on the next `radup up` or restart without snapshotting drift.

#### Global Configuration (`<config_root>/config.yaml`)

```yaml
# Minimum free GiB required on both <data_root> and Podman GraphRoot before pulls.
min_free_gib: 20
```

#### Profile Configuration (`<config_root>/profiles/<name>.yaml`)

Profile names MUST match `^[a-z0-9][a-z0-9-]{0,31}$`. Every field interpolated into Quadlet INI units (`name`, `radiance_config`, `mounts[]`, `gpus[].pci_bdf`) MUST be rejected during validation if it contains `\n`, `\r`, or ASCII control characters (`< 0x20`). `radiance_config` MUST NOT contain `:` (which breaks Podman `Volume=host:container:ro` syntax), and user `mounts[]` MUST NOT target reserved container paths (`/plugins`, `/config/radiance.yaml`) or specify `:Z`/`:z` relabeling suffixes on paths outside `<data_root>`.

```yaml
name: qwen-cd
enabled: true
port: 8081
share_gpu: false                     # profile-level opt-in to share GPU unique_id across profiles
gpus:
  - unique_id: "1394057094794696598"
    pci_bdf: "0000:03:00.0"
  - unique_id: "14451850440379702960"
    pci_bdf: "0000:04:00.0"
core:
  flavor: stock                      # stock | pp2xtp2
  track: latest                      # latest | 2.9.0 (exact release version)
plugins:
  - name: radiance-ktq
    channel: stable                  # stable | prerelease
    trust: verified                  # verified | unverified | local
    # source: "https://..." or "/path/to/plugin-manifest.json" (for unverified/local)
radiance_config: /etc/radiance/qwen4.yaml
mounts:
  - /mnt/models:/models:ro
keep_generations: 3
health:
  url: http://127.0.0.1:8081/health
  timeout_seconds: 300               # 300s default; configurable up to TimeoutStartSec=1800
  auto_rollback: false
```

#### Starter `radiance.yaml` Template and Validation Keys

When `radup init --model <host-path>` runs without `--config`, `radup` writes a starter `<config_root>/radiance-<profile>.yaml`, bind-mounts `filepath.Dir(hostPath):/models:ro`, and populates `server.kernels` with installed OOT kernel stems (delta kernels `libr4d_*` prepended ahead of `libr4d`, followed by `libavx`, `ktqi` if present, and `spechub`):

```yaml
server:
  host: 127.0.0.1
  port: 8080
  kernels: "libr4d_qwen4_prefill,libr4d,libavx,ktqi,spechub"

models:
  default:
    model: /models/qwen4.rad
    tp: 1
```

During dry preflight, `radup` parses `radiance.yaml` with `go.yaml.in/yaml/v3` and checks exact YAML keys `server.port` (integer; warns if absent while `profile.port != 8080`, errors if present and `!= profile.port` or mismatched with `health.url`) and `server.kernels` (comma-separated string of plugin stems without `.so`).

#### Plugin Manifest Contract (`plugin-manifest.json`, `schema_version: 1`)

This contract reuses the live `schema_version: 1` schema produced by `tools/generate_plugin_manifest.py` in `codeberg.org/keptn42/radiance-ktq`, adding only two optional fields (`channel` at top level, default `"stable"`; `core_image` per asset, omitted when empty). Every OOT forge release attaches a release asset named `plugin-manifest.json`. `provides` lists stem names without `.so` suffixes; `download_url` is optional (when omitted, `radup` resolves the asset URL by matching `filename` against the forge release's `browser_download_url`).

```json
{
  "schema_version": 1,
  "name": "radiance-ktq",
  "version": "ktq-2.9.0-r0.6.7",
  "channel": "stable",
  "repository": "https://codeberg.org/keptn42/radiance-ktq",
  "license": "Apache-2.0",
  "radiance_version": "2.9.0",
  "radiance_abi": 50,
  "assets": [
    {
      "filename": "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "size_bytes": 18432000,
      "os": "linux",
      "arch": "x86_64",
      "gpu_targets": ["gfx1201"],
      "requires_core": "stock",
      "provides": {
        "kernels": ["ktqi", "libr4d_qwen4_prefill"],
        "architectures": ["qwen4_ktq"],
        "quantizers": ["ktqquant"]
      }
    }
  ]
}
```

#### Generation Metadata (`generation.json`) and `--json` Output Schemas

`generation.json` persists exact immutable state for rollback, drift detection, and GC:

```json
{
  "generation": 4,
  "created_at": "2026-12-11T19:00:00Z",
  "health_verified": true,
  "previous_active_generation": 3,
  "core": {
    "flavor": "stock",
    "image_repo": "docker.io/stilldeadcode/radiance",
    "tag": "2.9.0",
    "digest": "sha256:abcdef...",
    "repo_digests": ["docker.io/stilldeadcode/radiance@sha256:abcdef..."],
    "radiance_abi": 50
  },
  "plugins": [
    {
      "name": "radiance-ktq",
      "version": "ktq-2.9.0-r0.6.7",
      "channel": "stable",
      "trust": "verified",
      "archive_sha256": "01234567...",
      "gpu_targets": ["gfx1201"],
      "provides": {
        "kernels": ["ktqi", "libr4d_qwen4_prefill"],
        "architectures": ["qwen4_ktq"],
        "quantizers": ["ktqquant"]
      }
    }
  ]
}
```

Structured `--json` command schemas:

*   `radup check --json`: JSON array of `ProfileCheckResult`:
    `{ "profile": string, "verdict": "OK_CURRENT|OK_UPGRADE|OK_OOT_PATCH|WAIT_OOT|REVOKED|ERROR", "badge": "[OK]|[WAIT]|[REVOKED]|[ERR]", "current_core": {"tag", "digest", "abi"}, "target_core": {"tag", "digest", "abi"}, "plugins": [{"name", "status", "current_version", "target_version", "reason"}], "next_step": string }`.
*   `radup profile list --json`: JSON array of `ProfileConfig`.
*   `radup status --json`: JSON array of `{ "profile", "enabled", "active_generation", "quadlet_generation", "core_tag", "core_digest", "port", "gpus", "unit_active_state", "unit_sub_state", "health_ok" }`.
*   `radup doctor --json`: `{ "ok": bool, "checks": [{"name", "status": "pass|warn|fail", "detail", "remediation"}] }`.
*   `radup version --json`: `{ "version", "commit", "go_version", "registry_serial" }`.

### 4. Kernel Sysfs GPU Discovery (`internal/kfd`)

On Linux, `radup` discovers AMD GPUs without host ROCm userspace binaries by reading `/sys/class/kfd/kfd/topology/nodes/*/properties`:

1. If `/sys/class/kfd/kfd/topology/nodes` is absent, return `ErrNoKFD` (`radup doctor` reports that `amdkfd` is unavailable).
2. Skip CPU nodes (`simd_count == 0`).
3. Decode decimal `gfx_target_version` `V`: `major = V / 10000`, `minor = (V / 100) % 100`, `stepping = V % 100`, formatting `fmt.Sprintf("gfx%d%x%x", major, minor, stepping)` (verified on a 4x RDNA 4 Linux host: `120001` -> `gfx1201`).
4. Decode `domain` (16-bit PCI domain) and `location_id` (`bus = (loc>>8)&0xff`, `dev = (loc>>3)&0x1f`, `fn = loc&0x7`) into canonical PCI BDF `fmt.Sprintf("%04x:%02x:%02x.%x", domain, bus, dev, fn)` corresponding to `/dev/dri/by-path/pci-<BDF>-render`. Record `drm_render_minor`, `unique_id` (falling back to PCI BDF if `unique_id == 0`), and `simd_count`.
5. Detect integrated GPUs (`IsIntegrated = true`) by parsing `<node>/mem_banks/*/properties` for `heap_type` (`1` = `FB_PUBLIC`, `2` = `FB_PRIVATE`) and `size_in_bytes`: sum `size_in_bytes` across banks with `heap_type` in `{1, 2}` and mark `IsIntegrated = true` when dedicated VRAM total is `0` (with fallback `simd_count <= 32` when `mem_banks/` is absent in synthetic test fixtures). `radup init` filters out `IsIntegrated == true` GPUs only when picking default GPUs automatically.
6. Sort discovered `[]GPU` deterministically by `(Domain, LocationID, UniqueID)`.
7. Before `profile add`, `up`, or `upgrade`, `ValidateFleet` checks all `enabled: true` profiles for non-overlapping `port` and `unique_id` (unless both profiles set `share_gpu: true`). `radup doctor` and `radup up` also probe local TCP bind availability on `profile.port` to catch collisions with unmanaged services or the other `systemd` scope.

### 5. Embedded Curated Registry and Asset Security (`internal/registry`)

In v1, `radup` embeds its curated repository allowlist directly in the binary (`internal/registry/embedded.json`, updated with `radup` releases), keeping v1 free of network key-rotation infrastructure and expiry cliffs:

```json
{
  "schema_version": 1,
  "serial": 1,
  "published_at": "2026-12-11T19:00:00Z",
  "cores": {
    "stock": {
      "image_repo": "docker.io/stilldeadcode/radiance",
      "git_forge": "codeberg.org",
      "git_repo": "StillDeadcode/radiance",
      "abi_file": "abi/rad_abi.h",
      "channel": "stable"
    },
    "pp2xtp2": {
      "image_repo": "docker.io/hugypufy/radiance",
      "tag_prefix": "pp2xtp2",
      "channel": "prerelease"
    }
  },
  "plugins": {
    "radiance-ktq": {
      "status": "active",
      "forge": "codeberg.org",
      "repo": "keptn42/radiance-ktq",
      "allowed_hosts": ["codeberg.org"],
      "channels": ["stable", "prerelease"],
      "reason": "",
      "affected_versions": []
    }
  }
}
```

#### Asset Download and Revocation Rules

*   **Three visible trust tiers:** `verified` (present in `embedded.json` with `status: active`), `unverified` (added via `--allow-unverified <https-manifest-url>`, taking a direct HTTPS `plugin-manifest.json` URL and badged `[UNVERIFIED]`; its `allowed_hosts` is restricted strictly to the host of the supplied HTTPS URL plus GitHub download redirect hosts if `github.com`, and omitted `download_url` resolves relative to the manifest URL's directory on that host), and `local` (added via `--local <manifest-path>`, reading a local `plugin-manifest.json` from disk and badged `[LOCAL]`; `asset.filename` MUST be a plain basename with no `/` or `..` resolved strictly inside `filepath.Dir(source)`, still undergoing SHA-256 and safe tar extraction checks).
*   **Strict download host and redirect policy:** Every remote URL (`plugin-manifest.json`, `download_url`, `browser_download_url`) MUST use `https://` and match `allowed_hosts` (for GitHub repositories, `allowed_hosts` permits `github.com`, `api.github.com`, `raw.githubusercontent.com`, `objects.githubusercontent.com`, and `release-assets.githubusercontent.com`). A custom `http.Client.CheckRedirect` validates every redirect hop against `allowed_hosts`, enforces HTTPS, and strips `Authorization` headers on cross-host redirects. Local `os.Open` is forbidden for remote-resolved releases.
*   **Archive verification:** Every archive is streamed through SHA-256 verification before tar extraction. Only `.tar.gz` archives are accepted; extraction rejects `..`, absolute paths, backslashes, symlinks, hardlinks, device/FIFO nodes, and decompressed totals `> 512 MiB`.
*   **Deprecated vs. revoked:** `status: deprecated` emits a warning naming `reason` while permitting upgrades. `status: revoked` (matching `affected_versions` via `"*"` or exact version string) badges the plugin `[REVOKED]`, blocks automatic upgrades, preserves active generations on disk, and prints `radup profile remove-plugin <profile> <plugin> && radup upgrade <profile>`.

### 6. Rate-Limit-Aware Compatibility Solver (`internal/compat`)

`radup check` is a pure metadata solver that evaluates each profile without pulling container layers or executing containers:

1. **Load embedded registry.**
2. **Resolve target Core release:**
   *   For `flavor: stock`: query paginated forge releases (`limit=10&page=N` on Forgejo/Codeberg; `per_page=10&page=N` on GitHub). When `core.track == "latest"`, select the newest non-draft, non-prerelease forge release; when `core.track` is an exact version (e.g., `"2.9.0"`), query that release tag directly. Normalize tags explicitly because upstream `StillDeadcode/radiance` git tags carry a leading `v` (`v2.9.0`) while Docker Hub OCI tags omit it (`2.9.0`): add a leading `v` for git raw URLs and strip any leading `v` for OCI manifest tags. Verify OCI tag existence and top-level `Docker-Content-Digest` via pull-quota-exempt OCI Registry V2 `HEAD /v2/<repo>/manifests/<ociTag>` (on registries such as Docker Hub that exempt `HEAD` from pull quotas). Fetch raw `abi/rad_abi.h` from the immutable git tag (`https://<host>/<owner>/<repo>/raw/tag/<gitTag>/<abi_file>` on Forgejo; `https://raw.githubusercontent.com/<owner>/<repo>/refs/tags/<gitTag>/<abi_file>` on GitHub), parse `#define\s+RAD_ABI_VERSION\s+(\d+)`, and cache persistently by tag in `cache/abi_by_tag.json`.
   *   For `flavor: pp2xtp2`: ignore `core.track` and read candidate `core_image` and `radiance_abi` from matching OOT `plugin-manifest.json` assets (`requires_core == "pp2xtp2"`). Enforce that every candidate `core_image` repository matches `registry.cores.pp2xtp2.image_repo` (`docker.io/hugypufy/radiance`) and that its tag begins with `registry.cores.pp2xtp2.tag_prefix` (`pp2xtp2`); return `ERROR` if zero profile plugins declare `core_image` or if multiple plugins disagree on `core_image`. Verify the tag's `Docker-Content-Digest` via OCI V2 `HEAD`.
   *   Docker Hub OCI normalization maps bare `owner/repo` to `registry-1.docker.io/owner/repo` (and single-segment names to `library/<name>`) and sends `Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json`. `radup check` stores ONLY the single top-level `Docker-Content-Digest` from `HEAD` (zero `GET` pull quota); `podman image inspect` records `RepoDigests` after `podman pull` during `stage`/`upgrade`.
3. **Resolve every OOT plugin in the profile:**
   *   For `trust: verified`, query paginated `/releases` (`ETag`-cached), fetch each release's `plugin-manifest.json` asset, and filter by `(channel, target_ABI, requires_core == flavor)`. For `trust: unverified`, fetch the configured `source` HTTPS URL directly as `plugin-manifest.json`. For `trust: local`, read `source` directly from disk.
   *   Normalize host CPU architecture (`amd64 <-> x86_64`, `arm64 <-> aarch64`) and score matching assets against the profile's own resolved `detected_gfx_targets` (derived from `profile.gpus` matched against discovered `kfd.GPU` entries): exact target (`gfx1201`, score 3) > family generic (`gfx12-generic`, score 2; supporting 3-char targets like `gfx942` -> `gfx9-generic` and hex steppings like `gfx90a`/`gfx120a`) > `host` (score 1). For heterogeneous multi-GPU profiles, an asset is eligible only if it covers every unique target in `detected_gfx_targets`, scored by the minimum match score across those targets.
4. **Offline mode (`radup check --offline`):** Skip all remote forge and OCI network requests; evaluate only embedded-registry revocations (`REVOKED`), local profile-vs-generation configuration drift (`OK_OOT_PATCH`), and `trust: local` plugins, returning `OK_CURRENT` if no local drift or revocation exists.
5. **Detect profile configuration drift:** Compare desired `profile.core.flavor` and desired `profile.plugins[]` (names and channels) against active `generation.json`. If a plugin was added, removed (such as clearing a `[REVOKED]` plugin in CUJ 4), or changed channel while Core is unchanged, yield `OK_OOT_PATCH`.
6. **Compute profile verdict using strict precedence:** `REVOKED > ERROR > WAIT_OOT > OK_UPGRADE > OK_OOT_PATCH > OK_CURRENT`.

All HTTP requests use per-URL atomic `ETag` caching (`cache/http/<url-sha256>.json`), `User-Agent: radup/<ver>`, optional tokens from `CODEBERG_TOKEN`/`GITHUB_TOKEN` or mode-`0600` files at `<config_root>/tokens/{codeberg,github}`, and `429`/`403` `Retry-After` backoff (max 3 retries, 60-second cap).

### 7. Podman Quadlets, Hardened Dry Preflight, and Atomic Switching

#### Deterministic Podman Quadlet (`<quadlet_dir>/radup-<profile>.container`)

Requires Podman `>= 4.4` (verified by `radup doctor`). Each Quadlet binds the **immutable** generation plugin directory directly alongside the pinned OCI digest, eliminating symlink-vs-unit split-brain.

**GPU isolation rule:** Resolve each GPU's `/dev/dri/by-path/pci-<BDF>-render` symlink (verified against KFD `unique_id` and `drm_render_minor`) and map it explicitly to `/dev/dri/renderD<minor>` inside the container (`AddDevice=/dev/dri/by-path/pci-<BDF>-render:/dev/dri/renderD<minor>`). Because ROCm (`libhsakmt`) drops KFD nodes whose `/dev/dri/renderD<minor>` device is absent inside the container and re-indexes container-visible GPUs starting at `0`, `radup` sets container-local `ROCR_VISIBLE_DEVICES=0,1` (`0..N-1` for `N` assigned GPUs, never raw host indices). Note that if a host reboot changes `drm_render_minor` numbering, `radup up` detects the drift by matching `unique_id` against live `/sys/class/kfd` and atomically re-renders the Quadlet before starting the service.

**Rootless `RLIMIT_MEMLOCK` rule:** In user scope (rootless Podman), inspect BOTH the CLI process hard limit (via Go stdlib `syscall.Getrlimit` with Linux ABI constant `rlimitMemlock = 8`) AND the `systemd --user` manager's hard memlock limit (`systemctl --user show --property=DefaultLimitMEMLOCK` / `/proc/<systemd-user-pid>/limits`), because `systemd --user` ignores `/etc/security/limits.d/`. Compute `effectiveMax = min(cliHard, systemdUserHard)`: emit `--ulimit memlock=-1:-1` only when `effectiveMax` is unlimited; otherwise cap `--ulimit memlock=<effectiveMax>:<effectiveMax>` (or omit when `0`) and emit a warning in `radup doctor` directing the user to set `DefaultLimitMEMLOCK=infinity` in `/etc/systemd/user.conf.d/memlock.conf` (or `LimitMEMLOCK=infinity` in a `user@.service` drop-in). In `--system` scope, emit `--ulimit memlock=-1:-1`.

**Quadlet activation rule:** Podman Quadlets (`.container` files) are translated into generated `.service` units by `podman-system-generator` during `systemctl [--user] daemon-reload`; `systemd` rejects `systemctl enable` and `systemctl disable` on generated units. Enablement is controlled strictly by file presence + `[Install]` (`enabled: false` profiles MUST NOT have a `.container` file on disk).

```ini
[Unit]
Description=Radiance profile qwen-cd (managed by radup)
After=network-online.target
StartLimitIntervalSec=300
StartLimitBurst=3

[Container]
Image=docker.io/stilldeadcode/radiance@sha256:<pinned-digest>
ContainerName=radup-qwen-cd
Network=host
AddDevice=/dev/kfd
AddDevice=/dev/dri/by-path/pci-0000:03:00.0-render:/dev/dri/renderD130
AddDevice=/dev/dri/by-path/pci-0000:04:00.0-render:/dev/dri/renderD131
Volume=/var/lib/radup/profiles/qwen-cd/generations/0004/plugins:/plugins:ro
Volume=/etc/radiance/qwen4.yaml:/config/radiance.yaml:ro
Volume=/mnt/models:/models:ro
Environment=RADIANCE_HOME=/plugins:/opt/radiance/share/radiance
Environment=ROCR_VISIBLE_DEVICES=0,1
Environment=HSA_ENABLE_IPC_MODE_LEGACY=1
# User scope uses --group-add keep-groups and host-checked memlock; --system uses numeric video/render GIDs.
# SELinux-enforcing hosts add --security-opt label=disable for runtime GPU containers.
PodmanArgs=--ipc=host --ulimit memlock=-1:-1 --security-opt seccomp=unconfined --group-add <video-gid> --group-add <render-gid>
Exec=/opt/radiance/bin/radiance --config /config/radiance.yaml

[Service]
Restart=on-failure
RestartSec=15
TimeoutStartSec=1800

[Install]
# default.target in user scope; multi-user.target in --system scope
WantedBy=multi-user.target
```

#### Upgrade and Hardened GPU-Free Dry Preflight Pipeline (`radup stage` / `radup upgrade`)

1. **Unlocked disk check, pull, and stock-plugin discovery:** Verify `>= min_free_gib` free space on BOTH `<data_root>` and Podman `GraphRoot` (`podman info --format '{{.Store.GraphRoot}}'`, walking up to the nearest existing accessible parent directory on `ENOENT`/`EACCES`). Pull Core image by `@sha256:...` digest, inspect local `RepoDigests` via `podman image inspect`, and discover stock plugins in `/opt/radiance/share/radiance/{kernels,architectures,quantizers}` unlocked via hardened POSIX `/bin/sh` container (`podman run --rm --network none --read-only --cap-drop=ALL --security-opt no-new-privileges --pids-limit 64 --memory 512m --entrypoint /bin/sh <digest> -c 'find /opt/radiance/share/radiance -maxdepth 2 -name "*.so"'`, cached by digest in `cache/stock_plugins_by_digest.json`). Download + SHA-256 verify all OOT `.tar.gz` archives into `store/.tmp/<pid>-<rand>/`.
2. **Unlocked preflight staging and collision check:** Check that zero OOT `.so` filenames collide with discovered stock plugins across `kernels/`, `architectures/`, and `quantizers/` or with another installed OOT plugin. Stage the merged OOT plugin tree into `store/.tmp/preflight-<profile>-<pid>/plugins/` (regular copies when SELinux is enforcing so `:ro,z` never touches `store/sha256/`).
3. **Unlocked hardened GPU-free dry preflight (verified on Linux with `stilldeadcode/radiance:2.9.0` + `ktq-2.9.0-r0.6.7`, zero `/dev/kfd` mounts, 60-second Go context timeout per step):**
   All preflight containers run with `--rm --network none --read-only --cap-drop=ALL --security-opt no-new-privileges --pids-limit 64 --memory 2g` (plus `:ro,z` on the temporary staging mount on SELinux-enforcing hosts).
   *   **`rad-info --plugins`:** Run `--entrypoint /opt/radiance/bin/rad-info <digest> --plugins --home /plugins:/opt/radiance/share/radiance`. Capture combined `stdout + stderr`, verify exit 0, confirm every stem listed in every installed OOT's `provides` loaded from `/plugins/<category>/<stem>.so`, and reject any ABI or load error lines.
   *   **`rad-schemas`:** Build an explicit argument list in Go consisting of all dynamically discovered stock kernel `.so` files in `/opt/radiance/share/radiance/kernels/` (for example `libr4d.so`, `libgeneric.so`, `libavx.so`, `glm.so`, `spechub.so` in Radiance `2.9.0`; excluding any non-reference `ktqi.so` if ever shipped upstream, never hardcoding `libref.so`, and never passing an unexpanded shell glob) plus all OOT `.so` files under the staging `plugins/kernels/`. If fewer than 2 kernel `.so` files exist (for example host-only packages), skip cross-plugin schema comparison; otherwise invoke `--entrypoint /opt/radiance/bin/rad-schemas` with that explicit list and assert exit 0 and `0 disagree` in combined output.
   *   **`radiance.yaml` check:** Parse `profile.radiance_config` with `go.yaml.in/yaml/v3`, verify valid YAML, cross-check `server.port` against `profile.port` and `health.url` (warning if `server.port` is omitted while `profile.port != 8080`), warn naming each installed OOT kernel stem absent from `server.kernels`, and warn if a delta kernel (`libr4d_*`) appears after `libr4d` in `server.kernels`.
   *   If any preflight check fails, delete `store/.tmp/preflight-<profile>-<pid>/` and abort with exit code `1` (zero broken generations written).
4. **Short-locked idempotent store and generation commit:** Acquire `.radup.lock`, commit verified archive extracts into `store/sha256/<digest>/` (`chmod 0755`/`0644`, writing the verified downloaded `plugin-manifest.json` alongside extracted files). If an existing generation already matches the exact target `(core.digest, sorted plugin archive_sha256 list)`, reuse that generation idempotently; otherwise materialize `profiles/<name>/generations/<NNNN>/plugins/` by hardlinking from `store/sha256/*` (copy fallback cross-FS) and write `generation.json` (`health_verified: false`, `previous_active_generation: <prevActiveGen>`). Delete the temporary preflight dir. For `stage`, stop and release `.radup.lock`.
5. **Atomic unit switch (`upgrade` only):** Record `prevGen` (active generation prior to switch). While holding `.radup.lock`, render `radup-<profile>.container` bound to `generations/<NNNN>/plugins` and `@sha256:<digest>`, commit via atomic rename (`<unit>.tmp.<pid>` -> `<unit>`), update `current` symlink, and release `.radup.lock`.
   *   Unless `--no-restart` is set, run `systemctl [--user] daemon-reload` and `systemctl [--user] restart radup-<profile>.service`.
   *   Run `WaitHealth`: poll `GET <health.url>` (2-second interval, 5-second per-request timeout, expecting HTTP 200) up to `health.timeout_seconds`. On every tick, inspect `systemctl [--user] show -p ActiveState,SubState,NRestarts,ExecMainStatus radup-<profile>.service` and fail fast if `ActiveState == "failed"`, `SubState == "auto-restart"`, or `NRestarts > 0` with non-zero `ExecMainStatus`. On HTTP 200 success, mark `health_verified: true` in `generation.json`. If startup fails and `auto_rollback: true` (or `--auto-rollback`), immediately run offline `rollback` explicitly to `prevGen`.
6. **Offline `rollback`:** When `[gen]` is omitted, select `previous_active_generation` from the active `generation.json` (falling back to the highest generation strictly less than active with `health_verified: true`, skipping unactivated staged or previously failed generations). Verify that the target generation's local `plugins/` directory and pinned digest (`podman image exists`) are present locally before touching the running unit. Atomically rewrite the Quadlet unit back to the target generation, update `current`, run `daemon-reload` + `restart`, and run `WaitHealth`.

### 8. CLI Command Surface and Exit Codes

Global flags accepted before any subcommand: `--system` (use system scope `/etc/radup`, `/var/lib/radup`, `/etc/containers/systemd`).

All profile-scoped commands default to `default` when exactly one profile exists; otherwise they require `[profile]` or `--all`.

| Command | Flags / Arguments | Purpose |
| --- | --- | --- |
| `radup init` | `[--profile name] [--plugin name]... [--model path] [--config path] [--port N] [--gpus idx,...] [--flavor stock\|pp2xtp2] [--dry-run] [--non-interactive]` | Detect GPUs via `/sys/class/kfd`, verify Podman `>= 4.4`, create profile YAML, generate starter `radiance.yaml` if `--model` is given without `--config`, stage generation `0001`, run dry preflight, set `current -> generations/0001`, and render `radup-<profile>.container` (`--dry-run` validates without mutating units or pulling). In interactive mode (TTY without `--non-interactive`), prompt for missing GPU indices, port, and `--model`/`--config` with detected defaults; under `--non-interactive` or non-TTY, use detected discrete GPUs + port `8080` and exit `2` if neither `--model` nor `--config` is provided. |
| `radup profile add` | `<name> [--port N] [--gpus idx,...] [--flavor stock\|pp2xtp2] [--config path] [--disabled]` | Create a named profile after `ValidateFleet` port/GPU checks (writes profile YAML only; does not write a `.container` file when `--disabled`). |
| `radup profile list` | `[--json]` | List all configured profiles with ports, GPUs, flavor, and enabled state. |
| `radup profile edit` | `<name>` | Open `<config_root>/profiles/<name>.yaml` in `$EDITOR` (default `vi`) and validate on save. |
| `radup profile remove` | `<name> [--purge]` | Stop `radup-<profile>.service` (ignoring inactive/not-found), delete `.container` Quadlet, run `systemctl [--user] daemon-reload`, and remove profile config (and generations if `--purge`). |
| `radup profile add-plugin` | `<profile> <name> [--channel stable\|prerelease] [--allow-unverified url] [--local path]` | Add an OOT plugin entry to a profile. |
| `radup profile remove-plugin` | `<profile> <name>` | Remove an OOT plugin entry from a profile (used with `radup upgrade` to clear `[REVOKED]` plugins). |
| `radup check` | `[profile \| --all] [--include-disabled] [--json] [--offline]` | Evaluate Core + OOT compatibility and config drift without pulling layers (`--all` skips `enabled: false` profiles unless `--include-disabled` is passed); emit readiness table or JSON. |
| `radup stage` | `[profile \| --all]` | Pull pinned Core digest + OOTs, run dry preflight, and idempotently commit generation `N+1` without switching units. |
| `radup upgrade` | `[profile] [--no-restart] [--auto-rollback]` | Run idempotent `stage`, atomically switch Quadlet unit, reload/restart, and run `WaitHealth`. |
| `radup rollback` | `[profile] [gen]` | Offline rollback to `previous_active_generation` (or highest prior `health_verified` generation) or explicit generation number (`3` or `0003`). |
| `radup up` | `[profile]` | Reject `enabled: false` profiles or profiles with zero committed generations (instructing `radup upgrade <profile>`); validate fleet collisions and live KFD `(unique_id, pci_bdf, drm_render_minor)`, atomically render or re-render `.container` if missing or drifted, run `systemctl [--user] daemon-reload` + `start`, and run `WaitHealth`. |
| `radup down` | `[profile]` | Stop `radup-<profile>.service`. |
| `radup status` | `[profile \| --all] [--json]` | Show active container/unit generation, Core digest, GPUs, port, `systemd` state, and `/health`. |
| `radup logs` | `[profile] [-f] [--lines N]` | Stream logs via `journalctl [--user] -u radup-<profile>.service` (default `--lines 100`). |
| `radup doctor` | `[--profile name] [--json]` | Verify `/sys/class/kfd`, `unique_id` match, `video`/`render` GIDs, `RLIMIT_MEMLOCK`, `linger` (user scope), Podman `>= 4.4`, SELinux mode, disk space, store permissions, TCP port availability, and `radiance.yaml`. |
| `radup gc` | `[--dry-run]` | Refcount-safe pruning of unreferenced `store/sha256/*` entries, excess generations beyond `keep_generations`, and `store/.tmp/*` older than 1 hour. Protects the union of running container generation (via `podman inspect`), on-disk Quadlet generation, `current`, `enabled: false` profile roots, and newest `keep_generations`. Never deletes Podman images. |
| `radup registry show` | `[--json]` | Display the embedded curated Core flavors and OOT plugin allowlist. |
| `radup version` | `[--json]` | Print `radup` version, git commit, Go version, and embedded registry serial. |

#### Exit Codes

| Code | Meaning |
| ---: | --- |
| `0` | Success; for `check`, all evaluated profiles are `OK_CURRENT`. |
| `1` | Runtime, I/O, preflight, healthcheck, or lock error. |
| `2` | CLI usage, flag, or configuration validation error. |
| `10` | `check`: at least one profile is `OK_UPGRADE` or `OK_OOT_PATCH` (ready to upgrade). |
| `11` | `check`: upstream Core update detected, at least one profile is `WAIT_OOT` (and none `REVOKED`). |
| `12` | `check`: at least one installed plugin is `REVOKED` or compatibility check failed. |
| `130` / `143` | Terminated by `SIGINT` (130) or `SIGTERM` (143). |

For multi-profile `radup check --all`, exit code precedence is `12 > 11 > 10 > 0`.

#### Scheduled Checks via `systemd` Timer (Documentation Example)

Operators who want periodic checks deploy the documented 2-file `systemd` template (`docs/examples/radup-check.service` + `radup-check.timer`) running `radup check --all --json` every 6 hours with `RandomizedDelaySec=15m` and `SuccessExitStatus=0 10 11` (so exit codes `10` and `11` do not mark the unit failed).

## Non-Functional Requirements

*   **Security & Supply Chain:**
    *   Every downloaded OOT archive MUST match its manifest SHA-256 before extraction; tar extraction MUST reject traversal, absolute paths, backslashes, links, special files, and payloads `> 512 MiB`.
    *   Every remote URL and redirect hop MUST use `https://` and match `allowed_hosts`, stripping `Authorization` on cross-host redirects and forbidding local `os.Open`.
    *   Forge tokens MUST be read only from environment variables or mode-`0600` token files and MUST never appear in logs, config files, or Quadlet units.
    *   Dry preflight containers MUST run without GPU devices, with `--network none --read-only --cap-drop=ALL --security-opt no-new-privileges --pids-limit 64 --memory 2g` and a 60-second execution timeout.
*   **Performance & Quota Economics:**
    *   `radup check` MUST complete in under 3 seconds on warm `ETag` caches, consume zero Docker Hub pull quota (`HEAD` manifests only), and download `< 100 KB` of metadata per check cycle.
    *   `radup` MUST build as a single static Linux executable (`CGO_ENABLED=0`, target size `< 15 MiB`).
*   **Reliability & Distro Compatibility:**
    *   Metadata commits, unit swaps, and `gc` MUST hold `.radup.lock` via `flock(2)` and use atomic rename swaps.
    *   Target Linux distributions (Ubuntu 24.04 LTS, Debian 13, Fedora 41/42, Arch Linux) MUST pass `tests/distro_smoke.sh` (including `quadlet -dryrun` + `systemd-analyze verify`) in disposable environments before marking v1 stable.
    *   Active generation directories MUST NEVER be modified or deleted in place while referenced by a running container or Quadlet unit.

## Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **Unsigned OOT binaries / OCI images in v1:** Embedded registry verifies repository identity and revocation, while `.tar.gz` archives and OCI digests rely on HTTPS + `allowed_hosts` + manifest SHA-256. | A compromised upstream forge or Docker Hub account could publish a malicious OOT archive or Core image under a trusted repo. | Enforce `allowed_hosts` + `CheckRedirect` validation, `pp2xtp2` `core_image` repo/prefix allowlisting, SHA-256 verification, safe tar extraction, stock-plugin overwrite rejection, and hardened confined dry preflight in v1. Add signed `plugin-manifest.json` (`minisign`/`cosign`) and Post-Quantum hybrid registry signing in Tier 2. |
| **SELinux relabeling breaking multi-profile hardlinks or `/etc` configs:** Using `:Z` on shared store inodes revokes read access from concurrent profiles; `:z` on `/etc` fails in rootless mode. | Running inference server crashes or fails to start on Fedora 41/42. | Use `--security-opt label=disable` on runtime GPU Quadlets on SELinux-enforcing hosts, keep confined SELinux + `:ro,z` strictly on temporary dry-preflight staging copies, and test multi-profile startup on Fedora in `distro_smoke.sh`. |
| **PCI slot move or DRM minor shift across reboots:** Moving a GPU to another PCIe slot changes `/dev/dri/by-path/`, and kernel/BIOS changes can shift host `drm_render_minor` relative to static `:/dev/dri/renderD<minor>` container targets. | Quadlet fails to open or mismatches the GPU render node after reboot. | Store `unique_id` and `pci_bdf` in profile YAML; `radup doctor` reports mismatches and `radup up` automatically verifies live KFD `(unique_id, pci_bdf, drm_render_minor)` against the existing Quadlet and atomically re-renders it on drift. |
| **Rootless `RLIMIT_MEMLOCK` failure on fresh distros:** Unprivileged users cannot raise `RLIMIT_MEMLOCK` above the kernel or `systemd --user` hard limit, and `systemd --user` ignores `/etc/security/limits.d/`. | Fresh-install container fails immediately with `EPERM` on `--ulimit memlock=-1:-1`. | Inspect both CLI `syscall.Getrlimit` (`rlimitMemlock = 8`) and `systemd --user` `DefaultLimitMEMLOCK`, cap `--ulimit memlock` to `min(cliHard, systemdUserHard)`, and report `/etc/systemd/user.conf.d/memlock.conf` remediation in `radup doctor`. |
| **Cross-scope or unmanaged port/GPU collisions:** User-scope `radup` cannot inspect root-owned `--system` configs or manual containers. | Port bind failure or GPU contention at startup. | `radup doctor` and `radup up` probe local TCP listen availability on `profile.port` and warn when both user and system scopes exist on the same host. |
| **Cold HDD model loading exceeding `/health` timeout:** Large quantized models can take several minutes to load from HDD. | False `--auto-rollback` on a healthy upgrade. | Default `health.timeout_seconds: 300` (configurable up to `TimeoutStartSec=1800`) and fail fast only when `systemctl show` reports `failed`, `auto-restart`, or non-zero exit. |
| **External image pruning breaking offline rollback:** User runs `podman image prune` externally, removing generation `N`'s pinned digest. | Rollback stops working service and cannot start old digest offline. | `radup rollback` checks `podman image exists <digest>` before touching the active unit and aborts with a clear message if missing. |

## Open Questions

*   **Disposable distro rootless matrix:** Which exact Podman versions and default `memlock` / `linger` / SELinux settings across Ubuntu 24.04 LTS, Debian 13, Fedora 41/42, and Arch Linux require extra `radup doctor` guidance during Phase 5 verification?

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Hosting the Curated OOT Allowlist Inside `StillDeadcode/radiance`

*   **Pros:** Single upstream source of truth for both Radiance Core and approved OOT repositories.
*   **Cons:** Couples `radup` releases to upstream repository governance and implies security triage responsibility for third-party binary `.so` releases on the Core maintainer.
*   **Reason for Rejection:** Hosting curation inside `codeberg.org/keptn42/radup` keeps release and revocation control decoupled from upstream Core governance.

### Alternative B: Keeping Both `tools/rad-pm/` and `tools/radup/` Inside `radiance-ktq`

*   **Pros:** Avoids creating a second repository up front.
*   **Cons:** Duplicates manifest, forge, and store Go packages across two CLIs, confuses users with two overlapping tools, and couples a multi-vendor Go lifecycle tool to C++/HIP plugin release cycles.
*   **Reason for Rejection:** Retiring `tools/rad-pm/` after v1 cutover and hosting `radup` in `codeberg.org/keptn42/radup` keeps one Go tool and clean repository boundaries.

### Alternative C: Bare-Metal OCI Binary Extraction on Fresh Linux Hosts

*   **Pros:** Runs `radiance` binaries without Podman.
*   **Cons:** Extracting `/opt/radiance` onto arbitrary Linux distributions breaks whenever host glibc, ROCm userspace, or media libraries diverge from the container base image.
*   **Reason for Rejection:** Container-first management via Podman Quadlets eliminates host userspace drift.

### Alternative D: Hand-Rolled Zero-Dependency YAML Subset Parser

*   **Pros:** Zero external Go modules in `go.mod`.
*   **Cons:** Rejects valid YAML 1.2 features (comments, flow sequences, anchors, quoted strings) inside user-owned `radiance.yaml` files during dry preflight.
*   **Reason for Rejection:** Adding one pure-Go module (`go.yaml.in/yaml/v3`, zero indirect dependencies) supports full YAML 1.2 while staying well under the 15 MiB static binary limit.

### Alternative E: Remote Signed Registry PKI (`circl` + `radup-sign`) in v1

*   **Pros:** Allows out-of-band registry updates and Post-Quantum signatures on `registry.json` from day one.
*   **Cons:** Adds a second signing binary, key-rotation ceremony, and expiry handling solely to sign a 1-plugin URL list while `.tar.gz` archives and OCI images remain unsigned; a short hard expiry creates a global outage cliff.
*   **Reason for Rejection:** Embedding the curated registry in v1 matches the v1 threat model with zero key-ceremony overhead. Remote signed registry sync (hybrid `Ed25519 + ML-DSA-65`) and signed `plugin-manifest.json` artifacts belong together in Tier 2.

### Alternative F: Snapshotting `radiance.yaml` Into Immutable Plugin Generations

*   **Pros:** Rolls back `radiance.yaml` alongside plugin binaries.
*   **Cons:** Silently ignores direct user edits to `radiance.yaml` on restart unless a second `apply`/`sync` workflow is added, contradicting user ownership.
*   **Reason for Rejection:** Direct read-only bind-mounting of `radiance_config` keeps user edits immediate and scopes generation immutability strictly to `(Core digest + OOT plugins)`.

### Alternative G: Built-In Watch/Webhook/Prefetch Daemon Engine in v1

*   **Pros:** Single binary handles state deduplication, webhook formatting, and background prefetching.
*   **Cons:** Adds root `--notify-cmd` privilege risks, webhook secret management, and unsolicited disk/quota usage before core lifecycle workflows stabilize.
*   **Reason for Rejection:** `radup check --json` + exit codes + a documented `systemd` timer cover scheduled monitoring cleanly in v1; opt-in prefetch and notification helpers move to Tier 2.

### Alternative H: Supporting Podman, Docker, `host-sdk`, and `flavor: custom` Simultaneously in v1

*   **Pros:** Covers Docker-only, host-compiled, and custom dev-image setups in the initial release.
*   **Cons:** Multiplies unit templates, runtime adapters, preflight paths, and couples the pure HTTP compatibility solver to container inspection before the core architecture is proven.
*   **Reason for Rejection:** Shipping Podman Quadlets with curated `stock` and `pp2xtp2` flavors in v1 proves the generation, preflight, and rollback model first; Docker `.service`, `host-sdk`, and `flavor: custom` follow as isolated Tier 2 additions.

--------------------------------------------------------------------------------

## Future Improvements (Tier 2+)

*   **Docker `.service` runtime adapter:** Add `internal/runtime/docker.go` and `internal/systemd/service.go` rendering equivalent `docker run` units for Docker-only hosts.
*   **Host-compiled SDK overlay mode (`mode: host-sdk`):** Add `sdk_root` config support, local `RAD_ABI_VERSION` detection (`/opt/radiance/include/radiance/rad_abi.h`), and host-binary dry preflight for source-built Radiance installs.
*   **Custom Core image flavor (`flavor: custom`):** Support local or custom OCI Core images with container-inspected ABI detection.
*   **Remote Post-Quantum signed registry and signed manifests:** Add `registry_url` refresh with hybrid `Ed25519 + ML-DSA-65` (`circl`) signatures plus per-release `plugin-manifest.json` signatures (`minisign`/`cosign`) as third-party OOT repositories onboard.
*   **Watch state deduplication, opt-in disk-guarded prefetch, and notification sinks:** Add `radup watch` with `cache/watch-state.json`, opt-in `stage` prefetch, and externalized webhook secret files.
*   **Upstream OCI ABI label adoption:** Propose an optional `org.opencontainers.image.radiance.abi` OCI image label upstream once `StillDeadcode/radiance` agrees on metadata conventions.
*   **Multi-node fleet sync:** Optional SSH inventory mode to run `radup check` and `radup stage` across multiple Linux hosts.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Implement v1 in **five sequential phases** across two repositories (`codeberg.org/keptn42/radiance-ktq` and `codeberg.org/keptn42/radup`). Every file created or modified is enumerated explicitly below. All unit test fixtures (sysfs trees, malicious tarballs, mock HTTP/OCI responses) are generated programmatically inside the unit test files using `t.TempDir()`.

### Phase 1: `radiance-ktq` Manifest Schema Extensions

**Repository:** `codeberg.org/keptn42/radiance-ktq`

1. **`tools/generate_plugin_manifest.py`, `tools/package_release.sh`, and `tools/tests/test_plugin_manifest.py` (Modify):**
   *   Add optional `--channel` (`stable|prerelease`, default `"stable"`, serialized at top-level `channel`) and `--core-image` (optional per-asset string serialized as `core_image`, omitted when empty) to `tools/generate_plugin_manifest.py`; update its module docstring to reference `radup`.
   *   Validate `requires_core` against `^[a-z0-9][a-z0-9_-]{0,31}$` (preserving `"stock"` default and supporting `"pp2xtp2"`), treat omitted `channel` in existing legacy manifests as `"stable"` during `--merge-into` (rejecting mismatched channels), validate present `channel` in `{"stable", "prerelease"}` and present `core_image` as non-empty without whitespace/control characters, and keep `validate_manifest()` backward-compatible with legacy manifests omitting `channel` or `core_image`.
   *   Update `tools/package_release.sh` to parse optional leading or trailing flags (`--channel <val>`, `--requires-core <val>`, `--core-image <val>`) while preserving the existing 4 positional arguments (`<radiance-home-overlay> <version> <arch-tag> <out-dir>`) used by `tools/release_oot.sh`, `tools/auto_release_gate.sh`, and `tools/tests/test_release_tools.py`, and forward them to `generate_plugin_manifest.py`.
   *   Extend `tools/tests/test_plugin_manifest.py` with tests covering `--channel`, `--requires-core`, `--core-image`, `--merge-into` channel-mismatch rejection, `package_release.sh` flag parsing, and legacy manifest compatibility.

**Phase 1 Checkpoint:**
*   `python3 -B -m unittest discover -s tools/tests -p "test_*.py"`
*   `python3 -B tools/validate_ci_configs.py`
*   `python3 -B tools/bump_radiance_version.py --check`
*   `python3 -B tools/lint_repo.py --privacy`

---

### Phase 2: `radup` Core Module, Paths, KFD Sysfs Discovery, YAML Config, and Embedded Registry

**Repository:** `codeberg.org/keptn42/radup`

2. **`go.mod` and `go.sum` (Create):**
   *   Declare `module codeberg.org/keptn42/radup` (`go 1.24`) with one external dependency: `go.yaml.in/yaml/v3 v3.0.4` (checksums locked in `go.sum`) alongside the Go standard library, so `CGO_ENABLED=0 go build` produces a single static Linux binary.
3. **`internal/paths/paths.go` and `internal/paths/paths_test.go` (Create):**
   *   Implement `Resolve(systemFlag bool, euid int, env map[string]string) (Layout, error)` returning `ConfigDir`, `ProfileConfigsDir` (`<ConfigDir>/profiles`), `DataDir`, `ProfileDataDir` (`<DataDir>/profiles`), `QuadletDir`, `LockFile`, `CacheDir`, `HTTPCacheDir` (`<CacheDir>/http`), `StoreDir`, `StoreTmpDir`, `TokensDir`, and `SystemScope bool`.
   *   Honor precedence: `RADUP_CONFIG_DIR`/`RADUP_DATA_DIR`/`RADUP_QUADLET_DIR` > `--system` (or `euid == 0`) > `XDG_CONFIG_HOME`/`XDG_DATA_HOME` > `~/.config/radup` and `~/.local/share/radup`. When `RADUP_CONFIG_DIR` is set and `RADUP_QUADLET_DIR` is unset, derive `QuadletDir = filepath.Join(ConfigDir, "containers", "systemd")` and `SystemScope = systemFlag`.
4. **`internal/kfd/kfd.go` and `internal/kfd/kfd_test.go` (Create):**
   *   Implement `Discover(sysfsRoot string) ([]GPU, error)` reading `<sysfsRoot>/class/kfd/kfd/topology/nodes/*/properties`, skipping `simd_count == 0`, decoding `gfx_target_version` (`gfx%d%x%x`), decoding PCI BDF (`domain` + `location_id` -> `/dev/dri/by-path/pci-<BDF>-render`), detecting `IsIntegrated` by summing `size_in_bytes` across `mem_banks/*/properties` where `heap_type` is `1` or `2` (`total == 0` -> `IsIntegrated = true`, fallback `simd_count <= 32` when `mem_banks/` is absent), sorting deterministically by `(Domain, LocationID, UniqueID)`, and returning `ErrNoKFD` if sysfs is absent.
5. **`internal/config/config.go` and `internal/config/config_test.go` (Create):**
   *   Define `GlobalConfig`, `ProfileConfig`, `GPURef`, `CoreSpec`, `PluginRef`, and `HealthSpec` with `go.yaml.in/yaml/v3` tags.
   *   Implement `LoadGlobal`, `SaveGlobal`, `LoadProfile`, `SaveProfile`, `ListProfiles`, `WriteStarterRadianceYAML(path, containerModelPath string, port int, tp int, ootKernels []string) error` (emitting the Section 3 starter template with delta kernels `libr4d_*` before `libr4d`), and `ValidateFleet(profiles []ProfileConfig, gpus []kfd.GPU) []ValidationError` validating profile name regex `^[a-z0-9][a-z0-9-]{0,31}$`, control-char/newline rejection on Quadlet-interpolated strings, `:` rejection in `radiance_config`, reserved mount (`/plugins`, `/config/radiance.yaml`) and `:Z`/`:z` suffix rejection on user `mounts[]`, `keep_generations >= 1`, `core.flavor` (`stock|pp2xtp2`), port uniqueness across `enabled: true` profiles, and GPU `unique_id` uniqueness (unless `share_gpu: true`).
6. **`internal/registry/embedded.json`, `internal/registry/registry.go`, and `internal/registry/registry_test.go` (Create):**
   *   Embed `embedded.json` via `//go:embed embedded.json` declaring `cores` (`stock`, `pp2xtp2`) and `plugins` (`radiance-ktq`, with `status`, `forge`, `repo`, `allowed_hosts`, `channels`, `reason`, `affected_versions`).
   *   Implement `LoadEmbedded() (*Registry, error)` and lookup helpers for Core flavors, active/deprecated/revoked plugin status, and `unverified` host derivation.

**Phase 2 Checkpoint:**
*   `go vet ./...`
*   `go test -race -count=1 ./internal/paths ./internal/kfd ./internal/config ./internal/registry` (note: `-race` requires `CGO_ENABLED=1` and a host C compiler `gcc`/`clang`).

---

### Phase 3: Manifest Selection, Rate-Limit-Aware Forge & OCI Clients, and Compatibility Solver

**Repository:** `codeberg.org/keptn42/radup`

7. **`internal/manifest/manifest.go` and `internal/manifest/manifest_test.go` (Create; ported and extended from `tools/rad-pm/internal/manifest`):**
   *   Port and extend live `schema_version=1` parsing (`PluginManifest`: `name`, `version`, `channel`, `repository`, `license`, `radiance_version`, `radiance_abi`, `assets`; `Asset`: `filename`, `sha256`, `size_bytes`, `os`, `arch`, `gpu_targets`, `requires_core`, `core_image`, `download_url`, `provides` with stem-only names).
   *   Default omitted `channel` to `"stable"` and `requires_core` to `"stock"`; enforce strict `Validate()` rejecting `.`/`..`/empty entries and unsafe URLs; implement `NormalizeArch` (`amd64 <-> x86_64`, `arm64 <-> aarch64`); fix `gfxFamilyGeneric` to support 3-char targets (`gfx942`) and hex steppings (`gfx90a`/`gfx120a`); and implement `SelectAsset` enforcing `target.ABI > 0`, exact `radiance_abi` match, exact `requires_core` match, and GPU target scoring (`exact > gfxNN-generic > host`; for heterogeneous profiles, require coverage of every target and score by the minimum across targets).
8. **`internal/forge/etag.go`, `internal/forge/forge.go`, `internal/forge/oci.go`, and `internal/forge/forge_test.go` (Create; forge resolution ported and hardened from `tools/rad-pm/internal/forge`):**
   *   `etag.go`: Implement `Cache` storing one atomic JSON file per URL hash under `cache/http/<url-sha256>.json` (`{url, etag, last_modified, cached_at, body_b64}`); send `User-Agent: radup/<ver>`; read optional tokens from `CODEBERG_TOKEN`/`GITHUB_TOKEN` or mode-`0600` files in `TokensDir`; enforce `429`/`403` `Retry-After` backoff (max 3 retries, 60s cap).
   *   `forge.go`: Query paginated Forgejo (`/releases?limit=10&page=N`) and GitHub (`/releases?per_page=10&page=N`) releases; support `core.track` (`latest` skipping drafts/prereleases vs. exact tag); normalize `gitTag` (`v`-prefixed for `StillDeadcode/radiance`) vs. `ociTag` (`v`-stripped); fetch raw `abi/rad_abi.h` via forge-specific raw URL templates (`<host>/<owner>/<repo>/raw/tag/<gitTag>/<path>` vs. `raw.githubusercontent.com/<owner>/<repo>/refs/tags/<gitTag>/<path>`) and parse `#define\s+RAD_ABI_VERSION\s+(\d+)`, caching persistently by tag in `cache/abi_by_tag.json`; support direct HTTPS manifest fetch for `trust: unverified` and local disk reads for `trust: local` (enforcing plain basename `asset.filename` inside `filepath.Dir(source)`); enforce `CheckRedirect` host allowlist (HTTPS-only, permitting GitHub download redirect hosts, stripping `Authorization` on cross-host redirects, forbidding local `os.Open` on remote releases, with localhost test hooks).
   *   `oci.go`: Implement Docker Hub host/library normalization (`registry-1.docker.io`, `library/`), Bearer token auth (`WWW-Authenticate`), and pull-quota-exempt `HEAD /v2/<repo>/manifests/<ociTag>` returning `(exists bool, digest string, err error)` with OCI index + Docker manifest-list `Accept` headers.
9. **`internal/compat/solver.go` and `internal/compat/solver_test.go` (Create):**
   *   Implement `EvaluateProfile(ctx, EvalInput) (ProfileCheckResult, error)` (`EvalInput` bundling `Profile`, `DetectedGfxTargets`, `Registry`, `Forge`, `OCI`, `CurrentGen`, `Offline bool`) resolving `stock` and `pp2xtp2` flavors, supporting `--offline` (embedded revocations + local drift + `trust: local` only), intersecting OOT plugins against profile-scoped `DetectedGfxTargets`, detecting profile plugin-set/channel/flavor drift against `CurrentGen`, handling `deprecated` warnings vs. `revoked` blocks, and applying verdict precedence `REVOKED > ERROR > WAIT_OOT > OK_UPGRADE > OK_OOT_PATCH > OK_CURRENT`.

**Phase 3 Checkpoint:**
*   `go vet ./...`
*   `go test -race -count=1 ./internal/manifest ./internal/forge ./internal/compat`

---

### Phase 4: Store, Podman Runtime, Quadlet Generator, and Hardened Dry Preflight

**Repository:** `codeberg.org/keptn42/radup`

10. **`internal/store/lock.go`, `internal/store/store.go`, `internal/store/gc.go`, and `internal/store/store_test.go` (Create; tar-safety helpers ported from `tools/rad-pm/internal/store`):**
    *   `lock.go`: Implement `Acquire(lockPath string, timeout time.Duration) (*Lock, error)` using `syscall.Flock` with default 10s timeout reporting lock path and timeout on contention.
    *   `store.go`: Implement unlocked `ExtractTarGzToTemp(archivePath, expectedSHA256, tmpDir)` (porting `mapArchivePath` to accept `kernels/`, `architectures/`, `quantizers/` at archive root or inside one optional top-level wrapper directory; rejecting traversal, absolute paths, backslashes, links, special files, `> 512 MiB`; applying `chmod 0755` on dirs/`.so` and `0644` on metadata). Implement unlocked `StagePreflightDir(extractDirs, stockPlugins, stagingDir, selinuxEnforcing)` rejecting stock-plugin overwrites across `kernels/`, `architectures/`, `quantizers/` (matching relative `<category>/<file>.so` entries) and multi-OOT filename collisions (using regular copies when `selinuxEnforcing` is true). Implement locked `CommitStoreEntry` (persisting the verified downloaded `plugin-manifest.json` into `store/sha256/<digest>/plugin-manifest.json` mode `0644`), idempotent `CommitGeneration` (reusing an existing generation when `(core.digest, sorted archive_sha256s)` match; otherwise hardlinking `.so` files from `store/sha256/*` with cross-FS copy fallback and writing `generation.json` with `health_verified` and `previous_active_generation`), `MarkGenerationHealthy`, and `UpdateCurrentSymlink`.
    *   `gc.go`: Protect the union of running container generation (from `Runtime.RunningGeneration`), on-disk Quadlet generation (`systemd.ReadActiveGeneration`), `current`, `enabled: false` profile roots, and newest `keep_generations`; prune only unreferenced `store/sha256/*`, excess generations, and `store/.tmp/*` older than 1 hour. Never delete Podman images.
11. **`internal/runtime/runtime.go`, `internal/runtime/podman.go`, `internal/runtime/disk.go`, and `internal/runtime/runtime_test.go` (Create):**
    *   Define `Runtime` interface (`Name() string`, `Version(ctx) (SemVer, error)`, `GraphRoot(ctx) (string, error)`, `ImageExists(ctx, digest) (bool, error)`, `PullDigest(ctx, ref) (digest string, repoDigests []string, err error)`, `ListStockPlugins(ctx, digest) ([]string, error)` returning relative `<category>/<file>.so` paths, `RunDryExec(ctx, digest, binds, entrypoint, args, timeout) (string, int, error)`, `RunningGeneration(ctx, containerName) (int, error)`).
    *   `podman.go`: Implement Podman adapter using hardened `--rm --network none --read-only --cap-drop=ALL --security-opt no-new-privileges --pids-limit 64` with `--memory 512m` for `ListStockPlugins` (POSIX `/bin/sh` `find` across all 3 plugin dirs, stripped to relative `<category>/<file>.so` and cached by digest in `cache/stock_plugins_by_digest.json`) and `--memory 2g` for `RunDryExec` (`--entrypoint` overrides, 60s timeout); parse `podman inspect` mounts for `RunningGeneration` and `RepoDigests`.
    *   `disk.go`: Implement `CheckFreeGiB(path string, minGiB uint64) error` using `syscall.Statfs` with parent-directory walk on `ENOENT`/`EACCES`.
12. **`internal/systemd/quadlet.go`, `internal/systemd/systemd.go`, and `internal/systemd/systemd_test.go` (Create):**
    *   `quadlet.go`: Render deterministic `radup-<profile>.container` Quadlet bound directly to `generations/<NNNN>/plugins:/plugins:ro`, direct `radiance_config:/config/radiance.yaml:ro`, user `mounts:`, `/dev/kfd`, explicit `AddDevice=/dev/dri/by-path/pci-<BDF>-render:/dev/dri/renderD<minor>`, container-local `ROCR_VISIBLE_DEVICES=0..N-1`, `--group-add keep-groups` + stdlib `syscall.Getrlimit` (`const rlimitMemlock = 8`) intersected with `systemd --user` `DefaultLimitMEMLOCK` (user scope) vs. numeric `video`/`render` GIDs + `--ulimit memlock=-1:-1` (`--system` scope), `--security-opt label=disable` on SELinux-enforcing hosts, `Exec=/opt/radiance/bin/radiance --config /config/radiance.yaml`, `StartLimitBurst=3`, and `WantedBy=default.target` vs. `multi-user.target`. Implement `WriteQuadletAtomic` and `ReadActiveGeneration(unitPath string) (int, error)`.
    *   `systemd.go`: Invoke `systemctl [--user]` (`daemon-reload`, `start`, `stop`, `restart`, `show -p ActiveState,SubState,NRestarts,ExecMainStatus`, and user-scope `show --property=DefaultLimitMEMLOCK`; never call `enable`/`disable` on generated Quadlets), `journalctl [--user] -u radup-<profile>.service`, and `loginctl show-user` (`Linger=yes`).
13. **`internal/preflight/preflight.go` and `internal/preflight/preflight_test.go` (Create):**
    *   Implement `RunDryPreflight(ctx, PreflightInput) (Report, error)` (`PreflightInput` bundling runtime, staging dir, Core digest, relative `StockPlugins`, `ExpectedProvides`, `RadianceYAML`, `ProfilePort`, `HealthURL`, `SELinuxEnforcing`):
        1. Run `rad-info --plugins --home /plugins:/opt/radiance/share/radiance` capturing combined `stdout + stderr`; verify exit 0, confirm every stem in `expectedProvides` loaded from `/plugins/<cat>/<stem>.so`, and reject any ABI/load error lines.
        2. Build explicit argument list from discovered stock kernel `.so` paths (excluding any `ktqi.so`) plus OOT `.so` files in `stagingPluginsDir/kernels/`; skip diff if `< 2` kernel `.so` files exist; otherwise run `rad-schemas` and assert exit 0 and `0 disagree`.
        3. Parse `radiance.yaml` via `go.yaml.in/yaml/v3`, verify valid YAML, cross-check `server.port` against `profilePort` and `healthURL` (warning if absent while `profilePort != 8080`), warn naming each installed OOT kernel stem absent from `server.kernels`, and warn if a delta kernel (`libr4d_*`) appears after `libr4d` in `server.kernels`.
    *   Implement `WaitHealth(ctx, healthURL, timeout, unitStatusFn)` polling HTTP 200 every 2s (5s per-request timeout) while failing fast when `unitStatusFn` reports `ActiveState == "failed"`, `SubState == "auto-restart"`, or `NRestarts > 0` with non-zero `ExecMainStatus`.

**Phase 4 Checkpoint:**
*   `go vet ./...`
*   `go test -race -count=1 ./internal/store ./internal/runtime ./internal/systemd ./internal/preflight`

---

### Phase 5: CLI Wiring, Static Build, Distro Verification, and Legacy `rad-pm` Retirement

**Repository A:** `codeberg.org/keptn42/radup`

14. **`cmd/radup/main.go`, `internal/cli/cli.go`, `internal/cli/cmd_init.go`, `internal/cli/cmd_profile.go`, `internal/cli/cmd_lifecycle.go`, `internal/cli/cmd_ops.go`, and `internal/cli/cli_test.go` (Create):**
    *   `cmd/radup/main.go`: Construct `cli.NewApp()`, bind signal-aware `context.Context` (`SIGINT` -> `130`, `SIGTERM` -> `143`), dispatch `os.Args[1:]`, and exit with defined exit codes (`0`, `1`, `2`, `10`, `11`, `12`).
    *   `internal/cli/cli.go`: Parse global `--system` flag, resolve default profile, route subcommands, and enforce multi-profile `check --all` exit-code precedence (`12 > 11 > 10 > 0`).
    *   `internal/cli/cmd_init.go`: Implement `init` (interactive TTY prompts with defaults + `--non-interactive` + `--dry-run` + starter `radiance.yaml` generation).
    *   `internal/cli/cmd_profile.go`: Implement `profile add|list|edit|remove|add-plugin|remove-plugin`.
    *   `internal/cli/cmd_lifecycle.go`: Implement `check`, `stage`, `upgrade`, `rollback`, `up`, `down`.
    *   `internal/cli/cmd_ops.go`: Implement `status`, `logs`, `doctor` (including `RLIMIT_MEMLOCK` and TCP port bind checks), `gc`, `registry show`, `version`.
    *   `internal/cli/cli_test.go`: Verify CUJ 1-5 end to end against `httptest` mock Forge/OCI servers and mock runtime/systemd adapters.
15. **`tests/integration_preflight_test.go` (Create):**
    *   Add `//go:build integration` test executing real GPU-free dry preflight against `stilldeadcode/radiance:2.9.0` and `ktq-2.9.0-r0.6.7`.
16. **`tests/distro_smoke.sh`, `docs/examples/radup-check.service`, `docs/examples/radup-check.timer`, and `README.md` (Create):**
    *   `tests/distro_smoke.sh`: Run `radup init --dry-run`, `radup doctor`, Quadlet rendering, `/usr/libexec/podman/quadlet -dryrun` (falling back to `/usr/lib/systemd/system-generators/podman-system-generator --dryrun`) followed by `systemd-analyze verify` on the generated `.service` unit, and dry preflight inside disposable Linux containers (Ubuntu 24.04 LTS, Debian 13, Fedora 41/42, Arch Linux).
    *   `docs/examples/radup-check.service` and `docs/examples/radup-check.timer`: Documented 6-hour `systemd` check timer with `Type=oneshot` and `SuccessExitStatus=0 10 11`.
    *   `README.md`: Pure-ASCII operator guide covering fresh install, multi-profile setup, `--system` mode, SELinux and `RLIMIT_MEMLOCK` notes, and `systemd` check timer wiring.

**Repository B:** `codeberg.org/keptn42/radiance-ktq` (executed ONLY after `radup` Phase 5 checkpoints pass)

17. **`tools/rad-pm/` (Remove via `git rm -r tools/rad-pm`):**
    *   Remove the superseded transitional `tools/rad-pm/` directory from `radiance-ktq` so only `codeberg.org/keptn42/radup` exists.

**Phase 5 Checkpoint:**
*   In `keptn42/radup`: `CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /tmp/radup ./cmd/radup`, `ldd /tmp/radup` (`not a dynamic executable`, size `< 15 MiB`), `go vet ./...`, `go test -race -count=1 ./...`.
*   In `keptn42/radiance-ktq`: `python3 -B -m unittest discover -s tools/tests -p "test_*.py"` and `python3 -B tools/lint_repo.py --privacy`.

### Verification Plan

*   **Static Binary Build:**
    *   `CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /tmp/radup ./cmd/radup` (verify `not a dynamic executable`, size `< 15 MiB`).
*   **Unit Tests and Static Analysis (`CGO_ENABLED=1` with `gcc`/`clang` for `-race`):**
    *   `go vet ./...` (0 warnings).
    *   `go test -race -count=1 ./...` covering all packages (`paths`, `kfd`, `config`, `registry`, `manifest`, `forge`, `compat`, `store`, `runtime`, `systemd`, `preflight`, `cli`).
    *   In `radiance-ktq`: `python3 -B -m unittest discover -s tools/tests -p "test_*.py"`, `python3 -B tools/validate_ci_configs.py`, `python3 -B tools/bump_radiance_version.py --check`, and `python3 -B tools/lint_repo.py --privacy`.
*   **Statement Coverage Requirement (`>= 85%`):**
    *   `go test -coverprofile=/tmp/radup.cov ./internal/registry ./internal/store ./internal/compat ./internal/kfd ./internal/forge && go tool cover -func=/tmp/radup.cov` (assert `>= 85%` statement coverage on each listed package).
*   **E2E Dry Preflight Integration Gate:**
    *   `go test -tags=integration -v ./tests -run TestDryPreflightRadiance290` verifying the staging mount, that `rad-info --plugins` loads every OOT plugin declared in `plugin-manifest.json` (14 plugins in `ktq-2.9.0-r0.6.7`), and that `rad-schemas` reports `0 disagree` without `/dev/kfd`.
*   **Disposable Distro Matrix:**
    *   `bash tests/distro_smoke.sh` across Ubuntu 24.04 LTS, Debian 13, Fedora 41/42, and Arch Linux containers verifying Podman `>= 4.4` Quadlet translation (`quadlet -dryrun` + `systemd-analyze verify`), user vs. `--system` scope paths, `RLIMIT_MEMLOCK` / `DefaultLimitMEMLOCK` checks, simulated SELinux flag rendering, and KFD group diagnostics; run live SELinux-enforcing multi-profile verification on a Fedora 41/42 VM or host (since containers share the host kernel's `/sys/fs/selinux/enforce`).
*   **Live RDNA 4 Smoke Gate:**
    *   Run CUJ 1 (`radup init` -> `radup up` -> `/health`), CUJ 3 (`radup check` -> `radup stage` -> `radup upgrade`), CUJ 4 (revoked plugin removal + upgrade), and CUJ 5 (offline `radup rollback`) on a 1-card and 2-card RDNA 4 host, confirming container-local `ROCR_VISIBLE_DEVICES` enumeration on cards 2-3.
