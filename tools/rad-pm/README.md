# rad-pm

`rad-pm` is a small, zero-dependency Go CLI that installs, verifies, and manages out-of-tree Radiance plugin packages using `plugin-manifest.json`.

## Design Goals

- Keep the Radiance engine core network-free.
- Verify every downloaded archive against SHA-256 before extraction.
- Enforce exact Radiance Plugin ABI and GPU target matching.
- Extract plugins into an isolated versioned store and publish them through an atomic `active/` symlink view for `RADIANCE_HOME`.
- Never overwrite or bundle stock Radiance plugins.

## Build

Requires Go 1.24 or newer (standard library only, no external modules):

```bash
cd tools/rad-pm
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o rad-pm ./cmd/rad-pm
```

## Usage

Install the latest compatible `radiance-ktq` release from Codeberg:

```bash
rad-pm install codeberg.org/keptn42/radiance-ktq
```

Install a pinned tag or a local `plugin-manifest.json` (for example from a local build output):

```bash
rad-pm install codeberg.org/keptn42/radiance-ktq@ktq-2.9.0-r0.6.7
rad-pm install /path/to/release-out/plugin-manifest.json
```

Preview asset selection without downloading or changing disk state:

```bash
rad-pm install --dry-run --abi 50 --gpu-target gfx1201 codeberg.org/keptn42/radiance-ktq
```

List installed packages, verify the store and Radiance ABI, or remove a package:

```bash
rad-pm list
rad-pm doctor
rad-pm remove radiance-ktq
```

Configure Radiance once to read the managed overlay before stock plugins:

```yaml
radiance-home: /home/<user>/.local/share/radiance/plugins/active:/opt/radiance/share/radiance
```

## Testing

```bash
cd tools/rad-pm
go test -v ./...
```
