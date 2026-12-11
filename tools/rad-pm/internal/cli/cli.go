// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

// Package cli implements the rad-pm command-line interface.
package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/env"
	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/forge"
	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/store"
)

// Version is overridden at build time via -ldflags when packaging release binaries.
var Version = "0.1.0-dev"

// App encapsulates I/O streams and injectable dependencies for deterministic tests.
type App struct {
	Stdout io.Writer
	Stderr io.Writer
	Client *forge.Client
}

// NewApp returns an App wired to standard streams and a default forge client.
func NewApp() *App {
	return &App{
		Stdout: os.Stdout,
		Stderr: os.Stderr,
		Client: forge.NewClient(),
	}
}

// Run dispatches a CLI invocation and returns the process exit code.
func (a *App) Run(ctx context.Context, args []string) int {
	if a.Stdout == nil {
		a.Stdout = os.Stdout
	}
	if a.Stderr == nil {
		a.Stderr = os.Stderr
	}
	if a.Client == nil {
		a.Client = forge.NewClient()
	}

	if len(args) == 0 {
		a.printUsage()
		return 2
	}

	switch args[0] {
	case "install":
		return a.runInstall(ctx, args[1:])
	case "list", "ls":
		return a.runList(args[1:])
	case "remove", "rm", "uninstall":
		return a.runRemove(args[1:])
	case "doctor":
		return a.runDoctor(args[1:])
	case "version", "--version", "-V":
		fmt.Fprintf(a.Stdout, "rad-pm %s\n", Version)
		return 0
	case "help", "-h", "--help":
		a.printUsage()
		return 0
	default:
		fmt.Fprintf(a.Stderr, "ERROR: unknown command %q\n\n", args[0])
		a.printUsage()
		return 2
	}
}

func (a *App) printUsage() {
	fmt.Fprint(a.Stdout, `rad-pm -- Radiance out-of-tree plugin manager

Usage:
  rad-pm <command> [options]

Commands:
  install <spec>   Download, verify (SHA-256 + ABI), and activate a plugin release
  list             List installed plugins from lock.json
  remove <name>    Remove an installed plugin package and refresh active/
  doctor           Verify Radiance ABI, GPU target, store integrity, and rad-info
  version          Print rad-pm version

Package spec formats for install:
  codeberg.org/<owner>/<repo>[@<tag>]
  github.com/<owner>/<repo>[@<tag>]
  https://<host>/.../plugin-manifest.json
  /path/to/plugin-manifest.json
`)
}

func (a *App) runInstall(ctx context.Context, args []string) int {
	fs := flag.NewFlagSet("install", flag.ContinueOnError)
	fs.SetOutput(a.Stderr)

	var (
		rootDir           string
		prefixDir         string
		abiOverride       int
		gpuOverride       string
		osOverride        string
		archOverride      string
		coreOverride      string
		allowExperimental bool
		dryRun            bool
		skipVerify        bool
	)
	fs.StringVar(&rootDir, "root", "", "Plugin store directory (default: $RAD_PM_ROOT or ~/.local/share/radiance/plugins)")
	fs.StringVar(&prefixDir, "prefix", "", "Radiance SDK prefix (default: auto-detect)")
	fs.IntVar(&abiOverride, "abi", 0, "Override detected Radiance Plugin ABI version")
	fs.StringVar(&gpuOverride, "gpu-target", "", "Override detected GPU target(s), comma-separated (e.g. gfx1201)")
	fs.StringVar(&osOverride, "os", "", "Override target OS (default: host OS)")
	fs.StringVar(&archOverride, "arch", "", "Override target CPU arch (default: host arch)")
	fs.StringVar(&coreOverride, "core", "stock", "Required Radiance core flavor (default: stock)")
	fs.BoolVar(&allowExperimental, "allow-experimental", false, "Allow assets whose requires_core is not stock")
	fs.BoolVar(&dryRun, "dry-run", false, "Resolve and validate asset without downloading or modifying store")
	fs.BoolVar(&skipVerify, "skip-verify", false, "Skip post-install rad-info --plugins check")

	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(a.Stderr, "ERROR: install requires exactly one package spec")
		return 2
	}
	spec := fs.Arg(0)

	var gpuList []string
	if strings.TrimSpace(gpuOverride) != "" {
		gpuList = strings.Split(gpuOverride, ",")
	}
	info := env.Detect(env.Options{
		Prefix:     prefixDir,
		ABI:        abiOverride,
		GPUTargets: gpuList,
		OS:         osOverride,
		Arch:       archOverride,
	})

	rel, err := a.Client.Resolve(ctx, spec)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: resolve %s: %v\n", spec, err)
		return 1
	}

	asset, err := rel.Manifest.SelectAsset(manifest.Target{
		OS:                info.OS,
		Arch:              info.Arch,
		GPUTargets:        info.GPUTargets,
		ABI:               info.ABI,
		Core:              coreOverride,
		AllowExperimental: allowExperimental,
	})
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: %v\n", err)
		return 1
	}

	dlURL, ok := rel.AssetURLs[asset.Filename]
	if !ok || dlURL == "" {
		fmt.Fprintf(a.Stderr, "ERROR: release does not provide download URL for %s\n", asset.Filename)
		return 1
	}

	st, err := store.Open(rootDir)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: open store: %v\n", err)
		return 1
	}

	if dryRun {
		fmt.Fprintf(a.Stdout, "[dry-run] Package    : %s %s\n", rel.Manifest.Name, rel.Manifest.Version)
		fmt.Fprintf(a.Stdout, "[dry-run] Radiance   : v%s (ABI %d)\n", rel.Manifest.RadianceVersion, rel.Manifest.RadianceABI)
		fmt.Fprintf(a.Stdout, "[dry-run] Asset      : %s\n", asset.Filename)
		fmt.Fprintf(a.Stdout, "[dry-run] Source URL : %s\n", dlURL)
		fmt.Fprintf(a.Stdout, "[dry-run] SHA-256    : %s\n", asset.SHA256)
		fmt.Fprintf(a.Stdout, "[dry-run] Plugins    : %d kernel(s), %d architecture(s), %d quantizer(s)\n",
			len(asset.Provides.Kernels), len(asset.Provides.Architectures), len(asset.Provides.Quantizers))
		fmt.Fprintf(a.Stdout, "[dry-run] Store root : %s\n", st.Root)
		return 0
	}

	tmpDir, err := os.MkdirTemp("", "rad-pm-dl-*")
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: create temp dir: %v\n", err)
		return 1
	}
	defer os.RemoveAll(tmpDir)

	archivePath := filepath.Join(tmpDir, asset.Filename)
	fmt.Fprintf(a.Stdout, "Downloading %s...\n", asset.Filename)
	if err := a.Client.DownloadToFile(ctx, dlURL, archivePath); err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: download %s: %v\n", asset.Filename, err)
		return 1
	}

	entry, err := st.InstallTarball(rel.Manifest, asset, rel.ManifestRaw, archivePath, spec)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: install failed: %v\n", err)
		return 1
	}

	fmt.Fprintf(a.Stdout, "Installed %s %s (Radiance v%s, ABI %d)\n",
		entry.Name, entry.Version, entry.RadianceVersion, entry.RadianceABI)
	fmt.Fprintf(a.Stdout, "  SHA-256 : %s\n", entry.SHA256)
	fmt.Fprintf(a.Stdout, "  Plugins : %d kernel(s), %d architecture(s), %d quantizer(s)\n",
		len(entry.Provides.Kernels), len(entry.Provides.Architectures), len(entry.Provides.Quantizers))
	fmt.Fprintf(a.Stdout, "  Active  : %s\n", st.ActiveDir())

	radHome := env.FormatRadianceHome(st.ActiveDir(), info.StockShareDir)
	if !skipVerify && info.RadInfoPath != "" {
		if err := verifyWithRadInfo(info.RadInfoPath, radHome); err != nil {
			fmt.Fprintf(a.Stderr, "WARNING: rad-info verification failed: %v\n", err)
		} else {
			fmt.Fprintln(a.Stdout, "  Verify  : rad-info --plugins OK")
		}
	}

	fmt.Fprintf(a.Stdout, "\nSet RADIANCE_HOME=%s\n", radHome)
	return 0
}

func (a *App) runList(args []string) int {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	fs.SetOutput(a.Stderr)
	var (
		rootDir string
		asJSON  bool
	)
	fs.StringVar(&rootDir, "root", "", "Plugin store directory")
	fs.BoolVar(&asJSON, "json", false, "Emit machine-readable JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	st, err := store.Open(rootDir)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: open store: %v\n", err)
		return 1
	}
	items, err := st.List()
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: list plugins: %v\n", err)
		return 1
	}

	if asJSON {
		enc := json.NewEncoder(a.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(items); err != nil {
			fmt.Fprintf(a.Stderr, "ERROR: encode json: %v\n", err)
			return 1
		}
		return 0
	}

	if len(items) == 0 {
		fmt.Fprintf(a.Stdout, "No plugins installed in %s\n", st.Root)
		return 0
	}

	fmt.Fprintf(a.Stdout, "%-20s %-20s %-6s %-10s %s\n", "NAME", "VERSION", "ABI", "PLUGINS", "ASSET")
	for _, p := range items {
		fmt.Fprintf(a.Stdout, "%-20s %-20s %-6d %-10d %s\n",
			p.Name, p.Version, p.RadianceABI, p.Provides.Total(), p.AssetFilename)
	}
	return 0
}

func (a *App) runRemove(args []string) int {
	fs := flag.NewFlagSet("remove", flag.ContinueOnError)
	fs.SetOutput(a.Stderr)
	var rootDir string
	fs.StringVar(&rootDir, "root", "", "Plugin store directory")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(a.Stderr, "ERROR: remove requires a plugin package name")
		return 2
	}
	name := fs.Arg(0)

	st, err := store.Open(rootDir)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: open store: %v\n", err)
		return 1
	}
	removed, err := st.Remove(name)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: %v\n", err)
		return 1
	}
	fmt.Fprintf(a.Stdout, "Removed %s %s\n", removed.Name, removed.Version)
	return 0
}

type doctorReport struct {
	OK           bool                   `json:"ok"`
	Environment  env.Info               `json:"environment"`
	StoreRoot    string                 `json:"store_root"`
	ActiveDir    string                 `json:"active_dir"`
	RadianceHome string                 `json:"radiance_home"`
	Installed    int                    `json:"installed"`
	Issues       []string               `json:"issues"`
	RadInfoOK    *bool                  `json:"rad_info_ok,omitempty"`
	RadSchemasOK *bool                  `json:"rad_schemas_ok,omitempty"`
	Plugins      []*store.InstalledPlugin `json:"plugins"`
}

func (a *App) runDoctor(args []string) int {
	fs := flag.NewFlagSet("doctor", flag.ContinueOnError)
	fs.SetOutput(a.Stderr)
	var (
		rootDir     string
		prefixDir   string
		abiOverride int
		gpuOverride string
		asJSON      bool
	)
	fs.StringVar(&rootDir, "root", "", "Plugin store directory")
	fs.StringVar(&prefixDir, "prefix", "", "Radiance SDK prefix")
	fs.IntVar(&abiOverride, "abi", 0, "Override detected Radiance ABI version")
	fs.StringVar(&gpuOverride, "gpu-target", "", "Override detected GPU target(s), comma-separated")
	fs.BoolVar(&asJSON, "json", false, "Emit machine-readable JSON report")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	var gpuList []string
	if strings.TrimSpace(gpuOverride) != "" {
		gpuList = strings.Split(gpuOverride, ",")
	}
	info := env.Detect(env.Options{
		Prefix:     prefixDir,
		ABI:        abiOverride,
		GPUTargets: gpuList,
	})

	st, err := store.Open(rootDir)
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: open store: %v\n", err)
		return 1
	}
	plugins, err := st.List()
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: read lockfile: %v\n", err)
		return 1
	}
	issues, err := st.CheckIntegrity()
	if err != nil {
		fmt.Fprintf(a.Stderr, "ERROR: integrity check: %v\n", err)
		return 1
	}

	// Check ABI alignment between installed plugins and local Radiance.
	if info.ABI > 0 {
		for _, p := range plugins {
			if p.RadianceABI != info.ABI {
				issues = append(issues, fmt.Sprintf(
					"ABI mismatch: installed %s@%s targets ABI %d, local Radiance is ABI %d",
					p.Name, p.Version, p.RadianceABI, info.ABI,
				))
			}
		}
	}

	radHome := env.FormatRadianceHome(st.ActiveDir(), info.StockShareDir)
	var radInfoOK, radSchemasOK *bool
	if info.RadInfoPath != "" && len(plugins) > 0 {
		v := verifyWithRadInfo(info.RadInfoPath, radHome) == nil
		radInfoOK = &v
		if !v {
			issues = append(issues, "rad-info --plugins failed with active overlay")
		}
	}
	if info.RadSchemasBin != "" && len(plugins) > 0 {
		v := verifyWithRadSchemas(info.RadSchemasBin, radHome) == nil
		radSchemasOK = &v
		if !v {
			issues = append(issues, "rad-schemas failed with active overlay")
		}
	}

	rep := doctorReport{
		OK:           len(issues) == 0,
		Environment:  info,
		StoreRoot:    st.Root,
		ActiveDir:    st.ActiveDir(),
		RadianceHome: radHome,
		Installed:    len(plugins),
		Issues:       issues,
		RadInfoOK:    radInfoOK,
		RadSchemasOK: radSchemasOK,
		Plugins:      plugins,
	}

	if asJSON {
		enc := json.NewEncoder(a.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rep)
		if !rep.OK {
			return 1
		}
		return 0
	}

	fmt.Fprintf(a.Stdout, "rad-pm doctor (%s)\n", Version)
	fmt.Fprintf(a.Stdout, "  Host          : %s/%s\n", info.OS, info.Arch)
	fmt.Fprintf(a.Stdout, "  Prefix        : %s\n", emptyDash(info.Prefix))
	if info.ABI > 0 {
		fmt.Fprintf(a.Stdout, "  Radiance ABI  : %d (%s)\n", info.ABI, info.ABISource)
	} else {
		fmt.Fprintln(a.Stdout, "  Radiance ABI  : unknown (pass --prefix or --abi)")
	}
	fmt.Fprintf(a.Stdout, "  GPU targets   : %s (%s)\n", strings.Join(info.GPUTargets, ", "), info.GPUSource)
	fmt.Fprintf(a.Stdout, "  Store root    : %s\n", st.Root)
	fmt.Fprintf(a.Stdout, "  Installed     : %d package(s)\n", len(plugins))
	fmt.Fprintf(a.Stdout, "  RADIANCE_HOME : %s\n", radHome)
	if radInfoOK != nil {
		fmt.Fprintf(a.Stdout, "  rad-info      : %s\n", passFail(*radInfoOK))
	}
	if radSchemasOK != nil {
		fmt.Fprintf(a.Stdout, "  rad-schemas   : %s\n", passFail(*radSchemasOK))
	}
	if len(issues) == 0 {
		fmt.Fprintln(a.Stdout, "Status: OK")
		return 0
	}
	fmt.Fprintf(a.Stdout, "Status: %d issue(s) found\n", len(issues))
	for _, iss := range issues {
		fmt.Fprintf(a.Stdout, "  - %s\n", iss)
	}
	return 1
}

func verifyWithRadInfo(radInfoBin, radHome string) error {
	cmd := exec.Command(radInfoBin, "--plugins", "--home", radHome)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%v: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func verifyWithRadSchemas(radSchemasBin, radHome string) error {
	cmd := exec.Command(radSchemasBin)
	cmd.Env = append(os.Environ(), "RADIANCE_HOME="+radHome)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("%v: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func emptyDash(s string) string {
	if strings.TrimSpace(s) == "" {
		return "(not detected)"
	}
	return s
}

func passFail(ok bool) string {
	if ok {
		return "OK"
	}
	return "FAIL"
}
