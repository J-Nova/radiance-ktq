// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

// Package store manages the local rad-pm plugin store, lockfile, verified extraction, and atomic active view.
package store

import (
	"archive/tar"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
)

const (
	LockSchemaVersion = 1
	maxExtractBytes   = 512 * 1024 * 1024 // 512 MiB cap against archive bombs
)

var pluginCategories = []string{"kernels", "architectures", "quantizers"}

var stockPluginRelPaths = map[string]bool{
	"kernels/libr4d.so":     true,
	"kernels/libref.so":     true,
	"kernels/libavx.so":     true,
	"kernels/libgeneric.so": true,
	"kernels/libhalo.so":    true,
	"kernels/libr3d.so":     true,
	"kernels/spechub.so":    true,
	"kernels/glm.so":        true,
	"quantizers/libquant.so": true,
}

var allowedDocFiles = map[string]bool{
	"README.md":       true,
	"CHANGELOG.md":    true,
	"CONTRIBUTORS.md": true,
	"LICENSE":         true,
	"NOTICE":          true,
}

// InstalledPlugin records one installed plugin package inside lock.json.
type InstalledPlugin struct {
	Name            string            `json:"name"`
	Version         string            `json:"version"`
	Source          string            `json:"source"`
	Repository      string            `json:"repository,omitempty"`
	RadianceVersion string            `json:"radiance_version"`
	RadianceABI     int               `json:"radiance_abi"`
	AssetFilename   string            `json:"asset_filename"`
	SHA256          string            `json:"sha256"`
	RequiresCore    string            `json:"requires_core"`
	GPUTargets      []string          `json:"gpu_targets"`
	Provides        manifest.Provides `json:"provides"`
	InstalledAt     string            `json:"installed_at"`
}

// Lockfile represents <root>/lock.json.
type Lockfile struct {
	SchemaVersion int                         `json:"schema_version"`
	Plugins       map[string]*InstalledPlugin `json:"plugins"`
}

// Store owns the <root> directory layout:
//
//	<root>/lock.json
//	<root>/store/<name>/<version>/{kernels,architectures,quantizers}/*.so
//	<root>/views/view-<ts>/
//	<root>/active -> views/view-<ts>
type Store struct {
	Root string
}

// DefaultRoot resolves the default plugin store directory.
func DefaultRoot() (string, error) {
	if v := strings.TrimSpace(os.Getenv("RAD_PM_ROOT")); v != "" {
		return filepath.Abs(v)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("cannot determine home directory (pass --root): %w", err)
	}
	return filepath.Join(home, ".local", "share", "radiance", "plugins"), nil
}

// Open constructs a Store handle for root (creating directories lazily on write).
func Open(root string) (*Store, error) {
	if strings.TrimSpace(root) == "" {
		var err error
		root, err = DefaultRoot()
		if err != nil {
			return nil, err
		}
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	return &Store{Root: abs}, nil
}

// ActiveDir returns the stable path to include in RADIANCE_HOME.
func (s *Store) ActiveDir() string {
	return filepath.Join(s.Root, "active")
}

// LockPath returns the path to lock.json.
func (s *Store) LockPath() string {
	return filepath.Join(s.Root, "lock.json")
}

// PackageDir returns <root>/store/<name>/<version>.
func (s *Store) PackageDir(name, version string) string {
	return filepath.Join(s.Root, "store", name, version)
}

// LoadLock reads lock.json or returns an empty Lockfile when none exists yet.
func (s *Store) LoadLock() (*Lockfile, error) {
	raw, err := os.ReadFile(s.LockPath())
	if errors.Is(err, os.ErrNotExist) {
		return &Lockfile{
			SchemaVersion: LockSchemaVersion,
			Plugins:       make(map[string]*InstalledPlugin),
		}, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read lockfile %s: %w", s.LockPath(), err)
	}
	var lf Lockfile
	if err := json.Unmarshal(raw, &lf); err != nil {
		return nil, fmt.Errorf("parse lockfile %s: %w", s.LockPath(), err)
	}
	if lf.Plugins == nil {
		lf.Plugins = make(map[string]*InstalledPlugin)
	}
	if lf.SchemaVersion == 0 {
		lf.SchemaVersion = LockSchemaVersion
	}
	return &lf, nil
}

// SaveLock atomically persists lock.json.
func (s *Store) SaveLock(lf *Lockfile) error {
	if err := os.MkdirAll(s.Root, 0755); err != nil {
		return err
	}
	lf.SchemaVersion = LockSchemaVersion
	raw, err := json.MarshalIndent(lf, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := s.LockPath() + ".tmp"
	if err := os.WriteFile(tmp, raw, 0644); err != nil {
		return err
	}
	return os.Rename(tmp, s.LockPath())
}

// VerifySHA256 computes the SHA-256 digest of filePath and compares it to expectedHex.
func VerifySHA256(filePath, expectedHex string) (string, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	actual := hex.EncodeToString(h.Sum(nil))
	want := strings.ToLower(strings.TrimSpace(expectedHex))
	if actual != want {
		return actual, fmt.Errorf("SHA-256 mismatch: expected %s, got %s", want, actual)
	}
	return actual, nil
}

// InstallTarball verifies archivePath against asset.SHA256, extracts it safely into the store,
// updates lock.json, and atomically switches active/.
func (s *Store) InstallTarball(
	m *manifest.PluginManifest,
	asset *manifest.Asset,
	manifestRaw []byte,
	archivePath string,
	sourceSpec string,
) (*InstalledPlugin, error) {
	if _, err := VerifySHA256(archivePath, asset.SHA256); err != nil {
		return nil, err
	}

	if err := os.MkdirAll(filepath.Join(s.Root, "store", m.Name), 0755); err != nil {
		return nil, err
	}

	// Stage extraction into a temp directory under store/<name>/.staging-* first.
	stageDir, err := os.MkdirTemp(filepath.Join(s.Root, "store", m.Name), ".staging-*")
	if err != nil {
		return nil, err
	}
	cleanupStage := true
	defer func() {
		if cleanupStage {
			_ = os.RemoveAll(stageDir)
		}
	}()

	extracted, err := extractSafeTarGz(archivePath, stageDir)
	if err != nil {
		return nil, err
	}
	if err := verifyProvidesPresent(extracted, asset.Provides); err != nil {
		return nil, err
	}
	if len(manifestRaw) > 0 {
		if err := os.WriteFile(filepath.Join(stageDir, "plugin-manifest.json"), manifestRaw, 0644); err != nil {
			return nil, err
		}
	}

	pkgDir := s.PackageDir(m.Name, m.Version)
	if _, err := os.Stat(pkgDir); err == nil {
		if err := os.RemoveAll(pkgDir); err != nil {
			return nil, fmt.Errorf("replace existing %s: %w", pkgDir, err)
		}
	}
	if err := os.Rename(stageDir, pkgDir); err != nil {
		return nil, fmt.Errorf("commit package to %s: %w", pkgDir, err)
	}
	cleanupStage = false

	lf, err := s.LoadLock()
	if err != nil {
		return nil, err
	}

	var prevVersion string
	if prev, ok := lf.Plugins[m.Name]; ok && prev.Version != m.Version {
		prevVersion = prev.Version
	}

	entry := &InstalledPlugin{
		Name:            m.Name,
		Version:         m.Version,
		Source:          sourceSpec,
		Repository:      m.Repository,
		RadianceVersion: m.RadianceVersion,
		RadianceABI:     m.RadianceABI,
		AssetFilename:   asset.Filename,
		SHA256:          asset.SHA256,
		RequiresCore:    asset.RequiresCore,
		GPUTargets:      append([]string(nil), asset.GPUTargets...),
		Provides:        asset.Provides,
		InstalledAt:     time.Now().UTC().Format(time.RFC3339),
	}
	if entry.RequiresCore == "" {
		entry.RequiresCore = "stock"
	}

	// Clone lock map for pre-commit conflict verification and view build.
	nextLock := &Lockfile{
		SchemaVersion: LockSchemaVersion,
		Plugins:       make(map[string]*InstalledPlugin, len(lf.Plugins)+1),
	}
	for k, v := range lf.Plugins {
		nextLock.Plugins[k] = v
	}
	nextLock.Plugins[m.Name] = entry

	if err := s.rebuildActiveView(nextLock); err != nil {
		// Roll back newly staged directory if this is a brand-new install that conflicted.
		if prevVersion == "" {
			_ = os.RemoveAll(pkgDir)
		}
		return nil, err
	}
	if err := s.SaveLock(nextLock); err != nil {
		return nil, err
	}

	// Clean up superseded version directory once active view and lockfile are committed.
	if prevVersion != "" {
		_ = os.RemoveAll(s.PackageDir(m.Name, prevVersion))
	}

	return entry, nil
}

// Remove uninstalls a package by name, rebuilds active/ atomically, and removes its store files.
func (s *Store) Remove(name string) (*InstalledPlugin, error) {
	lf, err := s.LoadLock()
	if err != nil {
		return nil, err
	}
	existing, ok := lf.Plugins[name]
	if !ok {
		return nil, fmt.Errorf("plugin package %q is not installed", name)
	}
	delete(lf.Plugins, name)
	if err := s.rebuildActiveView(lf); err != nil {
		return nil, err
	}
	if err := s.SaveLock(lf); err != nil {
		return nil, err
	}
	_ = os.RemoveAll(filepath.Join(s.Root, "store", name))
	return existing, nil
}

// List returns installed plugins sorted by package name.
func (s *Store) List() ([]*InstalledPlugin, error) {
	lf, err := s.LoadLock()
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(lf.Plugins))
	for k := range lf.Plugins {
		names = append(names, k)
	}
	sort.Strings(names)
	out := make([]*InstalledPlugin, 0, len(names))
	for _, n := range names {
		out = append(out, lf.Plugins[n])
	}
	return out, nil
}

// CheckIntegrity validates lock.json entries, stored .so files, and active/ symlinks.
func (s *Store) CheckIntegrity() ([]string, error) {
	lf, err := s.LoadLock()
	if err != nil {
		return nil, err
	}
	var issues []string
	names := make([]string, 0, len(lf.Plugins))
	for k := range lf.Plugins {
		names = append(names, k)
	}
	sort.Strings(names)

	expectedActive := make(map[string]string)
	for _, name := range names {
		p := lf.Plugins[name]
		pkgDir := s.PackageDir(p.Name, p.Version)
		if st, err := os.Stat(pkgDir); err != nil || !st.IsDir() {
			issues = append(issues, fmt.Sprintf("missing store directory for %s@%s: %s", p.Name, p.Version, pkgDir))
			continue
		}
		for _, rel := range providesRelPaths(p.Provides) {
			full := filepath.Join(pkgDir, rel)
			if st, err := os.Stat(full); err != nil || st.IsDir() {
				issues = append(issues, fmt.Sprintf("missing plugin file in store for %s@%s: %s", p.Name, p.Version, rel))
			} else {
				expectedActive[rel] = full
			}
		}
	}

	if len(expectedActive) > 0 {
		activeDir := s.ActiveDir()
		if _, err := os.Stat(activeDir); err != nil {
			issues = append(issues, fmt.Sprintf("active view missing or broken: %s", activeDir))
			return issues, nil
		}
		for rel, wantTarget := range expectedActive {
			linkPath := filepath.Join(activeDir, rel)
			resolved, err := filepath.EvalSymlinks(linkPath)
			if err != nil {
				issues = append(issues, fmt.Sprintf("active symlink broken for %s: %v", rel, err))
				continue
			}
			wantResolved, _ := filepath.EvalSymlinks(wantTarget)
			if wantResolved != "" && resolved != wantResolved {
				issues = append(issues, fmt.Sprintf("active symlink %s points to %s (expected %s)", rel, resolved, wantResolved))
			}
		}
	}
	return issues, nil
}

func (s *Store) rebuildActiveView(lf *Lockfile) error {
	viewsRoot := filepath.Join(s.Root, "views")
	if err := os.MkdirAll(viewsRoot, 0755); err != nil {
		return err
	}

	// Deterministic package order for conflict checks.
	names := make([]string, 0, len(lf.Plugins))
	for k := range lf.Plugins {
		names = append(names, k)
	}
	sort.Strings(names)

	viewName := fmt.Sprintf("view-%d-%d", time.Now().UTC().UnixNano(), os.Getpid())
	viewDir := filepath.Join(viewsRoot, viewName)
	for _, cat := range pluginCategories {
		if err := os.MkdirAll(filepath.Join(viewDir, cat), 0755); err != nil {
			_ = os.RemoveAll(viewDir)
			return err
		}
	}

	owners := make(map[string]string) // "<cat>/<file>.so" -> "<pkg>@<ver>"
	for _, name := range names {
		p := lf.Plugins[name]
		pkgDir := s.PackageDir(p.Name, p.Version)
		for _, cat := range pluginCategories {
			catDir := filepath.Join(pkgDir, cat)
			entries, err := os.ReadDir(catDir)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				_ = os.RemoveAll(viewDir)
				return err
			}
			for _, ent := range entries {
				if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".so") {
					continue
				}
				rel := cat + "/" + ent.Name()
				if prevOwner, dup := owners[rel]; dup {
					_ = os.RemoveAll(viewDir)
					return fmt.Errorf(
						"plugin conflict: %s is provided by both %s and %s@%s",
						rel, prevOwner, p.Name, p.Version,
					)
				}
				owners[rel] = fmt.Sprintf("%s@%s", p.Name, p.Version)

				targetRel := filepath.Join("..", "..", "..", "store", p.Name, p.Version, cat, ent.Name())
				linkPath := filepath.Join(viewDir, cat, ent.Name())
				if err := os.Symlink(targetRel, linkPath); err != nil {
					_ = os.RemoveAll(viewDir)
					return err
				}
			}
		}
	}

	// Atomic symlink swap: active.next -> views/<viewName>, then rename onto active.
	nextLink := filepath.Join(s.Root, fmt.Sprintf(".active.next.%d", os.Getpid()))
	_ = os.Remove(nextLink)
	if err := os.Symlink(filepath.Join("views", viewName), nextLink); err != nil {
		_ = os.RemoveAll(viewDir)
		return err
	}
	if err := os.Rename(nextLink, s.ActiveDir()); err != nil {
		_ = os.Remove(nextLink)
		_ = os.RemoveAll(viewDir)
		return err
	}

	// Prune previous view directories.
	if ents, err := os.ReadDir(viewsRoot); err == nil {
		for _, ent := range ents {
			if ent.Name() != viewName && strings.HasPrefix(ent.Name(), "view-") {
				_ = os.RemoveAll(filepath.Join(viewsRoot, ent.Name()))
			}
		}
	}
	return nil
}

func extractSafeTarGz(archivePath, dstDir string) (map[string]bool, error) {
	f, err := os.Open(archivePath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("open gzip stream: %w", err)
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	extracted := make(map[string]bool)
	var totalWritten int64

	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read tar entry: %w", err)
		}

		if err := validateTarEntryPath(hdr.Name); err != nil {
			return nil, err
		}

		switch hdr.Typeflag {
		case tar.TypeDir, tar.TypeXHeader, tar.TypeXGlobalHeader, tar.TypeGNULongName:
			continue
		case tar.TypeSymlink, tar.TypeLink:
			return nil, fmt.Errorf("unsafe link entry in archive: %q", hdr.Name)
		case tar.TypeReg, tar.TypeRegA:
			// Regular file: inspect normalized relative destination.
		default:
			return nil, fmt.Errorf("unsupported tar entry type %d for %q", hdr.Typeflag, hdr.Name)
		}

		relDest, keep, err := mapArchivePath(hdr.Name)
		if err != nil {
			return nil, err
		}
		if !keep {
			continue
		}

		if stockPluginRelPaths[relDest] {
			return nil, fmt.Errorf("archive attempts to install stock Radiance plugin %q", relDest)
		}

		fullDest := filepath.Join(dstDir, filepath.FromSlash(relDest))
		cleanDst := filepath.Clean(dstDir) + string(os.PathSeparator)
		if !strings.HasPrefix(filepath.Clean(fullDest), cleanDst) {
			return nil, fmt.Errorf("path escape detected for %q", hdr.Name)
		}

		if err := os.MkdirAll(filepath.Dir(fullDest), 0755); err != nil {
			return nil, err
		}

		mode := os.FileMode(0644)
		if strings.HasSuffix(relDest, ".so") {
			mode = 0755
		}
		out, err := os.OpenFile(fullDest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
		if err != nil {
			return nil, err
		}
		remaining := maxExtractBytes - totalWritten
		if remaining <= 0 {
			_ = out.Close()
			return nil, fmt.Errorf("archive exceeds maximum extraction limit (%d bytes)", maxExtractBytes)
		}
		n, copyErr := io.Copy(out, io.LimitReader(tr, remaining+1))
		closeErr := out.Close()
		if copyErr != nil {
			return nil, copyErr
		}
		if closeErr != nil {
			return nil, closeErr
		}
		totalWritten += n
		if totalWritten > maxExtractBytes {
			return nil, fmt.Errorf("archive exceeds maximum extraction limit (%d bytes)", maxExtractBytes)
		}
		extracted[relDest] = true
	}

	return extracted, nil
}

func validateTarEntryPath(raw string) error {
	if raw == "" {
		return errors.New("empty tar entry path")
	}
	if strings.HasPrefix(raw, "/") || strings.Contains(raw, "\\") || strings.ContainsRune(raw, '\x00') {
		return fmt.Errorf("unsafe tar path %q", raw)
	}
	for _, part := range strings.Split(raw, "/") {
		if part == ".." {
			return fmt.Errorf("path traversal in tar entry %q", raw)
		}
	}
	return nil
}

// mapArchivePath maps either "<pkg>/<cat>/<file>.so" or "<cat>/<file>.so" to "<cat>/<file>.so".
func mapArchivePath(raw string) (string, bool, error) {
	var parts []string
	for _, p := range strings.Split(raw, "/") {
		if p == "" || p == "." {
			continue
		}
		parts = append(parts, p)
	}
	if len(parts) == 0 {
		return "", false, nil
	}

	// Accept "<cat>/<file>.so" or "<topdir>/<cat>/<file>.so".
	if len(parts) == 2 || len(parts) == 3 {
		cat := parts[len(parts)-2]
		base := parts[len(parts)-1]
		if (cat == "kernels" || cat == "architectures" || cat == "quantizers") && strings.HasSuffix(base, ".so") {
			return cat + "/" + base, true, nil
		}
	}

	// Preserve top-level package docs/license metadata if present.
	if (len(parts) == 1 || len(parts) == 2) && allowedDocFiles[parts[len(parts)-1]] {
		return parts[len(parts)-1], true, nil
	}

	return "", false, nil
}

func providesRelPaths(p manifest.Provides) []string {
	var out []string
	for _, k := range p.Kernels {
		out = append(out, "kernels/"+k+".so")
	}
	for _, a := range p.Architectures {
		out = append(out, "architectures/"+a+".so")
	}
	for _, q := range p.Quantizers {
		out = append(out, "quantizers/"+q+".so")
	}
	sort.Strings(out)
	return out
}

func verifyProvidesPresent(extracted map[string]bool, p manifest.Provides) error {
	for _, rel := range providesRelPaths(p) {
		if !extracted[rel] {
			return fmt.Errorf("archive missing plugin declared by manifest: %s", rel)
		}
	}
	return nil
}
