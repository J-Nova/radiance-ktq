// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

// Package manifest parses, validates, and selects assets from plugin-manifest.json.
package manifest

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

const SchemaVersion = 1

var sha256Re = regexp.MustCompile(`^[0-9a-f]{64}$`)

// Provides lists plugin shared-library basenames (without .so) grouped by Radiance category.
type Provides struct {
	Kernels       []string `json:"kernels"`
	Architectures []string `json:"architectures"`
	Quantizers    []string `json:"quantizers"`
}

// Total returns the total number of declared plugins across all categories.
func (p Provides) Total() int {
	return len(p.Kernels) + len(p.Architectures) + len(p.Quantizers)
}

// Asset describes one downloadable release archive in plugin-manifest.json.
type Asset struct {
	Filename     string   `json:"filename"`
	OS           string   `json:"os"`
	Arch         string   `json:"arch"`
	GPUTargets   []string `json:"gpu_targets"`
	SizeBytes    int64    `json:"size_bytes,omitempty"`
	SHA256       string   `json:"sha256"`
	RequiresCore string   `json:"requires_core"`
	Provides     Provides `json:"provides"`
	DownloadURL  string   `json:"download_url,omitempty"`
}

// PluginManifest represents a schema_version=1 plugin-manifest.json document.
type PluginManifest struct {
	SchemaVersion   int     `json:"schema_version"`
	Name            string  `json:"name"`
	Version         string  `json:"version"`
	Repository      string  `json:"repository"`
	License         string  `json:"license"`
	RadianceVersion string  `json:"radiance_version"`
	RadianceABI     int     `json:"radiance_abi"`
	Assets          []Asset `json:"assets"`
}

// Target describes the local host, Radiance ABI, and GPU target used to pick an asset.
type Target struct {
	OS                string
	Arch              string
	GPUTargets        []string
	ABI               int
	Core              string
	AllowExperimental bool
}

// Parse unmarshals and validates raw JSON bytes into a PluginManifest.
func Parse(data []byte) (*PluginManifest, error) {
	var m PluginManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse plugin-manifest.json: %w", err)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

// Validate checks schema invariants on the manifest.
func (m *PluginManifest) Validate() error {
	if m == nil {
		return errors.New("manifest is nil")
	}
	if m.SchemaVersion != SchemaVersion {
		return fmt.Errorf("unsupported schema_version %d (expected %d)", m.SchemaVersion, SchemaVersion)
	}
	if strings.TrimSpace(m.Name) == "" {
		return errors.New("manifest missing required field: name")
	}
	if strings.ContainsAny(m.Name, "/\\") || m.Name == "." || m.Name == ".." {
		return fmt.Errorf("invalid package name %q", m.Name)
	}
	if strings.TrimSpace(m.Version) == "" {
		return errors.New("manifest missing required field: version")
	}
	if strings.ContainsAny(m.Version, "/\\") || m.Version == "." || m.Version == ".." {
		return fmt.Errorf("invalid package version %q", m.Version)
	}
	if strings.TrimSpace(m.RadianceVersion) == "" {
		return errors.New("manifest missing required field: radiance_version")
	}
	if m.RadianceABI <= 0 {
		return fmt.Errorf("invalid radiance_abi %d", m.RadianceABI)
	}
	if len(m.Assets) == 0 {
		return errors.New("manifest declares no assets")
	}

	seen := make(map[string]struct{}, len(m.Assets))
	for i, a := range m.Assets {
		if strings.TrimSpace(a.Filename) == "" || strings.ContainsAny(a.Filename, "/\\") {
			return fmt.Errorf("assets[%d]: invalid filename %q", i, a.Filename)
		}
		if _, dup := seen[a.Filename]; dup {
			return fmt.Errorf("assets[%d]: duplicate filename %q", i, a.Filename)
		}
		seen[a.Filename] = struct{}{}
		if strings.TrimSpace(a.OS) == "" || strings.TrimSpace(a.Arch) == "" {
			return fmt.Errorf("assets[%d] (%s): missing os or arch", i, a.Filename)
		}
		if len(a.GPUTargets) == 0 {
			return fmt.Errorf("assets[%d] (%s): gpu_targets must not be empty", i, a.Filename)
		}
		if !sha256Re.MatchString(a.SHA256) {
			return fmt.Errorf("assets[%d] (%s): invalid sha256", i, a.Filename)
		}
		if a.Provides.Total() == 0 {
			return fmt.Errorf("assets[%d] (%s): provides must list at least one plugin", i, a.Filename)
		}
	}
	return nil
}

// SelectAsset chooses the best matching asset for target or returns a clear mismatch error.
func (m *PluginManifest) SelectAsset(target Target) (*Asset, error) {
	if target.ABI > 0 && m.RadianceABI != target.ABI {
		return nil, fmt.Errorf(
			"ABI mismatch: %s %s targets Radiance ABI %d (v%s), but local Radiance is ABI %d",
			m.Name, m.Version, m.RadianceABI, m.RadianceVersion, target.ABI,
		)
	}

	wantCore := strings.TrimSpace(target.Core)
	if wantCore == "" {
		wantCore = "stock"
	}

	wantGPUs := normalizeTargets(target.GPUTargets)
	if len(wantGPUs) == 0 {
		wantGPUs = []string{"host"}
	}

	var best *Asset
	bestScore := -1
	var blockedCore []string

	for i := range m.Assets {
		a := &m.Assets[i]
		if target.OS != "" && !strings.EqualFold(a.OS, target.OS) {
			continue
		}
		if target.Arch != "" && !strings.EqualFold(a.Arch, target.Arch) {
			continue
		}
		assetCore := strings.TrimSpace(a.RequiresCore)
		if assetCore == "" {
			assetCore = "stock"
		}
		if !strings.EqualFold(assetCore, wantCore) && !target.AllowExperimental {
			blockedCore = append(blockedCore, fmt.Sprintf("%s (requires_core=%s)", a.Filename, assetCore))
			continue
		}

		score := gpuMatchScore(a.GPUTargets, wantGPUs)
		if score > bestScore {
			bestScore = score
			best = a
		}
	}

	if best != nil {
		return best, nil
	}
	if len(blockedCore) > 0 {
		return nil, fmt.Errorf(
			"no matching %s core asset for %s/%s (found experimental assets: %s; pass --core or --allow-experimental)",
			wantCore, target.OS, target.Arch, strings.Join(blockedCore, ", "),
		)
	}
	return nil, fmt.Errorf(
		"no asset in %s %s matches os=%s arch=%s gpu=%s",
		m.Name, m.Version, target.OS, target.Arch, strings.Join(wantGPUs, ","),
	)
}

func normalizeTargets(in []string) []string {
	var out []string
	seen := make(map[string]struct{}, len(in))
	for _, s := range in {
		v := strings.ToLower(strings.TrimSpace(s))
		if v == "" {
			continue
		}
		if _, ok := seen[v]; !ok {
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	return out
}

// gpuMatchScore scores how well an asset's gpu_targets match desired targets.
// Higher is better; -1 means incompatible.
func gpuMatchScore(assetTargets, wantTargets []string) int {
	assetSet := make(map[string]int, len(assetTargets))
	for idx, g := range assetTargets {
		v := strings.ToLower(strings.TrimSpace(g))
		if v == "" {
			continue
		}
		if _, exists := assetSet[v]; !exists {
			assetSet[v] = idx
		}
	}

	best := -1
	for _, w := range wantTargets {
		if idx, ok := assetSet[w]; ok {
			// Exact match; prefer earlier entries in asset.GPUTargets.
			score := 1000 - idx
			if w == "host" {
				score = 200 - idx
			}
			if score > best {
				best = score
			}
			continue
		}
		// Match family generic target such as gfx1201 -> gfx12-generic.
		if fam := gfxFamilyGeneric(w); fam != "" {
			if idx, ok := assetSet[fam]; ok {
				score := 500 - idx
				if score > best {
					best = score
				}
			}
		}
	}
	return best
}

func gfxFamilyGeneric(target string) string {
	if !strings.HasPrefix(target, "gfx") {
		return ""
	}
	rest := strings.TrimPrefix(target, "gfx")
	if len(rest) >= 4 && isDigits(rest[:4]) {
		return "gfx" + rest[:2] + "-generic"
	}
	return ""
}

func isDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return len(s) > 0
}
