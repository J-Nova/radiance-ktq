// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

// Package env detects the local Radiance SDK prefix, Plugin ABI version, OS/arch, and GPU targets.
package env

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

// Info describes the detected local Radiance runtime environment.
type Info struct {
	OS            string   `json:"os"`
	Arch          string   `json:"arch"`
	Prefix        string   `json:"prefix"`
	RadInfoPath   string   `json:"rad_info_path"`
	RadSchemasBin string   `json:"rad_schemas_path"`
	StockShareDir string   `json:"stock_share_dir"`
	ABI           int      `json:"radiance_abi"`
	ABISource     string   `json:"abi_source"`
	GPUTargets    []string `json:"gpu_targets"`
	GPUSource     string   `json:"gpu_source"`
}

// Options overrides auto-detection for cross-installs, Docker builds, or testing.
type Options struct {
	Prefix     string
	ABI        int
	GPUTargets []string
	OS         string
	Arch       string
}

var (
	abiHeaderRe = regexp.MustCompile(`(?m)^\s*#\s*define\s+RAD_ABI_VERSION\s+([0-9]+)[uUlL]*\b`)
	abiCMakeRe  = regexp.MustCompile(`(?m)^\s*set\s*\(\s*RADIANCE_ABI_VERSION\s+([0-9]+)\s*\)`)
	builtForRe  = regexp.MustCompile(`built for\s+([^\n\r]+)`)
	gfxTokenRe  = regexp.MustCompile(`^gfx[0-9a-z-]+$`)
)

// NormalizeArch converts Go GOARCH names into release tarball arch tags.
func NormalizeArch(goarch string) string {
	switch strings.ToLower(strings.TrimSpace(goarch)) {
	case "amd64", "x86_64":
		return "x86_64"
	case "arm64", "aarch64":
		return "aarch64"
	default:
		return strings.ToLower(strings.TrimSpace(goarch))
	}
}

// Detect inspects the local machine and Radiance SDK prefix.
func Detect(opts Options) Info {
	info := Info{
		OS:   runtime.GOOS,
		Arch: NormalizeArch(runtime.GOARCH),
	}
	if strings.TrimSpace(opts.OS) != "" {
		info.OS = strings.ToLower(strings.TrimSpace(opts.OS))
	}
	if strings.TrimSpace(opts.Arch) != "" {
		info.Arch = NormalizeArch(opts.Arch)
	}

	prefix := FindPrefix(opts.Prefix)
	info.Prefix = prefix
	if prefix != "" {
		if p := filepath.Join(prefix, "bin", "rad-info"); isExecutable(p) {
			info.RadInfoPath = p
		}
		if p := filepath.Join(prefix, "bin", "rad-schemas"); isExecutable(p) {
			info.RadSchemasBin = p
		}
		if d := filepath.Join(prefix, "share", "radiance"); isDir(d) {
			info.StockShareDir = d
		}
	}
	if info.RadInfoPath == "" {
		if p, err := exec.LookPath("rad-info"); err == nil {
			info.RadInfoPath = p
		}
	}
	if info.RadSchemasBin == "" {
		if p, err := exec.LookPath("rad-schemas"); err == nil {
			info.RadSchemasBin = p
		}
	}

	if opts.ABI > 0 {
		info.ABI = opts.ABI
		info.ABISource = "flag"
	} else if prefix != "" {
		abi, src := DetectABIFromPrefix(prefix)
		info.ABI = abi
		info.ABISource = src
	}

	if len(opts.GPUTargets) > 0 {
		info.GPUTargets = cleanGPUTargets(opts.GPUTargets)
		info.GPUSource = "flag"
	} else {
		gpus, src := detectGPUTargets(info.RadInfoPath, info.StockShareDir)
		info.GPUTargets = gpus
		info.GPUSource = src
	}

	return info
}

// FindPrefix locates a Radiance installation prefix from explicit flag, env, common paths, or PATH.
func FindPrefix(explicit string) string {
	var cands []string
	if strings.TrimSpace(explicit) != "" {
		cands = append(cands, explicit)
	}
	if v := strings.TrimSpace(os.Getenv("RADIANCE_PREFIX")); v != "" {
		cands = append(cands, v)
	}
	cands = append(cands, "/opt/radiance", "/usr/local")
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		cands = append(cands, filepath.Join(home, ".local"))
	}
	if p, err := exec.LookPath("rad-info"); err == nil {
		if abs, err := filepath.Abs(p); err == nil {
			cands = append(cands, filepath.Dir(filepath.Dir(abs)))
		}
	}

	for _, c := range cands {
		if c == "" {
			continue
		}
		if hasRadiancePrefixMarkers(c) {
			if abs, err := filepath.Abs(c); err == nil {
				return abs
			}
			return c
		}
	}
	if strings.TrimSpace(explicit) != "" {
		return explicit
	}
	return ""
}

func hasRadiancePrefixMarkers(dir string) bool {
	markers := []string{
		filepath.Join(dir, "include", "radiance", "rad_abi.h"),
		filepath.Join(dir, "lib", "cmake", "radiance", "radiance-config.cmake"),
		filepath.Join(dir, "lib64", "cmake", "radiance", "radiance-config.cmake"),
		filepath.Join(dir, "bin", "rad-info"),
		filepath.Join(dir, "share", "radiance"),
	}
	for _, m := range markers {
		if _, err := os.Stat(m); err == nil {
			return true
		}
	}
	return false
}

// DetectABIFromPrefix reads RAD_ABI_VERSION from installed Radiance headers or CMake config.
func DetectABIFromPrefix(prefix string) (int, string) {
	headerPaths := []string{
		filepath.Join(prefix, "include", "radiance", "rad_abi.h"),
		filepath.Join(prefix, "include", "radiance", "abi", "rad_abi.h"),
	}
	for _, p := range headerPaths {
		if data, err := os.ReadFile(p); err == nil {
			if abi, ok := ParseABIHeader(data); ok {
				return abi, p
			}
		}
	}

	cmakePaths := []string{
		filepath.Join(prefix, "lib", "cmake", "radiance", "radiance-config.cmake"),
		filepath.Join(prefix, "lib64", "cmake", "radiance", "radiance-config.cmake"),
		filepath.Join(prefix, "share", "cmake", "radiance", "radiance-config.cmake"),
	}
	for _, p := range cmakePaths {
		if data, err := os.ReadFile(p); err == nil {
			if abi, ok := ParseABICMake(data); ok {
				return abi, p
			}
		}
	}
	return 0, ""
}

// ParseABIHeader extracts RAD_ABI_VERSION from rad_abi.h bytes.
func ParseABIHeader(data []byte) (int, bool) {
	m := abiHeaderRe.FindSubmatch(data)
	if len(m) < 2 {
		return 0, false
	}
	v, err := strconv.Atoi(string(m[1]))
	if err != nil || v <= 0 {
		return 0, false
	}
	return v, true
}

// ParseABICMake extracts RADIANCE_ABI_VERSION from radiance-config.cmake bytes.
func ParseABICMake(data []byte) (int, bool) {
	m := abiCMakeRe.FindSubmatch(data)
	if len(m) < 2 {
		return 0, false
	}
	v, err := strconv.Atoi(string(m[1]))
	if err != nil || v <= 0 {
		return 0, false
	}
	return v, true
}

// ParseRocmAgentEnumerator parses `rocm_agent_enumerator` stdout for gfx* GPU targets.
func ParseRocmAgentEnumerator(out string) []string {
	var targets []string
	for _, line := range strings.Split(out, "\n") {
		tok := strings.ToLower(strings.TrimSpace(line))
		if tok == "" || tok == "gfx000" {
			continue
		}
		if gfxTokenRe.MatchString(tok) {
			targets = append(targets, tok)
		}
	}
	return cleanGPUTargets(targets)
}

// ParseRadInfoPluginsGPUTargets extracts built GPU targets from `rad-info --plugins` output.
func ParseRadInfoPluginsGPUTargets(out string) []string {
	var targets []string
	matches := builtForRe.FindAllStringSubmatch(out, -1)
	for _, m := range matches {
		if len(m) < 2 {
			continue
		}
		fields := strings.FieldsFunc(m[1], func(r rune) bool {
			return r == ',' || r == ' ' || r == '\t' || r == ';'
		})
		for _, f := range fields {
			tok := strings.ToLower(strings.TrimSpace(f))
			if gfxTokenRe.MatchString(tok) {
				targets = append(targets, tok)
			}
		}
	}
	return cleanGPUTargets(targets)
}

func detectGPUTargets(radInfoBin, stockShareDir string) ([]string, string) {
	if rae, err := exec.LookPath("rocm_agent_enumerator"); err == nil {
		var buf bytes.Buffer
		cmd := exec.Command(rae)
		cmd.Stdout = &buf
		if err := cmd.Run(); err == nil {
			if gpus := ParseRocmAgentEnumerator(buf.String()); len(gpus) > 0 {
				return gpus, "rocm_agent_enumerator"
			}
		}
	}

	if radInfoBin != "" {
		args := []string{"--plugins"}
		if stockShareDir != "" {
			args = append(args, "--home", stockShareDir)
		}
		cmd := exec.Command(radInfoBin, args...)
		if out, err := cmd.CombinedOutput(); err == nil {
			if gpus := ParseRadInfoPluginsGPUTargets(string(out)); len(gpus) > 0 {
				return gpus, "rad-info --plugins"
			}
		}
	}

	return []string{"host"}, "fallback"
}

func cleanGPUTargets(in []string) []string {
	var out []string
	seen := make(map[string]struct{}, len(in))
	for _, raw := range in {
		for _, part := range strings.Split(raw, ",") {
			v := strings.ToLower(strings.TrimSpace(part))
			if v == "" {
				continue
			}
			if _, ok := seen[v]; !ok {
				seen[v] = struct{}{}
				out = append(out, v)
			}
		}
	}
	return out
}

func isExecutable(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir() && (st.Mode()&0111 != 0)
}

func isDir(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.IsDir()
}

// FormatRadianceHome returns a recommended RADIANCE_HOME string putting activeDir before stockShareDir.
func FormatRadianceHome(activeDir, stockShareDir string) string {
	if stockShareDir == "" {
		return fmt.Sprintf("%s:/opt/radiance/share/radiance", activeDir)
	}
	return fmt.Sprintf("%s:%s", activeDir, stockShareDir)
}
