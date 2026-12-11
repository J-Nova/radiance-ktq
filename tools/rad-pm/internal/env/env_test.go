// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package env

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestParseABIAndGPUTargets(t *testing.T) {
	hdr := []byte("/* header */\n#define RAD_ABI_VERSION 50u\n")
	abi, ok := ParseABIHeader(hdr)
	if !ok || abi != 50 {
		t.Fatalf("ParseABIHeader = (%d, %v), want (50, true)", abi, ok)
	}

	cmake := []byte("# radiance-config.cmake\nset(RADIANCE_ABI_VERSION 51)\n")
	abi, ok = ParseABICMake(cmake)
	if !ok || abi != 51 {
		t.Fatalf("ParseABICMake = (%d, %v), want (51, true)", abi, ok)
	}

	raeOut := "gfx000\ngfx1201\ngfx1201\n"
	gpus := ParseRocmAgentEnumerator(raeOut)
	if !reflect.DeepEqual(gpus, []string{"gfx1201"}) {
		t.Fatalf("ParseRocmAgentEnumerator = %v, want [gfx1201]", gpus)
	}

	radInfoOut := `plugins on /opt/radiance/share/radiance
   2 libr4d           0.5.0    kernels        576 kernel(s), 178 schema(s), built for gfx1201
   3 spechub          0.1.0    kernels          8 kernel(s),   4 schema(s), built for gfx1201,gfx12-generic,gfx11-generic
   5 libref           0.1.0    kernels        356 kernel(s), 356 schema(s), built for host, a reference implementation
`
	gpus = ParseRadInfoPluginsGPUTargets(radInfoOut)
	want := []string{"gfx1201", "gfx12-generic", "gfx11-generic"}
	if !reflect.DeepEqual(gpus, want) {
		t.Fatalf("ParseRadInfoPluginsGPUTargets = %v, want %v", gpus, want)
	}
}

func TestDetectABIFromPrefix(t *testing.T) {
	dir := t.TempDir()
	inc := filepath.Join(dir, "include", "radiance")
	if err := os.MkdirAll(inc, 0755); err != nil {
		t.Fatal(err)
	}
	hdrPath := filepath.Join(inc, "rad_abi.h")
	if err := os.WriteFile(hdrPath, []byte("#define RAD_ABI_VERSION 50u\n"), 0644); err != nil {
		t.Fatal(err)
	}

	abi, src := DetectABIFromPrefix(dir)
	if abi != 50 || src != hdrPath {
		t.Fatalf("DetectABIFromPrefix = (%d, %s), want (50, %s)", abi, src, hdrPath)
	}

	if got := NormalizeArch("amd64"); got != "x86_64" {
		t.Fatalf("NormalizeArch(amd64) = %s, want x86_64", got)
	}
}
