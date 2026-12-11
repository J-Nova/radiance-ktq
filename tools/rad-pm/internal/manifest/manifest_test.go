// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package manifest

import (
	"strings"
	"testing"
)

const sampleManifestJSON = `{
  "schema_version": 1,
  "name": "radiance-ktq",
  "version": "ktq-2.9.0-r0.6.7",
  "repository": "https://codeberg.org/keptn42/radiance-ktq",
  "license": "Apache-2.0",
  "radiance_version": "2.9.0",
  "radiance_abi": 50,
  "assets": [
    {
      "filename": "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz",
      "os": "linux",
      "arch": "x86_64",
      "gpu_targets": ["gfx1201", "gfx1200", "gfx12-generic"],
      "size_bytes": 123456,
      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "requires_core": "stock",
      "provides": {
        "kernels": ["ktqi"],
        "architectures": ["qwen4_ktq"],
        "quantizers": ["ktqquant"]
      }
    },
    {
      "filename": "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-host.tar.gz",
      "os": "linux",
      "arch": "x86_64",
      "gpu_targets": ["host"],
      "size_bytes": 65432,
      "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "requires_core": "stock",
      "provides": {
        "kernels": [],
        "architectures": ["qwen4_ktq"],
        "quantizers": ["ktqquant"]
      }
    },
    {
      "filename": "radiance-ktq-exp-pp2xtp2-linux-x86_64-gfx1201.tar.gz",
      "os": "linux",
      "arch": "x86_64",
      "gpu_targets": ["gfx1201"],
      "size_bytes": 130000,
      "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
      "requires_core": "hugypufy/radiance:pp2xtp2",
      "provides": {
        "kernels": ["ktqi"],
        "architectures": ["qwen4_ktq"],
        "quantizers": ["ktqquant"]
      }
    }
  ]
}`

func TestParseAndSelectAsset(t *testing.T) {
	m, err := Parse([]byte(sampleManifestJSON))
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	// Exact GPU + ABI match selects gfx1201 stock asset.
	a, err := m.SelectAsset(Target{
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"gfx1201"},
		ABI:        50,
		Core:       "stock",
	})
	if err != nil {
		t.Fatalf("SelectAsset(gfx1201) failed: %v", err)
	}
	if a.Filename != "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz" {
		t.Fatalf("unexpected asset: %s", a.Filename)
	}

	// Family generic match: gfx1209 matches gfx12-generic.
	a, err = m.SelectAsset(Target{
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"gfx1209"},
		ABI:        50,
		Core:       "stock",
	})
	if err != nil {
		t.Fatalf("SelectAsset(gfx1209) failed: %v", err)
	}
	if a.Filename != "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz" {
		t.Fatalf("expected gfx12-generic fallback asset, got %s", a.Filename)
	}

	// Host fallback selects host asset.
	a, err = m.SelectAsset(Target{
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"host"},
		ABI:        50,
		Core:       "stock",
	})
	if err != nil {
		t.Fatalf("SelectAsset(host) failed: %v", err)
	}
	if a.Filename != "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-host.tar.gz" {
		t.Fatalf("expected host asset, got %s", a.Filename)
	}

	// ABI mismatch must fail clearly.
	_, err = m.SelectAsset(Target{
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"gfx1201"},
		ABI:        49,
		Core:       "stock",
	})
	if err == nil || !strings.Contains(err.Error(), "ABI mismatch") {
		t.Fatalf("expected ABI mismatch error, got %v", err)
	}

	// Experimental core asset only selected when explicitly requested.
	a, err = m.SelectAsset(Target{
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"gfx1201"},
		ABI:        50,
		Core:       "hugypufy/radiance:pp2xtp2",
	})
	if err != nil {
		t.Fatalf("SelectAsset(experimental) failed: %v", err)
	}
	if a.Filename != "radiance-ktq-exp-pp2xtp2-linux-x86_64-gfx1201.tar.gz" {
		t.Fatalf("expected experimental asset, got %s", a.Filename)
	}
}

func TestValidateRejectsInvalidManifest(t *testing.T) {
	bad := strings.ReplaceAll(sampleManifestJSON, `"schema_version": 1`, `"schema_version": 2`)
	if _, err := Parse([]byte(bad)); err == nil {
		t.Fatal("expected error for unsupported schema_version")
	}

	badSHA := strings.ReplaceAll(sampleManifestJSON, "aaaa", "ZZZZ")
	if _, err := Parse([]byte(badSHA)); err == nil {
		t.Fatal("expected error for invalid sha256")
	}
}
