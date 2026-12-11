// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package store

import (
	"archive/tar"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
)

type tarEntry struct {
	name     string
	body     string
	typeflag byte
	linkname string
}

func writeTestTarGz(t *testing.T, dst string, entries []tarEntry) string {
	t.Helper()
	f, err := os.Create(dst)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	for _, e := range entries {
		tf := e.typeflag
		if tf == 0 {
			tf = tar.TypeReg
		}
		hdr := &tar.Header{
			Name:     e.name,
			Mode:     0755,
			Size:     int64(len(e.body)),
			Typeflag: tf,
			Linkname: e.linkname,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if tf == tar.TypeReg && len(e.body) > 0 {
			if _, err := tw.Write([]byte(e.body)); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func TestInstallListIntegrityAndRemove(t *testing.T) {
	root := filepath.Join(t.TempDir(), "plugins")
	st, err := Open(root)
	if err != nil {
		t.Fatal(err)
	}

	archivePath := filepath.Join(t.TempDir(), "pkg.tar.gz")
	digest := writeTestTarGz(t, archivePath, []tarEntry{
		{name: "pkg/kernels/ktqi.so", body: "ELF-KTQI"},
		{name: "pkg/architectures/qwen4_ktq.so", body: "ELF-QWEN4"},
		{name: "pkg/quantizers/ktqquant.so", body: "ELF-QUANT"},
		{name: "pkg/README.md", body: "# ktq\n"},
	})

	m := &manifest.PluginManifest{
		SchemaVersion:   1,
		Name:            "radiance-ktq",
		Version:         "ktq-2.9.0-r0.6.7",
		Repository:      "https://codeberg.org/keptn42/radiance-ktq",
		License:         "Apache-2.0",
		RadianceVersion: "2.9.0",
		RadianceABI:     50,
	}
	asset := &manifest.Asset{
		Filename:     "pkg.tar.gz",
		OS:           "linux",
		Arch:         "x86_64",
		GPUTargets:   []string{"gfx1201"},
		SHA256:       digest,
		RequiresCore: "stock",
		Provides: manifest.Provides{
			Kernels:       []string{"ktqi"},
			Architectures: []string{"qwen4_ktq"},
			Quantizers:    []string{"ktqquant"},
		},
	}

	entry, err := st.InstallTarball(m, asset, []byte("{}"), archivePath, "local")
	if err != nil {
		t.Fatalf("InstallTarball failed: %v", err)
	}
	if entry.Version != "ktq-2.9.0-r0.6.7" {
		t.Fatalf("unexpected version %s", entry.Version)
	}

	// Verify active symlink points to extracted .so.
	activeKtqi := filepath.Join(st.ActiveDir(), "kernels", "ktqi.so")
	got, err := os.ReadFile(activeKtqi)
	if err != nil {
		t.Fatalf("read active ktqi.so: %v", err)
	}
	if string(got) != "ELF-KTQI" {
		t.Fatalf("active ktqi.so content = %q", string(got))
	}

	issues, err := st.CheckIntegrity()
	if err != nil || len(issues) != 0 {
		t.Fatalf("CheckIntegrity = (%v, %v), want clean", issues, err)
	}

	// Cross-package .so conflict must fail without corrupting existing active view.
	mConflict := *m
	mConflict.Name = "other-pkg"
	if _, err := st.InstallTarball(&mConflict, asset, []byte("{}"), archivePath, "local"); err == nil || !strings.Contains(err.Error(), "plugin conflict") {
		t.Fatalf("expected plugin conflict error, got %v", err)
	}

	// Remove cleans up lockfile and active view.
	if _, err := st.Remove("radiance-ktq"); err != nil {
		t.Fatalf("Remove failed: %v", err)
	}
	if _, err := os.Stat(activeKtqi); !os.IsNotExist(err) {
		t.Fatalf("expected %s to be gone after remove", activeKtqi)
	}
	items, err := st.List()
	if err != nil || len(items) != 0 {
		t.Fatalf("List after remove = (%d, %v), want 0", len(items), err)
	}
}

func TestSecurityRejections(t *testing.T) {
	root := filepath.Join(t.TempDir(), "plugins")
	st, err := Open(root)
	if err != nil {
		t.Fatal(err)
	}

	m := &manifest.PluginManifest{
		SchemaVersion:   1,
		Name:            "evil-pkg",
		Version:         "0.1.0",
		RadianceVersion: "2.9.0",
		RadianceABI:     50,
	}

	// 1. Path traversal rejected.
	travPath := filepath.Join(t.TempDir(), "trav.tar.gz")
	travSHA := writeTestTarGz(t, travPath, []tarEntry{
		{name: "../escape/kernels/ktqi.so", body: "BAD"},
	})
	asset := &manifest.Asset{
		Filename:   "trav.tar.gz",
		OS:         "linux",
		Arch:       "x86_64",
		GPUTargets: []string{"gfx1201"},
		SHA256:     travSHA,
		Provides:   manifest.Provides{Kernels: []string{"ktqi"}},
	}
	if _, err := st.InstallTarball(m, asset, nil, travPath, "test"); err == nil || !strings.Contains(err.Error(), "path traversal") {
		t.Fatalf("expected path traversal rejection, got %v", err)
	}

	// 2. Symlink entry rejected.
	symPath := filepath.Join(t.TempDir(), "sym.tar.gz")
	symSHA := writeTestTarGz(t, symPath, []tarEntry{
		{name: "pkg/kernels/ktqi.so", typeflag: tar.TypeSymlink, linkname: "/etc/passwd"},
	})
	asset.SHA256 = symSHA
	if _, err := st.InstallTarball(m, asset, nil, symPath, "test"); err == nil || !strings.Contains(err.Error(), "unsafe link") {
		t.Fatalf("expected symlink rejection, got %v", err)
	}

	// 3. Stock plugin overwrite rejected.
	stockPath := filepath.Join(t.TempDir(), "stock.tar.gz")
	stockSHA := writeTestTarGz(t, stockPath, []tarEntry{
		{name: "pkg/kernels/libr4d.so", body: "FAKE-STOCK"},
	})
	asset.SHA256 = stockSHA
	asset.Provides = manifest.Provides{Kernels: []string{"libr4d"}}
	if _, err := st.InstallTarball(m, asset, nil, stockPath, "test"); err == nil || !strings.Contains(err.Error(), "stock Radiance plugin") {
		t.Fatalf("expected stock plugin rejection, got %v", err)
	}

	// 4. SHA-256 mismatch rejected.
	asset.SHA256 = strings.Repeat("0", 64)
	if _, err := st.InstallTarball(m, asset, nil, stockPath, "test"); err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("expected SHA-256 mismatch error, got %v", err)
	}
}
