// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package cli

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/forge"
	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
)

func buildArchiveBytes(t *testing.T, pkg string, files map[string]string) ([]byte, string) {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for rel, body := range files {
		hdr := &tar.Header{
			Name:     pkg + "/" + rel,
			Mode:     0755,
			Size:     int64(len(body)),
			Typeflag: tar.TypeReg,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	sum := sha256.Sum256(raw)
	return raw, hex.EncodeToString(sum[:])
}

func TestEndToEndCodebergInstallListDoctorRemove(t *testing.T) {
	pkgName := "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201"
	tarName := pkgName + ".tar.gz"
	tarBytes, tarSHA := buildArchiveBytes(t, pkgName, map[string]string{
		"kernels/ktqi.so":             "ELF-KTQI",
		"architectures/qwen4_ktq.so":  "ELF-QWEN4",
		"quantizers/ktqquant.so":      "ELF-KTQQUANT",
	})

	pm := manifest.PluginManifest{
		SchemaVersion:   1,
		Name:            "radiance-ktq",
		Version:         "ktq-2.9.0-r0.6.7",
		Repository:      "https://codeberg.org/keptn42/radiance-ktq",
		License:         "Apache-2.0",
		RadianceVersion: "2.9.0",
		RadianceABI:     50,
		Assets: []manifest.Asset{
			{
				Filename:     tarName,
				OS:           "linux",
				Arch:         "x86_64",
				GPUTargets:   []string{"gfx1201", "gfx1200", "gfx12-generic"},
				SizeBytes:    int64(len(tarBytes)),
				SHA256:       tarSHA,
				RequiresCore: "stock",
				Provides: manifest.Provides{
					Kernels:       []string{"ktqi"},
					Architectures: []string{"qwen4_ktq"},
					Quantizers:    []string{"ktqquant"},
				},
			},
		},
	}
	manifestBytes, err := json.MarshalIndent(pm, "", "  ")
	if err != nil {
		t.Fatal(err)
	}

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/v1/repos/keptn42/radiance-ktq/releases/latest",
			"/api/v1/repos/keptn42/radiance-ktq/releases/tags/ktq-2.9.0-r0.6.7":
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "ktq-2.9.0-r0.6.7",
				"draft":    false,
				"assets": []map[string]string{
					{"name": "plugin-manifest.json", "browser_download_url": srv.URL + "/dl/plugin-manifest.json"},
					{"name": tarName, "browser_download_url": srv.URL + "/dl/" + tarName},
				},
			})
		case "/dl/plugin-manifest.json":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(manifestBytes)
		case "/dl/" + tarName:
			_, _ = w.Write(tarBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	// Create a fake Radiance prefix with rad_abi.h (ABI 50).
	prefix := filepath.Join(t.TempDir(), "radiance")
	if err := os.MkdirAll(filepath.Join(prefix, "include", "radiance"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(prefix, "share", "radiance"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(prefix, "include", "radiance", "rad_abi.h"), []byte("#define RAD_ABI_VERSION 50u\n"), 0644); err != nil {
		t.Fatal(err)
	}

	storeRoot := filepath.Join(t.TempDir(), "store")
	client := &forge.Client{
		HTTP:   srv.Client(),
		Scheme: "http",
		HostMap: map[string]string{
			"codeberg.org": strings.TrimPrefix(srv.URL, "http://"),
		},
	}

	run := func(args ...string) (int, string, string) {
		var out, errBuf bytes.Buffer
		app := &App{Stdout: &out, Stderr: &errBuf, Client: client}
		code := app.Run(context.Background(), args)
		return code, out.String(), errBuf.String()
	}

	// 1. Dry-run succeeds without touching disk.
	code, out, errOut := run(
		"install", "--dry-run", "--root", storeRoot, "--prefix", prefix,
		"--os", "linux", "--arch", "x86_64", "--gpu-target", "gfx1201",
		"codeberg.org/keptn42/radiance-ktq",
	)
	if code != 0 {
		t.Fatalf("dry-run failed (%d): %s %s", code, out, errOut)
	}
	if !strings.Contains(out, "[dry-run] Asset      : "+tarName) {
		t.Fatalf("unexpected dry-run output:\n%s", out)
	}

	// 2. ABI mismatch fails cleanly.
	code, _, errOut = run(
		"install", "--root", storeRoot, "--abi", "49",
		"--os", "linux", "--arch", "x86_64", "--gpu-target", "gfx1201",
		"codeberg.org/keptn42/radiance-ktq@ktq-2.9.0-r0.6.7",
	)
	if code == 0 || !strings.Contains(errOut, "ABI mismatch") {
		t.Fatalf("expected ABI mismatch failure, got code=%d stderr=%s", code, errOut)
	}

	// 3. Real install from mock Codeberg server.
	code, out, errOut = run(
		"install", "--root", storeRoot, "--prefix", prefix,
		"--os", "linux", "--arch", "x86_64", "--gpu-target", "gfx1201",
		"--skip-verify", "codeberg.org/keptn42/radiance-ktq@ktq-2.9.0-r0.6.7",
	)
	if code != 0 {
		t.Fatalf("install failed (%d): %s %s", code, out, errOut)
	}
	if !strings.Contains(out, "Installed radiance-ktq ktq-2.9.0-r0.6.7") {
		t.Fatalf("unexpected install output:\n%s", out)
	}

	// 4. List shows installed package.
	code, out, errOut = run("list", "--root", storeRoot)
	if code != 0 || !strings.Contains(out, "radiance-ktq") || !strings.Contains(out, "ktq-2.9.0-r0.6.7") {
		t.Fatalf("list failed (%d): out=%s err=%s", code, out, errOut)
	}

	// 5. Doctor passes on matching ABI 50 and fails if ABI is overridden to 51.
	code, out, errOut = run("doctor", "--root", storeRoot, "--prefix", prefix, "--gpu-target", "gfx1201")
	if code != 0 || !strings.Contains(out, "Status: OK") {
		t.Fatalf("doctor failed (%d): out=%s err=%s", code, out, errOut)
	}
	code, out, _ = run("doctor", "--root", storeRoot, "--abi", "51", "--gpu-target", "gfx1201")
	if code == 0 || !strings.Contains(out, "ABI mismatch") {
		t.Fatalf("expected doctor ABI mismatch failure, got code=%d out=%s", code, out)
	}

	// 6. Remove cleans up package.
	code, out, errOut = run("remove", "--root", storeRoot, "radiance-ktq")
	if code != 0 || !strings.Contains(out, "Removed radiance-ktq") {
		t.Fatalf("remove failed (%d): out=%s err=%s", code, out, errOut)
	}

	// 7. Local manifest install works without network.
	localDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(localDir, tarName), tarBytes, 0644); err != nil {
		t.Fatal(err)
	}
	localManifest := filepath.Join(localDir, "plugin-manifest.json")
	if err := os.WriteFile(localManifest, manifestBytes, 0644); err != nil {
		t.Fatal(err)
	}
	code, out, errOut = run(
		"install", "--root", storeRoot, "--prefix", prefix,
		"--os", "linux", "--arch", "x86_64", "--gpu-target", "gfx1201",
		"--skip-verify", localManifest,
	)
	if code != 0 {
		t.Fatalf("local manifest install failed (%d): out=%s err=%s", code, out, errOut)
	}
}
