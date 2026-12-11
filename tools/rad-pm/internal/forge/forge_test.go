// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

package forge

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
)

func TestParseRepoSpec(t *testing.T) {
	host, owner, repo, tag, err := ParseRepoSpec("codeberg.org/keptn42/radiance-ktq@ktq-2.9.0-r0.6.7")
	if err != nil {
		t.Fatalf("ParseRepoSpec failed: %v", err)
	}
	if host != "codeberg.org" || owner != "keptn42" || repo != "radiance-ktq" || tag != "ktq-2.9.0-r0.6.7" {
		t.Fatalf("unexpected parse: %s %s %s %s", host, owner, repo, tag)
	}

	host, owner, repo, tag, err = ParseRepoSpec("github.com/org/plugin")
	if err != nil || host != "github.com" || owner != "org" || repo != "plugin" || tag != "" {
		t.Fatalf("unexpected parse without tag: %s %s %s %s %v", host, owner, repo, tag, err)
	}

	if _, _, _, _, err := ParseRepoSpec("codeberg.org/only-owner"); err == nil {
		t.Fatal("expected error for incomplete repo spec")
	}
	if _, _, _, _, err := ParseRepoSpec("codeberg.org/a/b@"); err == nil {
		t.Fatal("expected error for empty tag")
	}
}

func TestResolveDirectURLAndGitHubAPI(t *testing.T) {
	pm := manifest.PluginManifest{
		SchemaVersion:   1,
		Name:            "demo-plugin",
		Version:         "v1.0.0",
		Repository:      "https://github.com/org/demo-plugin",
		License:         "Apache-2.0",
		RadianceVersion: "2.9.0",
		RadianceABI:     50,
		Assets: []manifest.Asset{
			{
				Filename:     "demo-v1.0.0-linux-x86_64-host.tar.gz",
				OS:           "linux",
				Arch:         "x86_64",
				GPUTargets:   []string{"host"},
				SHA256:       strings.Repeat("a", 64),
				RequiresCore: "stock",
				Provides:     manifest.Provides{Architectures: []string{"demo"}},
			},
		},
	}
	raw, err := json.Marshal(pm)
	if err != nil {
		t.Fatal(err)
	}

	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/releases/plugin-manifest.json":
			_, _ = w.Write(raw)
		case "/repos/org/demo-plugin/releases/latest":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"tag_name": "v1.0.0",
				"draft":    false,
				"assets": []map[string]string{
					{"name": "plugin-manifest.json", "browser_download_url": srv.URL + "/releases/plugin-manifest.json"},
					{"name": "demo-v1.0.0-linux-x86_64-host.tar.gz", "browser_download_url": srv.URL + "/releases/demo-v1.0.0-linux-x86_64-host.tar.gz"},
				},
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	c := &Client{
		HTTP:   srv.Client(),
		Scheme: "http",
		HostMap: map[string]string{
			"github.com": strings.TrimPrefix(srv.URL, "http://"),
		},
	}

	// Direct URL resolution computes sibling tarball URL.
	rel, err := c.Resolve(context.Background(), srv.URL+"/releases/plugin-manifest.json")
	if err != nil {
		t.Fatalf("Resolve direct URL failed: %v", err)
	}
	wantDL := srv.URL + "/releases/demo-v1.0.0-linux-x86_64-host.tar.gz"
	if rel.AssetURLs["demo-v1.0.0-linux-x86_64-host.tar.gz"] != wantDL {
		t.Fatalf("AssetURL = %q, want %q", rel.AssetURLs["demo-v1.0.0-linux-x86_64-host.tar.gz"], wantDL)
	}

	// GitHub API resolution works identically.
	relGH, err := c.Resolve(context.Background(), "github.com/org/demo-plugin")
	if err != nil {
		t.Fatalf("Resolve GitHub failed: %v", err)
	}
	if relGH.Manifest.Name != "demo-plugin" || relGH.AssetURLs["demo-v1.0.0-linux-x86_64-host.tar.gz"] != wantDL {
		t.Fatalf("unexpected GitHub resolved release: %+v", relGH)
	}
}
