// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 keptn42

// Package forge resolves plugin release specs from Codeberg, GitHub, direct HTTPS URLs, or local files.
package forge

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"codeberg.org/keptn42/radiance-ktq/tools/rad-pm/internal/manifest"
)

const (
	DefaultManifestName = "plugin-manifest.json"
	UserAgent           = "rad-pm/0.1"
	maxManifestBytes    = 4 * 1024 * 1024
)

// ResolvedRelease contains a parsed manifest and the download URL (or local path) map per asset filename.
type ResolvedRelease struct {
	Spec        string
	Manifest    *manifest.PluginManifest
	ManifestRaw []byte
	AssetURLs   map[string]string
}

// Client fetches release metadata and assets from remote forges or local paths.
type Client struct {
	HTTP       *http.Client
	Scheme     string // "https" by default; overridden to "http" in local tests
	HostMap    map[string]string
	AuthTokens map[string]string
}

// NewClient constructs a Client with sensible timeouts.
func NewClient() *Client {
	return &Client{
		HTTP: &http.Client{
			Timeout: 120 * time.Second,
		},
		Scheme: "https",
	}
}

type forgeRelease struct {
	TagName    string       `json:"tag_name"`
	Draft      bool         `json:"draft"`
	Prerelease bool         `json:"prerelease"`
	Assets     []forgeAsset `json:"assets"`
}

type forgeAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
}

// Resolve resolves a package specifier into a validated PluginManifest and asset download locations.
// Supported forms:
//   - /path/to/plugin-manifest.json (local file; sibling tarballs resolved in same directory)
//   - https://host/path/to/plugin-manifest.json (direct manifest URL; sibling tarballs resolved relative to URL)
//   - codeberg.org/<owner>/<repo>[@<tag>]
//   - github.com/<owner>/<repo>[@<tag>]
func (c *Client) Resolve(ctx context.Context, spec string) (*ResolvedRelease, error) {
	trimmed := strings.TrimSpace(spec)
	if trimmed == "" {
		return nil, fmt.Errorf("empty package spec")
	}

	if strings.HasPrefix(trimmed, "file://") {
		u, err := url.Parse(trimmed)
		if err != nil {
			return nil, fmt.Errorf("invalid file URL %q: %w", trimmed, err)
		}
		return c.resolveLocalManifest(trimmed, u.Path)
	}

	if strings.HasPrefix(trimmed, "http://") || strings.HasPrefix(trimmed, "https://") {
		return c.resolveDirectURL(ctx, trimmed)
	}

	if strings.HasPrefix(trimmed, "/") || strings.HasPrefix(trimmed, "./") || strings.HasPrefix(trimmed, "../") || strings.HasSuffix(trimmed, ".json") {
		if _, err := os.Stat(trimmed); err == nil {
			return c.resolveLocalManifest(trimmed, trimmed)
		}
	}

	host, owner, repo, tag, err := ParseRepoSpec(trimmed)
	if err != nil {
		return nil, err
	}
	return c.resolveForgeRelease(ctx, trimmed, host, owner, repo, tag)
}

// ParseRepoSpec parses "<host>/<owner>/<repo>[@<tag>]".
func ParseRepoSpec(spec string) (host, owner, repo, tag string, err error) {
	base := spec
	if idx := strings.LastIndex(spec, "@"); idx != -1 {
		base = spec[:idx]
		tag = strings.TrimSpace(spec[idx+1:])
		if tag == "" {
			return "", "", "", "", fmt.Errorf("empty version tag after '@' in %q", spec)
		}
	}
	parts := strings.Split(strings.Trim(base, "/"), "/")
	if len(parts) != 3 {
		return "", "", "", "", fmt.Errorf(
			"invalid package spec %q (expected host/owner/repo[@tag], manifest URL, or local plugin-manifest.json path)",
			spec,
		)
	}
	host, owner, repo = strings.ToLower(parts[0]), parts[1], parts[2]
	if host == "" || owner == "" || repo == "" {
		return "", "", "", "", fmt.Errorf("invalid package spec %q", spec)
	}
	return host, owner, repo, tag, nil
}

func (c *Client) resolveLocalManifest(spec, filePath string) (*ResolvedRelease, error) {
	abs, err := filepath.Abs(filePath)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(abs)
	if err != nil {
		return nil, fmt.Errorf("read local manifest %s: %w", abs, err)
	}
	m, err := manifest.Parse(raw)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(abs)
	urls := make(map[string]string, len(m.Assets))
	for _, a := range m.Assets {
		if a.DownloadURL != "" {
			urls[a.Filename] = a.DownloadURL
		} else {
			urls[a.Filename] = filepath.Join(dir, a.Filename)
		}
	}
	return &ResolvedRelease{
		Spec:        spec,
		Manifest:    m,
		ManifestRaw: raw,
		AssetURLs:   urls,
	}, nil
}

func (c *Client) resolveDirectURL(ctx context.Context, manifestURL string) (*ResolvedRelease, error) {
	raw, err := c.fetchBytes(ctx, manifestURL, "")
	if err != nil {
		return nil, fmt.Errorf("fetch manifest %s: %w", manifestURL, err)
	}
	m, err := manifest.Parse(raw)
	if err != nil {
		return nil, err
	}
	u, err := url.Parse(manifestURL)
	if err != nil {
		return nil, err
	}
	baseDir := path.Dir(u.Path)
	urls := make(map[string]string, len(m.Assets))
	for _, a := range m.Assets {
		if a.DownloadURL != "" {
			urls[a.Filename] = a.DownloadURL
			continue
		}
		au := *u
		au.Path = path.Join(baseDir, a.Filename)
		urls[a.Filename] = au.String()
	}
	return &ResolvedRelease{
		Spec:        manifestURL,
		Manifest:    m,
		ManifestRaw: raw,
		AssetURLs:   urls,
	}, nil
}

func (c *Client) resolveForgeRelease(ctx context.Context, spec, host, owner, repo, tag string) (*ResolvedRelease, error) {
	baseHost := host
	if c.HostMap != nil {
		if mapped, ok := c.HostMap[host]; ok && mapped != "" {
			baseHost = mapped
		}
	}
	scheme := c.Scheme
	if scheme == "" {
		scheme = "https"
	}

	var apiURL string
	if host == "github.com" {
		if tag == "" {
			apiURL = fmt.Sprintf("%s://api.%s/repos/%s/%s/releases/latest", scheme, baseHost, owner, repo)
			if c.HostMap != nil && c.HostMap[host] != "" {
				apiURL = fmt.Sprintf("%s://%s/repos/%s/%s/releases/latest", scheme, baseHost, owner, repo)
			}
		} else {
			apiURL = fmt.Sprintf("%s://api.%s/repos/%s/%s/releases/tags/%s", scheme, baseHost, owner, repo, url.PathEscape(tag))
			if c.HostMap != nil && c.HostMap[host] != "" {
				apiURL = fmt.Sprintf("%s://%s/repos/%s/%s/releases/tags/%s", scheme, baseHost, owner, repo, url.PathEscape(tag))
			}
		}
	} else {
		// Codeberg / Forgejo / Gitea API v1.
		if tag == "" {
			apiURL = fmt.Sprintf("%s://%s/api/v1/repos/%s/%s/releases/latest", scheme, baseHost, owner, repo)
		} else {
			apiURL = fmt.Sprintf("%s://%s/api/v1/repos/%s/%s/releases/tags/%s", scheme, baseHost, owner, repo, url.PathEscape(tag))
		}
	}

	token := ""
	if c.AuthTokens != nil {
		token = c.AuthTokens[host]
	}

	relBytes, err := c.fetchBytes(ctx, apiURL, token)
	if err != nil {
		return nil, fmt.Errorf("query release API %s: %w", apiURL, err)
	}
	var rel forgeRelease
	if err := json.Unmarshal(relBytes, &rel); err != nil {
		return nil, fmt.Errorf("parse release API JSON from %s: %w", apiURL, err)
	}
	if rel.Draft {
		return nil, fmt.Errorf("release %q on %s/%s is a draft", rel.TagName, owner, repo)
	}

	assetMap := make(map[string]string, len(rel.Assets))
	for _, a := range rel.Assets {
		if a.Name != "" && a.BrowserDownloadURL != "" {
			assetMap[a.Name] = a.BrowserDownloadURL
		}
	}

	manifestURL, ok := assetMap[DefaultManifestName]
	if !ok {
		return nil, fmt.Errorf(
			"release %s on %s/%s/%s does not contain %s",
			rel.TagName, host, owner, repo, DefaultManifestName,
		)
	}

	raw, err := c.fetchBytes(ctx, manifestURL, token)
	if err != nil {
		return nil, fmt.Errorf("download %s: %w", DefaultManifestName, err)
	}
	m, err := manifest.Parse(raw)
	if err != nil {
		return nil, err
	}

	urls := make(map[string]string, len(m.Assets))
	for _, a := range m.Assets {
		if a.DownloadURL != "" {
			urls[a.Filename] = a.DownloadURL
		} else if dl, exists := assetMap[a.Filename]; exists {
			urls[a.Filename] = dl
		}
	}

	return &ResolvedRelease{
		Spec:        spec,
		Manifest:    m,
		ManifestRaw: raw,
		AssetURLs:   urls,
	}, nil
}

func (c *Client) fetchBytes(ctx context.Context, rawURL, token string) ([]byte, error) {
	httpClient := c.HTTP
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", UserAgent)
	req.Header.Set("Accept", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "token "+token)
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	return io.ReadAll(io.LimitReader(resp.Body, maxManifestBytes))
}

// DownloadToFile copies an asset from a local path or HTTP(S) URL into dstPath.
func (c *Client) DownloadToFile(ctx context.Context, src, dstPath string) error {
	if strings.HasPrefix(src, "http://") || strings.HasPrefix(src, "https://") {
		httpClient := c.HTTP
		if httpClient == nil {
			httpClient = http.DefaultClient
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, src, nil)
		if err != nil {
			return err
		}
		req.Header.Set("User-Agent", UserAgent)
		resp, err := httpClient.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("download %s: HTTP %d", src, resp.StatusCode)
		}
		out, err := os.Create(dstPath)
		if err != nil {
			return err
		}
		defer out.Close()
		if _, err := io.Copy(out, resp.Body); err != nil {
			return err
		}
		return out.Close()
	}

	// Local file copy.
	in, err := os.Open(src)
	if err != nil {
		return fmt.Errorf("open local asset %s: %w", src, err)
	}
	defer in.Close()
	out, err := os.Create(dstPath)
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	return out.Close()
}
