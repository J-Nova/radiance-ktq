#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""validate_ci_configs.py -- CPU CI validation for serving YAML configs and KTQ recipes.

Validates:
1. examples/**/*.yaml and examples/**/*.yml against stock Radiance v2.14.0 allowed YAML keys.
2. .forgejo/workflows/*.yml YAML syntax.
3. plugins/ktquant/recipes/*.recipe rule syntax, quantizers, and ktqi (plus legacy exl3i) option validity.
"""

import glob
import os
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]


class _SimpleYamlError(ValueError):
    """Minimal YAML parse error used when PyYAML is not installed."""


def _strip_yaml_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_dq and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _split_yaml_kv(content: str) -> tuple[str, str]:
    """Split a YAML mapping line into (key, value_str), respecting quotes and colons inside keys."""
    in_sq = False
    in_dq = False
    escaped = False
    n = len(content)
    for i, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if in_dq and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == ":" and not in_sq and not in_dq:
            if i + 1 == n or content[i + 1].isspace():
                return content[:i], content[i + 1 :]
    raise _SimpleYamlError("expected 'key: value'")


def _unquote_yaml_str(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        inner = raw[1:-1]
        if "'" in inner.replace("''", ""):
            raise _SimpleYamlError(f"malformed single-quoted string: {raw!r}")
        return inner.replace("''", "'")
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        out: list[str] = []
        i = 0
        while i < len(inner):
            ch = inner[i]
            if ch == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                esc = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt)
                out.append(esc)
                i += 2
                continue
            if ch == '"':
                raise _SimpleYamlError(f"unescaped quote inside double-quoted string: {raw!r}")
            out.append(ch)
            i += 1
        return "".join(out)
    return raw


def _parse_simple_scalar(raw: str):
    val = raw.strip()
    if not val:
        return None
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return _unquote_yaml_str(val)
    low = val.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "~"):
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _simple_yaml_load(text: str):
    """Minimal stdlib YAML mapping parser for flat/nested example configs."""
    root: dict = {}
    # Stack entries: (parent_indent, child_indent_or_None, mapping_dict)
    stack: list[list] = [[-1, None, root]]
    block_scalar_indent: int | None = None
    lines = text.splitlines()
    for lineno, raw in enumerate(lines, 1):
        if block_scalar_indent is not None:
            if not raw.strip():
                continue
            cur_ind = len(raw) - len(raw.lstrip(" "))
            if cur_ind > block_scalar_indent:
                continue
            block_scalar_indent = None

        cleaned = _strip_yaml_comment(raw).rstrip()
        stripped = cleaned.strip()
        if not stripped or stripped in ("---", "..."):
            continue
        if "\t" in cleaned[: len(cleaned) - len(cleaned.lstrip())]:
            raise _SimpleYamlError(f"line {lineno}: tab indentation is not allowed in YAML")
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        content = cleaned[indent:]
        if content == "-" or content.startswith("- "):
            # Skip sequence items inside nested sections not validated by key allow-lists.
            continue
        try:
            key_raw, rest = _split_yaml_kv(content)
        except _SimpleYamlError as exc:
            raise _SimpleYamlError(f"line {lineno}: {exc}") from exc
        key = _unquote_yaml_str(key_raw.strip())
        if not key:
            raise _SimpleYamlError(f"line {lineno}: empty mapping key")

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        top = stack[-1]
        if top[1] is None:
            top[1] = indent
        elif indent != top[1]:
            raise _SimpleYamlError(
                f"line {lineno}: inconsistent indentation (expected {top[1]}, got {indent})"
            )

        parent = top[2]
        rest = rest.strip()
        if rest in ("|", ">", "|-", ">-", "|+", ">+"):
            parent[key] = ""
            block_scalar_indent = indent
        elif not rest:
            child: dict = {}
            parent[key] = child
            stack.append([indent, None, child])
        else:
            parent[key] = _parse_simple_scalar(rest)
    return root


def _load_yaml(text: str):
    if yaml is not None:
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise _SimpleYamlError(str(exc)) from exc
    return _simple_yaml_load(text)

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_TOP_KEYS = {"cards", "groups", "memory", "models", "plugin-options", "server"}

ALLOWED_SERVER_KEYS = {
    "allow-host", "api-key", "api-key-env", "debug-accept-reference-kernels",
    "download-dir", "host", "http-threads", "keep-alive-timeout", "kernels",
    "live", "log", "max-body-mib", "no-cors", "port",
    "proceed-with-incompatible-configuration", "radiance-home", "read-timeout",
    "retry-after", "trusted-proxy", "write-timeout",
}

ALLOWED_MEMORY_KEYS = {
    "disk-tier", "drain-timeout", "gpu-headroom-mib", "gpu-memory-mib",
    "host-headroom-mib", "host-mib", "keepalive", "load-timeout",
    "max-in-flight", "pinned-numa-node", "queue-reserve", "stuck-exit",
    "swap-hold", "warm-up",
}

ALLOWED_MODEL_KEYS = {
    "aliases", "aligner", "autodiagnose", "balance", "busy-prefill-chunk", "calib-corpus",
    "calib-dir", "calib-layers", "capabilities", "cards", "chat-template-kwargs",
    "checkpoint-dir",
    "checkpoint-draft-window", "checkpoint-dtype", "checkpoint-interval",
    "checkpoint-io", "checkpoint-policy", "checkpoint-slots",
    "checkpoint-staging-slots", "control-vector",
    "control-vector-slots", "control-vector-variant", "copyless-residents",
    "debug-draft-oracle", "debug-graph", "debug-placement", "debug-selection",
    "default-max-tokens", "deterministic", "diagnose", "diagnose-baseline",
    "diagnose-concurrency", "diagnose-corpus", "diagnose-prefill",
    "diagnose-runs", "diagnose-tokens", "draft-coupling", "draft-depth",
    "draft-depth-lag", "draft-depth-lawless", "draft-depth-load", "draft-depth-load-calib",
    "draft-depth-load-from", "draft-depth-load-jump-ms",
    "draft-depth-load-late", "draft-depth-load-min", "draft-depth-load-round-ms",
    "draft-depth-load-row-ms", "draft-depth-load-tok-ms", "draft-depth-max",
    "draft-depth-min", "draft-depth-stat", "draft-depth-stop", "draft-depth0",
    "draft-expert-placement", "draft-hybrid", "draft-hybrid-match",
    "draft-max-lanes", "draft-min-accept", "draft-model", "draft-probe",
    "draft-probe-backoff", "draft-short-from", "draft-suffix",
    "draft-suffix-max", "draft-suffix-min-match", "draft-suffix-min-score",
    "draft-verify", "draft-window", "dry-allowed-length", "dry-base",
    "dry-multiplier", "dry-penalty-last-n", "dry-sequence-breakers",
    "dspark-walk", "embedding-placement", "expert-pin-top", "expert-profile",
    "expert-split", "expert-stats", "flex", "frequency-penalty",
    "generation-config", "grammar-mask-mib", "handoff-min-tokens", "handoff-mixed-quant",
    "handoff-p2p-mib", "handoff-pool-mib", "host-pool-mib",
    "image-gen-max-pixels", "image-gen-max-refs", "image-max-pixels",
    "image-min-pixels", "image-tokens", "keep-token", "kld-corpus", "kld-lora",
    "kld-lora-sources", "kld-out", "kld-progress", "kld-record", "kld-ref", "kld-top",
    "kv-cache-dtype", "kv-host-tokens", "kv-resident", "kv-streaming",
    "long-prefill-token-threshold", "lora", "lora-dir", "lora-merge",
    "lora-target-modules", "max-lora-rank", "max-loras", "max-model-len",
    "max-n", "max-num-batched-tokens", "max-num-seqs", "max-queued-requests",
    "max-source-pixels", "max-stop-bytes", "max-stop-strings",
    "max-tokens-cap", "min-p", "mixed-step-target-ms", "mm-max-patches",
    "model", "model-revision", "ngram-placement", "no-prefix-cache",
    "num-speculative-tokens", "override-chat-template", "p2p", "park",
    "per-card-budget", "pin",
    "placement", "plugin-options", "pool", "pool-spill", "preempt-wait-ms", "prefill-interleave",
    "prefill-model", "prefill-room-gate", "prefill-span", "prefill-span-first",
    "prefill-span-min", "prefill-span-pass", "prefill-staging", "prefill-tail-snapshot",
    "prefix-cache-mib", "prefix-cache-save", "prefix-cache-ttl", "prefix-resume",
    "preload", "presence-penalty", "priority", "profile-ops", "reasoning-effort",
    "reasoning-effort-map", "reasoning-format", "repeat-last-n",
    "repetition-penalty", "reply-snapshot", "request-defaults", "rope-scaling",
    "sched-max-wait-ms", "sched-policy",
    "shard-attn", "shard-trunk", "spec-ngram", "spec-ngram-cost", "spec-ngram-max",
    "spec-ngram-min", "state-cache-dtype", "temp", "thinking-token-budget",
    "top-k", "top-p", "tp", "tp-attn-split", "tp-wire", "tp-wire-min-kb",
    "ttl", "typical-p", "video-fps", "video-max-frame-tokens",
    "video-max-frames", "video-max-pixels", "video-min-frames",
    "video-min-pixels", "vision-tower-placement", "voice-dir", "weight-prefetch",
    "weight-sidecar", "weights-disk-tier", "xtc-probability", "xtc-threshold",
}

KNOWN_QUANTIZERS = {"ktqi", "exl3i", "ktq_hpack", "ktq_eblock", "heph", "rtn", "cast", "gptq", "awq", "copy"}
KNOWN_DELTA_KERNELS = frozenset({
    "libr4d_bailing", "libr4d_deepseek41", "libr4d_gemma4", "libr4d_hy4flash", "libr4d_museglimmer",
    "libr4d_nemochonk", "libr4d_qwen4_prefill", "libr4d_qwen4moe", "libr4d_ricursive",
})
KNOWN_KERNELS = frozenset({
    "ktqi",
    "ktqi_heph",
    "libr4d",
    "libgeneric",
    "libavx",
    "spechub",
    "libref",
    "libhalo",
    "libr3d",
    "glm",
}) | KNOWN_DELTA_KERNELS
DISALLOWED_MODEL_PATH_PREFIXES = ("/mnt/", "/home/", "/data/", "/srv/", "/var/", "/opt/", "/root/")
VALID_KTQI_OPTS = {"src", "codebook", "rate", "rows", "strict_stamp"}
VALID_KTQ_HPACK_OPTS = {"payload", "scale", "group", "ratio"}
VALID_KTQ_HPACK_PAYLOADS = {"i8", "fp8_e4m3", "fp8", "bf16"}
VALID_KTQ_HPACK_SCALES = {"bf16", "f32"}
# Exact canonical spellings accepted by ktqi_rate_parse() in ktqi_decode.h.
VALID_KTQI_RATES = frozenset("%g" % (m / 16.0) for m in range(2, 129, 2))


def is_compose_file(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith("docker-compose") and name.endswith((".yml", ".yaml"))


def validate_compose_yaml(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        raw = path.read_text(encoding="utf-8")
        data = _load_yaml(raw)
    except (OSError, _SimpleYamlError) as exc:
        return [f"{path}: Docker Compose YAML parse error: {exc}"]
    if not isinstance(data, dict):
        return [f"{path}: Docker Compose top-level value must be a mapping"]
    services = data.get("services")
    if not isinstance(services, dict) or not services:
        errors.append(f"{path}: Docker Compose file must define a non-empty 'services' mapping")
    for prefix in DISALLOWED_MODEL_PATH_PREFIXES:
        if f":{prefix}" in raw or f" {prefix}" in raw:
            # Allow container-internal /opt/radiance paths inside compose mounts and env vars.
            if prefix == "/opt/":
                continue
            errors.append(f"{path}: avoid hardcoded host path prefix {prefix!r} in Docker Compose example")
    return errors


def validate_example_yaml(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        data = _load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, _SimpleYamlError) as exc:
        return [f"{path}: YAML parse error: {exc}"]
    if not isinstance(data, dict):
        return [f"{path}: top-level YAML value must be a mapping"]

    for key in data:
        if key.startswith("x-"):
            continue
        if key not in ALLOWED_TOP_KEYS:
            errors.append(f"{path}: unknown top-level key {key!r}")

    if "server" in data:
        srv = data["server"]
        if not isinstance(srv, dict):
            errors.append(f"{path}: 'server' must be a mapping")
        else:
            for key in srv:
                if key not in ALLOWED_SERVER_KEYS:
                    errors.append(f"{path}: unknown server key {key!r}")
            if "kernels" in srv:
                if not isinstance(srv["kernels"], str):
                    errors.append(f"{path}: 'server.kernels' must be a string")
                else:
                    klist = [k.strip() for k in srv["kernels"].split(",") if k.strip()]
                    if not klist:
                        errors.append(f"{path}: 'server.kernels' must not be empty")
                    for kname in klist:
                        if kname not in KNOWN_KERNELS:
                            errors.append(f"{path}: unknown kernel plugin {kname!r} in server.kernels")
                    if "libr4d" in klist:
                        libr4d_idx = klist.index("libr4d")
                        for delta in KNOWN_DELTA_KERNELS:
                            if delta in klist and klist.index(delta) > libr4d_idx:
                                errors.append(
                                    f"{path}: delta kernel {delta!r} must precede 'libr4d' in server.kernels"
                                )

    if "memory" in data:
        mem = data["memory"]
        if not isinstance(mem, dict):
            errors.append(f"{path}: 'memory' must be a mapping")
        else:
            for key in mem:
                if key not in ALLOWED_MEMORY_KEYS:
                    errors.append(f"{path}: unknown memory key {key!r}")

    def _check_plugin_options(obj, scope: str) -> None:
        if not isinstance(obj, dict):
            errors.append(f"{path}: {scope} must be a mapping")
            return
        for pname, popts in obj.items():
            if not isinstance(popts, dict):
                errors.append(f"{path}: {scope}.{pname} must be a mapping")
                continue
            for okey, oval in popts.items():
                if isinstance(oval, str) and oval.strip().startswith(DISALLOWED_MODEL_PATH_PREFIXES):
                    errors.append(
                        f"{path}: {scope}.{pname}.{okey} must use a placeholder path, got {oval!r}"
                    )

    if "plugin-options" in data:
        _check_plugin_options(data["plugin-options"], "plugin-options")

    if "models" not in data or not isinstance(data["models"], dict) or not data["models"]:
        errors.append(f"{path}: 'models' must be a non-empty mapping")
    else:
        for model_name, mcfg in data["models"].items():
            if not isinstance(mcfg, dict):
                errors.append(f"{path}: models.{model_name} must be a mapping")
                continue
            if "model" not in mcfg and "pool" not in mcfg:
                errors.append(f"{path}: models.{model_name} is missing required 'model' or 'pool' key")
            elif isinstance(mcfg.get("model"), str):
                mval = mcfg["model"].strip()
                if mval.startswith(DISALLOWED_MODEL_PATH_PREFIXES):
                    errors.append(
                        f"{path}: models.{model_name}.model must use a placeholder path "
                        f"(for example /path/to/...), got {mval!r}"
                    )
            for key in mcfg:
                if key not in ALLOWED_MODEL_KEYS:
                    errors.append(f"{path}: models.{model_name}: unknown key {key!r}")
            if "plugin-options" in mcfg:
                _check_plugin_options(mcfg["plugin-options"], f"models.{model_name}.plugin-options")

    return errors


def validate_recipe_file(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{path}: cannot read recipe: {exc}"]

    rule_count = 0
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        rule_count += 1
        fields = line.split()
        if len(fields) < 2:
            errors.append(f"{path}:{no}: expected 'pattern quantizer [key=value ...]'")
            continue
        quant = fields[1]
        if quant not in KNOWN_QUANTIZERS:
            errors.append(f"{path}:{no}: unknown quantizer {quant!r}")
        opts: dict[str, str] = {}
        for tok in fields[2:]:
            if "=" not in tok:
                errors.append(f"{path}:{no}: option {tok!r} is missing '='")
                continue
            k, v = tok.split("=", 1)
            opts[k] = v
        if quant in ("ktqi", "exl3i"):
            if not opts.get("src"):
                errors.append(f"{path}:{no}: {quant} rule requires non-empty src=")
            if opts.get("codebook") != "mad":
                errors.append(f"{path}:{no}: {quant} rule requires codebook=mad")
            unknown = sorted(set(opts) - VALID_KTQI_OPTS)
            if unknown:
                errors.append(f"{path}:{no}: unknown {quant} option(s): {', '.join(unknown)}")
            if "rate" in opts and opts["rate"] not in VALID_KTQI_RATES:
                errors.append(
                    f"{path}:{no}: invalid {quant} rate={opts['rate']!r} "
                    f"(expected canonical 1/8-step value in 0.125..8)"
                )
            if "rows" in opts and opts["rows"] not in ("natural", "r16"):
                errors.append(f"{path}:{no}: invalid {quant} rows={opts['rows']!r}")
            if "strict_stamp" in opts and opts["strict_stamp"] not in ("0", "1"):
                errors.append(f"{path}:{no}: invalid {quant} strict_stamp={opts['strict_stamp']!r}")
        elif quant == "ktq_eblock":
            unknown = sorted(set(opts) - {"exc"})
            if unknown:
                errors.append(f"{path}:{no}: unknown ktq_eblock option(s): {', '.join(unknown)}")
            try:
                exc_ok = 0.0 <= float(opts.get("exc", 0)) <= 1.0
            except ValueError:
                exc_ok = False
            if not exc_ok:
                errors.append(
                    f"{path}:{no}: invalid ktq_eblock exc={opts['exc']!r} (expected a fraction in [0, 1])"
                )
        elif quant == "heph":
            if set(opts) != {"src"} or not opts["src"]:
                errors.append(f"{path}:{no}: a heph rule takes src=DIR and nothing else")
        elif quant == "ktq_hpack":
            unknown = sorted(set(opts) - VALID_KTQ_HPACK_OPTS)
            if unknown:
                errors.append(f"{path}:{no}: unknown ktq_hpack option(s): {', '.join(unknown)}")
            payload = opts.get("payload", "i8")
            if payload not in VALID_KTQ_HPACK_PAYLOADS:
                errors.append(
                    f"{path}:{no}: invalid ktq_hpack payload={payload!r} "
                    "(expected i8, fp8_e4m3, fp8, or bf16)"
                )
            scale = opts.get("scale", "bf16")
            if scale not in VALID_KTQ_HPACK_SCALES:
                errors.append(
                    f"{path}:{no}: invalid ktq_hpack scale={scale!r} (expected bf16 or f32)"
                )
            if "group" in opts:
                try:
                    grp = int(opts["group"])
                except ValueError:
                    errors.append(f"{path}:{no}: invalid ktq_hpack group={opts['group']!r} (expected integer)")
                    grp = None
                if grp is not None:
                    if payload == "bf16" and grp != 0:
                        errors.append(f"{path}:{no}: ktq_hpack group= must be 0 for payload=bf16")
                    elif grp < -1 or (grp == -1 and payload not in ("fp8_e4m3", "fp8")):
                        errors.append(
                            f"{path}:{no}: ktq_hpack group={grp} is unsupported for payload={payload!r}"
                        )
            if "ratio" in opts:
                try:
                    ratio = float(opts["ratio"])
                except ValueError:
                    errors.append(f"{path}:{no}: invalid ktq_hpack ratio={opts['ratio']!r} (expected float)")
                else:
                    if ratio != 0.0 and not (0.0 < ratio <= 1.0):
                        errors.append(
                            f"{path}:{no}: invalid ktq_hpack ratio={opts['ratio']!r} (expected 0 or in (0, 1])"
                        )

    if rule_count == 0:
        errors.append(f"{path}: recipe contains no rules")
    return errors


CHANGELOG_VERSION_RE = re.compile(
    r"^##\s+(?:(Unreleased)|((?:ktq|exl3)-\d+\.\d+\.\d+-r\d+(?:\.\d+)*(?:-[a-z0-9][a-z0-9-]*)?)\s+\((\d{4}-\d{2}-\d{2})\))\s*$"
)
CONTRIBUTOR_LINE_WITH_SUMMARY_RE = re.compile(r"^-\s+\S.*:\s+\S")


def validate_changelog(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{path}: cannot read changelog: {exc}"]

    lines = text.splitlines()
    if not any(line.strip() == "# Changelog" for line in lines[:5]):
        errors.append(f"{path}: missing '# Changelog' top-level heading")

    seen: set[str] = set()
    releases = 0
    in_contributors = False
    first_release_key: str | None = None
    first_release_has_contributors_link = False
    current_release_key: str | None = None
    for no, line in enumerate(lines, 1):
        if line.startswith("## "):
            in_contributors = False
            m = CHANGELOG_VERSION_RE.match(line)
            if not m:
                errors.append(
                    f"{path}:{no}: malformed release heading {line!r} "
                    "(expected '## ktq-<ver>-r<rel> (YYYY-MM-DD)' or '## Unreleased')"
                )
                current_release_key = None
                continue
            key = m.group(1) or m.group(2)
            if key in seen:
                errors.append(f"{path}:{no}: duplicate changelog heading for {key!r}")
            seen.add(key)
            current_release_key = key
            if m.group(2):
                releases += 1
                if first_release_key is None:
                    first_release_key = key
            continue
        if line.startswith("### "):
            in_contributors = line.strip() == "### Contributors"
            continue
        if in_contributors:
            stripped = line.strip()
            if stripped.startswith("- ") and not CONTRIBUTOR_LINE_WITH_SUMMARY_RE.match(stripped):
                errors.append(
                    f"{path}:{no}: contributor entry must include a short contribution summary "
                    f"after ': ' (got {stripped!r})"
                )
            if current_release_key == first_release_key and "CONTRIBUTORS.md" in line:
                first_release_has_contributors_link = True

    if releases == 0:
        errors.append(f"{path}: no versioned release headings found")
    elif first_release_key and not first_release_has_contributors_link:
        errors.append(
            f"{path}: latest release {first_release_key!r} must link CONTRIBUTORS.md "
            "under '### Contributors'"
        )
    return errors


def validate_contributors_doc(path: Path) -> list[str]:
    if not path.is_file():
        return [f"{path}: missing CONTRIBUTORS.md"]
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{path}: cannot read CONTRIBUTORS.md: {exc}"]
    lines = text.splitlines()
    if not any(line.strip() == "# Contributors" for line in lines[:5]):
        return [f"{path}: missing '# Contributors' top-level heading"]
    if not any(line.strip().startswith("- ") for line in lines):
        return [f"{path}: contains no contributor entries"]
    return []


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else REPO_ROOT
    errors: list[str] = []

    example_files = sorted(
        set(root.glob("examples/**/*.yaml")) | set(root.glob("examples/**/*.yml"))
    )
    for path in example_files:
        if is_compose_file(path):
            errs = validate_compose_yaml(path)
            if errs:
                errors.extend(errs)
            else:
                print(f"COMPOSE YAML OK: {path.relative_to(root)}")
            continue
        errs = validate_example_yaml(path)
        if errs:
            errors.extend(errs)
        else:
            print(f"EXAMPLE YAML OK: {path.relative_to(root)}")

    workflow_files = sorted(root.glob(".forgejo/workflows/*.yml"))
    for path in workflow_files:
        try:
            if yaml is not None:
                yaml.safe_load(path.read_text(encoding="utf-8"))
                print(f"WORKFLOW YAML OK: {path.relative_to(root)}")
            else:
                text = path.read_text(encoding="utf-8")
                if not text.strip():
                    raise _SimpleYamlError("empty workflow file")
                print(f"WORKFLOW YAML SKIP (no PyYAML, readable): {path.relative_to(root)}")
        except (OSError, _SimpleYamlError) as exc:
            errors.append(f"{path}: YAML parse error: {exc}")
        except Exception as exc:
            if yaml is not None and isinstance(exc, yaml.YAMLError):
                errors.append(f"{path}: YAML parse error: {exc}")
            else:
                raise

    recipe_files = sorted(root.glob("plugins/ktquant/recipes/*.recipe"))
    for path in recipe_files:
        errs = validate_recipe_file(path)
        if errs:
            errors.extend(errs)
        else:
            print(f"RECIPE OK: {path.relative_to(root)}")

    changelog_path = root / "CHANGELOG.md"
    if changelog_path.is_file():
        errs = validate_changelog(changelog_path)
        if errs:
            errors.extend(errs)
        else:
            print(f"CHANGELOG OK: {changelog_path.relative_to(root)}")

    contributors_path = root / "CONTRIBUTORS.md"
    errs = validate_contributors_doc(contributors_path)
    if errs:
        errors.extend(errs)
    else:
        print(f"CONTRIBUTORS OK: {contributors_path.relative_to(root)}")

    bench_yaml_files = sorted(
        set(root.glob("benchmarks/templates/*.yaml"))
        | set(root.glob("benchmarks/releases/*/*/serve.yaml"))
    )
    for path in bench_yaml_files:
        errs = validate_example_yaml(path)
        if errs:
            errors.extend(errs)
        else:
            print(f"BENCHMARK YAML OK: {path.relative_to(root)}")

    if (root / "benchmarks" / "templates" / "matrix.json").is_file():
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import run_release_bb

        errs = run_release_bb.validate_benchmarks_tree(root)
        if errs:
            errors.extend(errs)
        else:
            print("BENCHMARKS MATRIX OK: benchmarks/templates/matrix.json")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"CI CONFIG CHECK OK: {len(example_files)} example(s), "
        f"{len(bench_yaml_files)} benchmark template(s), "
        f"{len(workflow_files)} workflow(s), {len(recipe_files)} recipe(s)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
