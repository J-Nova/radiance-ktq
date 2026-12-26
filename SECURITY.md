# Security Policy

## Supported Release Lines

| Release Line | Radiance Base | Plugin ABI | Status |
|---|---|---|---|
| `ktq-2.13.0-r*` | Radiance `v2.13.0` | ABI 53 | Supported |
| `ktq-2.12.x-r*` | Radiance `v2.12.x` | ABI 52 | End of life |
| `ktq-2.11.0-r*` | Radiance `v2.11.0` | ABI 52 | End of life |
| `ktq-2.10.0-r*` | Radiance `v2.10.0` | ABI 51 | End of life |
| `ktq-2.9.0-r*` | Radiance `v2.9.0` | ABI 50 | End of life |
| `ktq-2.8.0-r*` | Radiance `v2.8.0` | ABI 49 | End of life |
| `ktq-2.7.0-r*` | Radiance `v2.7.0` | ABI 49 | End of life |
| `ktq-2.6.0-r*` | Radiance `v2.6.0` | ABI 48 | End of life |
| `exl3-2.5.0-r*` | Radiance `v2.5.0` | ABI 47 | End of life |
| `exl3-2.4.1-r*` | Radiance `v2.4.1` | ABI 46 | End of life |

Only the latest release on the active `ktq-2.13.0-r*` line receives security fixes and updated prebuilt binaries.

## Reporting a Vulnerability

Do not open a public issue or pull request for an unpatched security vulnerability.

To report a security issue privately:

1. Contact the repository maintainer (`@keptn42`) directly on `git.radiance.stilldeadco.de` or via the project contact channel listed on the maintainer profile.
2. Include the affected release tag or commit SHA, the Radiance base version, a clear description of the impact, and minimal reproduction steps (for example a malformed `.rad` header, recipe input, or plugin call).

## Response Expectations

- **Initial acknowledgement:** within 5 business days.
- **Triage and remediation plan:** within 14 days for confirmed vulnerabilities in supported release lines.
- **Coordinated disclosure:** We release fixes as a patch tag on the active release line and credit the reporter in release notes (unless the reporter requests anonymity).

## Scope

In scope:

- Out-of-tree plugin binary safety (`ktqi.so`, `ktqquant.so`, architecture plugins, and `libr4d_*` delta plugins), including bounds checks on container metadata, tensor dimensions, and untrusted `.rad` headers.
- Conversion, recipe validation, and packaging scripts under `tools/` and `install.sh`.

Out of scope:

- Vulnerabilities in upstream [Radiance](https://git.radiance.stilldeadco.de/radiance/radiance-ro) core engine code (report those upstream).
- Model output safety or alignment behavior of quantized third-party LLM checkpoints.
