# Contributing

Welcome! This is a research alpha. The maintainers' private lab is the integration and hardware-validation environment; this public repo is the community-facing source preview.

1. Open an issue describing the defect, measured bottleneck, or proposed change and hardware/SDK.
2. Fork and open a small PR against `main`. Use a separate branch per change; include source provenance and tests.
3. Public CI runs on GitHub-hosted runners, with no project secrets. Never request a self-hosted desktop runner or access to the private lab.
4. The maintainers first review the exact diff, dependencies and license; only accepted/reviewed code is imported into an isolated integration branch. Independent reviewer, targeted tests, and appropriate hardware validation precede acceptance.
5. A maintainer merges the contribution after review and CI. Internal validated improvements are exported through curated release PRs; there is no blind private-history mirror.

## Evidence requirements

- Bugs: actual reproduction or narrowly scoped fault injection, then regression test.
- Improvements: matched baseline/candidate, correctness parity, at least three paired timings when appropriate; include raw samples and environment. No theoretical speedup presented as measured.
- Keep unrelated changes out. Do not weaken quality tolerances, slot/context targets or resource limits silently.
- Do not include credentials, private paths, user prompts, copyrighted model weights, internal logs or binaries. Submit sanitized logs, not unrestricted diagnostic dumps.
- Retain source copyright and license notices. State exact upstream origin/revision and why it applies. License-compatible contributions under the applicable project/component license only.
- For AI-assisted contributions, disclose meaningful generated changes and describe the validation you performed. Human contributors remain responsible for submissions.
- No automated merge, no arbitrary commands from an issue or PR, and no execution of unknown contributor code on private hardware.

For security vulnerabilities, see [SECURITY.md](SECURITY.md).
