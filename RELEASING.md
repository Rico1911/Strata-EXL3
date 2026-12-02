# Release process

Public main is a curated Windows-first source preview. Private research, machine paths, credentials, raw private logs, agents, model weights and private Git history are not mirrored.

1. Select exact validated changes and dependencies. Verify the public base, source provenance and licenses, then export only reviewed files. Record scope, limitations, negative results, and reproducible evidence in the changelog.
2. Scan the delta for secrets, private identifiers and incompatible code. Open a release PR; require the protected branch's release-review status, host-tests and both native compile checks. Auto-merge may run only after all required checks pass; no bypass.
3. The Windows native compile candidates workflow builds gfx1201 HIP and SM86 CUDA on GitHub-hosted Windows runners with pinned vendor SDKs. It publishes only short-lived compile-only CI artifacts; matching runtimes are required. Compilation is not inference validation.
4. For a source alpha after PR approval and merge, dispatch **Source alpha release** on main with a version such as v0.1.0-alpha.1. It reruns host regressions at that commit, checks the main SHA, archives only tracked source, generates SHA-256 checksums and creates a draft prerelease. Review the draft, exact target, assets and notes before publishing.
5. For a future binary release, require reproducible Windows builds of the exact approved commit, dependency/redistribution-license review, actual target-GPU model parity, resource and stability tests, sanitized benchmark receipts, and signed or checksummed archives. Publish binaries only after manual acceptance. There is deliberately no automatic promotion from compile-only CI or the private lab to public binaries.

Version plan: v0.1.x source alpha for the verified basis; v0.2.x experimental native heterogeneous GPU integration only after its scope is reviewed; C6 triple execution and long-context acceptance are later validation milestones, not promises.

Public CI never uses the private desktop, a privileged runner, or private credentials.
