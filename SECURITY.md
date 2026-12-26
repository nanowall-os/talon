# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use
[Report a vulnerability](https://github.com/nanowall-os/talon/security/advisories/new) on GitHub. Include the version (`talon --version`), the
board, the steps to reproduce and the impact you see.

We aim to answer within a week, keep you informed, and agree on a publication date with you. You will be credited in
the advisory unless you prefer otherwise.

## Supported versions

Fixes go into the latest release. Before 1.0 there are no older maintained branches.

## Scope

Examples of what counts as a vulnerability:

- memory corruption or a crash caused by an HTTP request;
- memory corruption caused by a model file;
- a way to make the server listen on more than the loopback interface;
- a problem in the release workflow or the published archives.

These do not count:

- wrong, harmful or manipulated text from a model. Treat model output as untrusted input;
- a way around the [read-only guard](docs/api.md#read-only-guard), which is a convenience and not a security boundary;
- slow answers to long prompts;
- bugs in the kernel driver. Report those to the kernel vendor, but do tell us if Talon can avoid them.

## Deployment

- The server has **no authentication** and no TLS, and listens on `127.0.0.1`. Any local process can use it. If you put a proxy in
  front, add authentication and limits there.
- Run Talon as an ordinary user in the `render` group, not as root. That group gives access to the NPU driver, so
  give it to trusted accounts only.
- Load models from sources you trust, and check their checksums.
- Verify downloads with the published SHA-256 file and the provenance attestation:

  ```bash
  gh attestation verify talon-0.1.0-aarch64-unknown-linux-gnu.tar.gz --repo nanowall-os/talon
  ```
