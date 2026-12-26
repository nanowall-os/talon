# Releasing

For maintainers. Versions follow [Semantic Versioning](https://semver.org). Before 1.0, a minor version may change the command line,
environment variables or API.

1. Run the [hardware checks](../CONTRIBUTING.md#hardware-checks) on a board, and the [benchmark](../benchmarks/README.md).
2. Update `version` in `Cargo.toml`, then run `cargo check` so that `Cargo.lock` follows.
3. In `CHANGELOG.md`, move the entries from *Unreleased* to the new version with today's date.
4. Merge that change through a pull request.
5. Tag the merge commit and push the tag:

   ```bash
   git tag -s v0.2.0 -m "Talon 0.2.0"
   git push origin v0.2.0
   ```

The [release workflow](../.github/workflows/release.yml) checks that the tag matches `Cargo.toml`, tests and builds the aarch64 binary,
and publishes an archive with a SHA-256 checksum and a build provenance attestation. Tags with a suffix, such as
`v0.2.0-rc.1`, become pre-releases.

Never move or reuse a published tag. If a release is broken, publish a new patch version.
