#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The checks to run before every pull request. CI also builds and tests for aarch64.
set -euo pipefail
cd "$(dirname "$0")/.."

missing=$(find src tools benchmarks -type f \( -name '*.rs' -o -name '*.py' -o -name '*.sh' \) \
    -exec grep -L 'SPDX-License-Identifier:' {} +) || true
if [[ -n $missing ]]; then
    printf 'missing SPDX-License-Identifier header:\n%s\n' "$missing" >&2
    exit 1
fi
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
