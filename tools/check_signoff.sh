#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check that every commit in BASE..HEAD is signed off by its author (Developer Certificate of Origin).
set -euo pipefail
base=${1:?usage: tools/check_signoff.sh BASE [HEAD]}
head=${2:-HEAD}

commits=$(git rev-list --no-merges "$base..$head")
bad=0
for c in $commits; do
    email=$(git show -s --format=%ae "$c")
    signers=$(git show -s --format='%(trailers:key=Signed-off-by,valueonly)' "$c")
    if ! grep -qiF -- "<$email>" <<<"$signers"; then
        echo "not signed off by its author: $(git show -s --format='%h %s' "$c")" >&2
        bad=1
    fi
done
if ((bad)); then
    echo "Fix it with: git rebase --signoff $base   (see CONTRIBUTING.md)" >&2
fi
exit "$bad"
