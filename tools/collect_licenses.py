#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print the licence texts of every crate linked into Talon (used for release archives).

Usage: python3 tools/collect_licenses.py [TARGET] > THIRD_PARTY_LICENSES.txt
"""
import json
import subprocess
import sys
from pathlib import Path

target = sys.argv[1] if len(sys.argv) > 1 else "aarch64-unknown-linux-gnu"
meta = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target]))
packages = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}

# Follow normal dependencies only: build and dev dependencies are not in the binary.
linked, todo = set(), [meta["resolve"]["root"]]
while todo:
    node = todo.pop()
    if node in linked:
        continue
    linked.add(node)
    todo += [d["pkg"] for d in nodes[node]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
linked.discard(meta["resolve"]["root"])

for p in sorted((packages[i] for i in linked), key=lambda p: (p["name"], p["version"])):
    print("=" * 80)
    print(f"{p['name']} {p['version']}  ({p['license']})")
    print(p.get("repository") or "")
    files = sorted(f for f in Path(p["manifest_path"]).parent.iterdir() if f.is_file()
                   and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE")))
    if not files:
        print(f"\n(no licence file in the crate; authors: {', '.join(p['authors']) or 'not listed'})")
    for f in files:
        print(f"\n--- {f.name} ---\n{f.read_text(errors='replace').strip()}")
    print()
