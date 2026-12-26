#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark a running Talon server (standard library only).

Start `talon serve` first, then:

    python3 benchmarks/bench.py --url http://127.0.0.1:8081 --repeat 3 --csv results.csv

Talon returns `timings` with every answer. llama.cpp's server uses the same names, so it can be measured with the
same script; other servers only get the wall time.
"""
import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

FIELDS = ["prompt", "run", "wall_s", "prompt_tokens", "generated_tokens", "prompt_tok_s", "generation_tok_s",
          "drafted", "accepted"]


def ask(url, content, max_tokens, timeout):
    body = json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                       "temperature": 0, "cache_prompt": False}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        answer = json.load(r)
    return time.perf_counter() - start, answer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8081")
    ap.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.jsonl"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--csv", type=Path, help="also write one row per request to this file")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be at least 1")

    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    ask(args.url, "Hello", 4, args.timeout)  # warm-up, not counted
    rows = []
    for run in range(1, args.repeat + 1):
        for p in prompts:
            wall, answer = ask(args.url, p["content"], args.max_tokens, args.timeout)
            t, u = answer.get("timings", {}), answer.get("usage", {})
            rows.append(dict(zip(FIELDS, [
                p["name"], run, round(wall, 3), u.get("prompt_tokens"), u.get("completion_tokens"),
                round(t.get("prompt_per_second", 0), 1), round(t.get("predicted_per_second", 0), 2),
                t.get("draft_n", 0), t.get("draft_n_accepted", 0)])))
            print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    print("| Prompt | Prompt tokens | Generated | Prompt (tok/s) | Generation (tok/s) | Wall time, median (s) |")
    print("|:---|---:|---:|---:|---:|---:|")
    for p in prompts:
        r = [x for x in rows if x["prompt"] == p["name"]]
        med = {k: statistics.median(x[k] or 0 for x in r) for k in FIELDS[2:]}
        print(f"| {p['name']} | {med['prompt_tokens']:.0f} | {med['generated_tokens']:.0f} | "
              f"{med['prompt_tok_s']:.1f} | {med['generation_tok_s']:.1f} | {med['wall_s']:.2f} |")
    drafted = sum(x["drafted"] for x in rows)
    if drafted:
        print(f"\nDrafts accepted: {100 * sum(x['accepted'] for x in rows) / drafted:.0f} % of {drafted}")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
