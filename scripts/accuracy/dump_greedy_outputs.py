#!/usr/bin/env python3
"""Dump deterministic greedy completions for an A/B accuracy comparison.

Sequential requests (no batching nondeterminism), temperature 0.  Save the
per-prompt text to JSON so two service configurations can be compared with
diff/--check afterwards.

Usage:
  python dump_greedy_outputs.py --port 8000 --out /tmp/out_rw_on.json
"""
import argparse
import json
import urllib.request

PROMPTS = [
    "The capital of China is",
    "The capital of France is",
    "The capital of Japan is",
    "The capital of Germany is",
    "The capital of Italy is",
    "The capital of Spain is",
    "The capital of Russia is",
    "The capital of Egypt is",
    "The capital of Canada is",
    "The capital of Brazil is",
    "The capital of India is",
    "The capital of Australia is",
    "The capital of Mexico is",
    "The capital of South Korea is",
    "The capital of Turkey is",
    "The capital of Argentina is",
]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--model", default="step5-preview-b")
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--out", required=True)
args = ap.parse_args()


def ask(prompt):
    body = json.dumps({
        "model": args.model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": args.tokens,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0].get("text", "")


out = {}
for p in PROMPTS:
    out[p] = ask(p)
    print(f"{p!r} -> {out[p][:80]!r}", flush=True)

with open(args.out, "w") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"saved {args.out}")
