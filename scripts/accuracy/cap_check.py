#!/usr/bin/env python3
"""Capital check with configurable concurrency (graph-mode isolation tests)."""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CASES = [
    ("China", "Beijing"), ("France", "Paris"), ("Japan", "Tokyo"),
    ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Canada", "Ottawa"),
    ("Brazil", "Brasilia"), ("India", "New Delhi"), ("Australia", "Canberra"),
    ("Mexico", "Mexico City"), ("South Korea", "Seoul"), ("Turkey", "Ankara"),
    ("Argentina", "Buenos Aires"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--tokens", type=int, default=32)
ap.add_argument("--n", type=int, default=16)
args = ap.parse_args()
BASE = f"http://127.0.0.1:{args.port}"


def ask(case):
    country, capital = case
    body = json.dumps({
        "model": "step5-preview-b",
        "prompt": f"The capital of {country} is",
        "temperature": 0,
        "max_tokens": args.tokens,
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    text = out["choices"][0].get("text", "")
    return country, capital, capital.lower() in text.lower(), text.replace("\n", " ")[:80]


with ThreadPoolExecutor(max_workers=args.n) as ex:
    results = list(ex.map(ask, CASES[: args.n]))

passed = 0
for country, capital, ok, text in results:
    passed += int(ok)
    print(f"{'OK ' if ok else 'BAD'} {country:<12} want={capital:<12} got={text!r}")
print(f"\n[check] n={args.n} {passed}/{len(results)} contain expected capital")
raise SystemExit(0 if passed == len(results) else 1)
