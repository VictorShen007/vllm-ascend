"""Decode 输出正确性检查：16 并发 completion，greedy，检查首都答案。

用于验证 VLLM_STEP5_GRAPH_REPLAY_SYNC=0 等实验配置是否出现输出退化。
用法: python3 decode_output_check.py [--port 8321] [--tokens 32]
"""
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
ap.add_argument("--port", type=int, default=8321)
ap.add_argument("--tokens", type=int, default=32)
args = ap.parse_args()
BASE = f"http://127.0.0.1:{args.port}"


def ask(case):
    country, capital = case
    prompt = f"The capital of {country} is"
    body = json.dumps({
        "model": "step5-preview-b", "prompt": prompt, "temperature": 0,
        "max_tokens": args.tokens,
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    text = out["choices"][0].get("text", "")
    ok = capital.lower() in text.lower()
    return country, capital, ok, text.replace("\n", " ")[:80]


with ThreadPoolExecutor(max_workers=len(CASES)) as ex:
    results = list(ex.map(ask, CASES))

passed = 0
for country, capital, ok, text in results:
    passed += int(ok)
    print(f"{'OK ' if ok else 'BAD'} {country:<12} want={capital:<12} got={text!r}")

print(f"\n[check] {passed}/{len(results)} contain expected capital")
raise SystemExit(0 if passed == len(results) else 1)
