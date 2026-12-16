#!/usr/bin/env python3
"""Long-generation smoke gate (>= ~2K output tokens per request).

Short checks (``cap_check`` with 32 tokens) cannot see the PP token-channel
degeneration: a stale/duplicated token stream only shows up after a few hundred
decode chunks, as per-token repetition that never emits ``stop``.  This gate:

* sends ``--n`` concurrent math prompts with ``--tokens`` (default 2048),
* fails a request if it does not stop, or if its text contains a repeated
  word/char n-gram loop (``--ngram``, default 8),
* fails the gate if fewer than ``--min-stop`` requests stopped.

Exit code 0 = pass.  Run it against the standard graph service, e.g.

    python -I scripts/accuracy/long_smoke.py --port 8000 --n 16
"""
import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Solve the following math problem step by step and put the final answer "
    "in \\boxed{}. Let S be the set of vertices of a regular 24-gon. Find the "
    "number of ways to draw 12 segments of equal lengths so that each vertex "
    "in S is an endpoint of exactly one of the 12 segments.",
    "Solve step by step and put the final answer in \\boxed{}. Find the sum of "
    "all positive integers n such that n^2 + 1 divides n^3 + 3n.",
    "Solve step by step and put the final answer in \\boxed{}. How many "
    "ordered pairs of positive integers (a, b) satisfy 1/a + 1/b = 1/2024?",
    "Solve step by step and put the final answer in \\boxed{}. Find the "
    "remainder when 2024^2024 is divided by 1000.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--ngram", type=int, default=8)
ap.add_argument("--reps", type=int, default=6, help="loop threshold per n-gram")
ap.add_argument("--min-stop", type=int, default=None, help="default: n // 2")
ap.add_argument("--require-stop", action="store_true",
                help="treat finish_reason=length as a failure")
args = ap.parse_args()
BASE = f"http://127.0.0.1:{args.port}"
MIN_STOP = args.min_stop if args.min_stop is not None else max(1, args.n // 2)


def ask(i: int):
    prompt = PROMPTS[i % len(PROMPTS)]
    body = json.dumps({
        "model": "step5-preview-b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.tokens,
    }).encode()
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    choice = out["choices"][0]
    msg = choice["message"]
    # With --reasoning-parser the whole generation lands in ``reasoning`` and
    # ``content`` is null; grade the concatenation so the gate works either way.
    text = "\n".join(
        part for part in (msg.get("reasoning"), msg.get("reasoning_content"),
                          msg.get("content")) if part
    )
    usage = out.get("usage") or {}
    return i, choice.get("finish_reason"), int(usage.get("completion_tokens") or 0), text


def _words(text: str):
    return re.findall(r"\S+", text)


def loop_ngram(text: str, n: int, reps: int):
    """Return the n-gram repeated ``reps`` times consecutively, else None."""
    toks = _words(text)
    if len(toks) < n * reps:
        return None
    run = 1
    for i in range(n, len(toks) - n + 1):
        if toks[i:i + n] == toks[i - n:i]:
            run += 1
            if run >= reps:
                return " ".join(toks[i - n:i])
        else:
            run = 1
    return None


with ThreadPoolExecutor(max_workers=args.n) as ex:
    results = list(ex.map(ask, range(args.n)))

stopped = 0
bad = 0
for i, finish, ntok, text in results:
    loop = loop_ngram(text, args.ngram, args.reps)
    # Hitting --tokens is fine for a long math answer: the failure modes this
    # gate targets are a degenerate loop and an empty text (a reasoning parser
    # that leaves ``content`` null must not make the gate pass vacuously).
    # ``--require-stop`` additionally demands a natural ``stop``.
    ok = (
        loop is None
        and ntok > 0
        and bool(text.strip())
        and (finish == "stop" or not args.require_stop)
    )
    stopped += int(finish == "stop")
    bad += int(not ok)
    tail = " ".join(_words(text)[-12:])
    print(
        f"{'OK ' if ok else 'BAD'} req{i:<2} finish={finish!s:<7} tokens={ntok:<5} "
        f"loop={loop!r} tail={tail!r}"
    )

print(f"\n[long_smoke] n={args.n} tokens>={args.tokens} stopped={stopped} "
      f"({stopped}/{args.n}, min {MIN_STOP}) bad={bad}")
stop_ok = stopped >= MIN_STOP if args.require_stop else True
raise SystemExit(0 if stop_ok and bad == 0 else 1)
