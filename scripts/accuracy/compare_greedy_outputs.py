#!/usr/bin/env python3
"""Compare two dump_greedy_outputs.py JSON files prompt by prompt."""
import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
diff = 0
for prompt in a:
    ta = a[prompt]
    tb = b.get(prompt)
    if ta != tb:
        diff += 1
        print(f"DIFF {prompt!r}")
        print(f"  A: {ta[:160]!r}")
        shown = None if tb is None else tb[:160]
        print(f"  B: {shown!r}")
print(f"\n{diff}/{len(a)} prompts differ")
