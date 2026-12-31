"""Require all synchronous ranks to finish exact round trips with one extension."""
from pathlib import Path
import re
import sys

root = Path("logs")
prefix = sys.argv[1]
digests = set()
for case in ("lowl-sync-intra", "lowl-sync"):
    for n in (1, 2):
        stem = root / f"node{n}" / "logs" / f"{prefix}-{case}"
        if stem.with_suffix(".exit").read_text().strip() != "0":
            raise SystemExit(f"Nonzero exit for {stem}")
        text = stem.with_suffix(".log").read_text()
        sha, = re.findall(r"Extension check OK .*? ([0-9a-f]{64})", text)
        digests.add(sha)
        ranks = sorted(map(int, re.findall(r"SYNC_PASS rank=(\d+) iterations=18", text)))
        start = 0 if case == "lowl-sync-intra" else 8 * (n - 1)
        if ranks != list(range(start, start + 8)):
            raise SystemExit(f"Incomplete ranks for {stem}: {ranks}")
        print(f"{case} node{n} 8 ranks x 18 exact round trips passed")
if len(digests) != 1:
    raise SystemExit("Different extensions loaded")
print("SHA-256", digests.pop())
