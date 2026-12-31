"""Summarize raw logs collected from /work on both servers. Never infer pass from a partial log."""
import argparse
import json
from pathlib import Path
import re
import statistics

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path, nargs="?", default=Path("logs"))
args = parser.parse_args()
out = {}
for case in ("intra", "lli", "lowl", "norm", "manager", "history", "norm-pressure", "full"):
    for node in ("node1", "node2"):
        base = args.root / node / "logs"
        name = base / (case + ".log")
        if case == "manager" and (base / "manager2.log").exists():
            name = base / "manager2.log"
        if not name.exists():
            continue
        s = name.read_text(errors="replace")
        status = name.with_suffix(".exit")
        row = {"exit": int(status.read_text()) if status.exists() else None}
        row["mismatches"] = s.count("LOWL_HASH_MISMATCH")
        if case in ("lli","lowl","history","full"):
            data = re.findall(r"Dispatch \+ combine bandwidth: ([.\d]+) GB/s, avg_t=([.\d]+)", s)
            row["completed_rank_checks"] = s.count("全部正确性测试完成")
            row["rank_measurements"] = len(data)
            if data:
                row["GB/s"], row["us"] = [round(statistics.mean(map(float, x)), 3)
                                          for x in zip(*data)]
            if case in ("history","full"):
                pairs = re.findall(r"LOWL_SEED_PASS rank=(\d+) seed=(\d+) runs=21 trace=True", s)
                start = 0 if node == "node1" else 8
                ranks = set(range(start, start+8))
                seeds = [35,71] if case == "history" else range(100)
                row["seeds_ok"] = [i for i in seeds if {int(r) for r,seed in pairs if int(seed)==i} == ranks]
        elif case == "manager":
            row["ranks"] = sorted(map(int, re.findall(r"DeepEPLLAll2AllManager PASS rank=(\d+)", s)))
        else:
            row["correctness"] = s.count(" passed")
            row["best"] = re.findall(r"\[tuning\] Best [^\n]+", s)
            row["tuning"] = s.count("[tuning] SMs")
            if case == "norm-pressure":
                row["matched_hashes"] = sum(x == y for x,y in re.findall(r"current_hash=(-?\d+) ref_hash=(-?\d+)", s))
        out[f"{case}/{node}"] = row
print(json.dumps(out, indent=2))
