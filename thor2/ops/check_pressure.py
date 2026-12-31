"""Verify replay coverage and compare exact seed 99 windows with Torch 2.9."""
from pathlib import Path
import re
from statistics import mean
import sys


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def samples(block):
    pairs = re.findall(r"Dispatch \+ combine bandwidth: ([\d.]+) GB/s, avg_t=([\d.]+) us", block)
    check(len(pairs) == 8 * 21, f"Expected 168 samples, got {len(pairs)}")
    return [mean(map(float, column)) for column in zip(*pairs)]


def read(node, prefix, mode, digest):
    file = Path(f"logs/node{node}/logs/{prefix}-{mode}.log")
    check(file.with_suffix(".exit").read_text().strip() == "0", file)
    text = file.read_text()
    check(re.findall(r"Extension check OK .*? ([a-f0-9]{64})", text) == [digest], file)
    check(not re.search(r"LOWL_HASH_MISMATCH|TIMEOUT at|Traceback \(", text), file)
    return text


def main(prefix):
    first = Path(f"logs/node1/logs/{prefix}-history.log").read_text()
    digest, = re.findall(r"Extension check OK .*? ([a-f0-9]{64})", first)
    seeds = (35, 71, 99)
    print("## 压测回归\n")
    print(f"本轮使用的扩展 SHA-256 为 `{digest}`。\n")
    print("每个种子执行一次参考计算和 20 次复验。带宽和耗时取每端 8 个 rank 的 21 次 D+C 均值，"
          "不含种子循环前的预热测试。旧版仅用可逐轮核对的 seed 99 原始日志。\n")
    print("| 节点 | 种子 | 一致的 rank 数 | GB/s | µs | 2.9.0 GB/s | 2.9.0 µs |")
    print("|---|---|---|---:|---:|---:|---:|")
    for node in (1, 2):
        base = Path(f"logs/node{node}")
        history = read(node, prefix, "history", digest)
        parts = re.split(r"Testing with seed (\d+) \.\.\.", history)
        check(list(map(int, parts[1::2])) == list(seeds), parts[1::2])
        check(history.count("全部正确性测试完成") == 8 * (1 + 21 * len(seeds)), base)
        for seed, block in zip(seeds, parts[2::2]):
            # The node leader can print the next seed before another rank's
            # previous completion marker reaches stdout. Markers carry a seed
            # ID, but timing rows do not, so verify each timing window as well.
            ranks = sorted(map(int, re.findall(rf"LOWL_SEED_PASS rank=(\d+) seed={seed} runs=21 trace=True", history)))
            check(ranks == list(range((node-1)*8, node*8)), (base, seed, ranks))
            timing = re.findall(r"\[rank (\d+)\] Dispatch \+ combine bandwidth", block)
            check(all(timing.count(str(r)) == 21 for r in ranks), (base, seed, "incomplete timings"))
            rate, us = samples(block)
            old = "— | —"
            if seed == 99:
                ref = Path(f"logs/torch29/node{node-1}_dual8_lowl_pressure_seed99.log").read_text()
                check(ref.count("全部正确性测试完成") == 176, "Incomplete reference")
                old_rate, old_us = samples(ref.split("Testing with seed 99 ...")[1])
                check(rate > old_rate and us < old_us, "Seed 99 regression")
                old = f"{old_rate:.2f} | {old_us:.2f}"
            print(f"| {node} | {seed} | 8/8 | {rate:.2f} | {us:.2f} | {old} |")
        normal = read(node, prefix, "norm-pressure", digest)
        hashes = re.findall(r"seed=0 repeat=(\d+) current_hash=(-?\d+) ref_hash=(-?\d+)", normal)
        check([int(i) for i, _, _ in hashes] == list(range(1, 21)), base)
        check(all(a == b for _, a, b in hashes) and len({b for _, _, b in hashes}) == 1, base)
    print("\n双机高吞吐 seed 0 在两端均完成 20/20 次哈希复核。")


if __name__ == "__main__":
    main(sys.argv[1])
