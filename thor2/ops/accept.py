"""Compare complete, checksum-identified DeepEP runs with both Torch 2.9 nodes."""
import argparse
from pathlib import Path
import re
from statistics import mean, median


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def measure(path, mode, digests=None):
    text = path.read_text()
    if digests is not None:
        require(path.with_suffix(".exit").read_text().strip() == "0", path)
        match = re.search(r"Extension check OK .*? ([a-f0-9]{64})", text)
        require(match, f"Missing extension checksum in {path}")
        digests.add(match[1])
    if mode in ("norm", "lowl"):
        links = re.findall(r"HCU Device id: (\d+) closest NIC id: (\d+) name: bnxt_re(\d+)", text)
        require(set(links) == {(str(i),) * 3 for i in range(8)}, f"Topology differs in {path}")
    require(not re.search(r"LOWL_HASH_MISMATCH|TIMEOUT at|Traceback \(", text), path)
    dual = mode in ("norm", "lowl")
    group = "双机" if dual else "单机"
    values = {}
    if mode in ("intranode", "norm"):
        require("num_tokens=4096, hidden=7168" in text and "num_topk=8" in text, path)
        require(text.count(" passed") == (32 if dual else 24), path)
        require(text.count("[tuning] SMs") == (102 if dual else 49), path)
        layout = re.findall(r"\[layout\] Kernel performance: ([\d.]+) ms", text)
        require(len(layout) == 1, path)
        values[f"{group} Layout", "µs"] = float(layout[0]) * 1000
        rows = re.findall(r"\[tuning\] Best (.*)", text)
        require(len(rows) == 3, path)
        for name, row in zip(("FP8 Dispatch", "BF16 Dispatch", "Combine"), rows):
            require(("SMs 24," if dual else "SMs 60,") in row, path)
            require(name.split()[0].lower() in row.lower(), path)
            pairs = re.findall(r"([\d.]+) GB/s \((RDMA|NVL)\)", row)
            require(len(pairs) == (2 if dual else 1), path)
            for rate, link in pairs:
                values[f"{group} {name} {link}", "GB/s"] = float(rate)
    else:
        require("num_topk=8 num_experts=256 num_tokens=128" in text, path)
        require(f"enable_ll_layered_opt={dual}" in text, path)
        require(text.count("全部正确性测试完成") == 8, path)
        for op in ("Dispatch + combine", "Dispatch", "Combine"):
            pairs = re.findall(re.escape(op) + r" bandwidth: ([\d.]+) GB/s, avg_t=([\d.]+) us", text)
            require(len(pairs) == 8, f"{op} incomplete in {path}")
            name = "D+C" if "+" in op else op
            for unit, samples in zip(("GB/s", "µs"), zip(*pairs)):
                values[f"{group}低延迟 {name}", unit] = mean(map(float, samples))
    return values


def matched_chunks(old, runs):
    """Read each operation's tuning section independently, even for equal chunk sizes."""
    def sections(path):
        text = path.read_text()
        rows = re.split(r"\[tuning\] Best ([^\n]+)", text)
        require(len(rows) == 7, path)
        return list(zip(rows[::2], rows[1::2]))

    def config(line):
        return re.search(r"SMs \d+, NVL chunk \d+(?:, RDMA chunk \d+)?", line)[0]

    def rate(line):
        return float(re.search(r"([\d.]+) GB/s", line)[1])

    by_run = [sections(path) for path in runs]
    for i, (section, best) in enumerate(sections(old)):
        args = config(best)
        values = []
        for parts in by_run:
            lines = re.findall(r"\[tuning\] (" + re.escape(args) + r":[^\n]+)", parts[i][0])
            require(len(lines) == 1, (args, old, i))
            values.append(rate(lines[0]))
        yield ("FP8 Dispatch", "BF16 Dispatch", "Combine")[i], args, rate(best), values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="log prefixes, one per complete suite")
    parser.add_argument("--root", type=Path, default=Path("logs"))
    opts = parser.parse_args()
    require(len(set(opts.runs)) == len(opts.runs), "Repeated log prefix")
    root = opts.root
    digests = set()
    nodes = []
    fixed = []
    for n in (1, 2):
        reference = {}
        measured = {prefix: {} for prefix in opts.runs}
        for mode, old in (("intranode", f"server{n}_intranode"),
                          ("norm", f"node{n-1}_dual8_norm"),
                          ("lowl-intra", f"server{n}_lowl-intra"),
                          ("lowl", f"node{n-1}_dual8_lowl")):
            reference.update(measure(root / "torch29" / f"{old}.log", mode))
            if mode in ("intranode", "norm"):
                paths = [root / f"node{n}" / "logs" / f"{p}-{mode}.log" for p in measured]
                for name, args, rate, samples in matched_chunks(root / "torch29" / f"{old}.log", paths):
                    fixed.append((n, "单机 NVL" if mode == "intranode" else "双机 RDMA", name, args, rate, samples))
            for prefix in measured:
                path = root / f"node{n}" / "logs" / f"{prefix}-{mode}.log"
                measured[prefix].update(measure(path, mode, digests))
        require(len(reference) == 23, "Expected 23 metrics")
        nodes.append((reference, measured))
    require(len(digests) == 1, "Multiple extensions in the same comparison")
    print("# DeepEP 双节点逐项验收\n")
    print(f"日志前缀为 {', '.join(opts.runs)}。扩展 SHA-256 为 `{digests.pop()}`。\n")
    print("基线使用 logs/torch29 下的原始日志。单机每台独立运行 8 卡，双机使用 16 卡。"
          "高吞吐按各节点完整调优的最优带宽统计，低延迟按各节点 8 个 rank 取均值。"
          "多轮以每台机器的中位数比较，汇总列取两端均值。带宽越高越好，耗时越低越好。"
          "两个节点均严格优于基线才算通过。末列统计每轮两端全部通过的次数。\n")
    print("| 指标 | 单位 | 2.9.0 | 优化版 | 变化 | 节点 1 基线 → 新版 | 节点 2 基线 → 新版 | 通过轮次 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    passed = 0
    for key in nodes[0][0]:
        name, unit = key
        sign = -1 if unit == "µs" else 1
        a = [ref[key] for ref, _ in nodes]
        b = [median(run[key] for run in data.values()) for _, data in nodes]
        ok = all(sign*(y-x) > 0 for x, y in zip(a, b))
        passed += ok
        wins = sum(all(sign*(runs[p][key]-ref[key]) > 0 for ref, runs in nodes) for p in opts.runs)
        print(f"| {name}{'' if ok else '（未过）'} | {unit} | {mean(a):.2f} | {mean(b):.2f} | "
              f"{100*(mean(b)/mean(a)-1):+.1f}% | {a[0]:.2f} → {b[0]:.2f} | "
              f"{a[1]:.2f} → {b[1]:.2f} | {wins}/{len(opts.runs)} |")
    print(f"\n两端均超过基线的指标共 {passed}/23 项。D+C 用事件计时，单项用独立 profiler 采样。"
          "低延迟的带宽与耗时源于同一工作量，不能当成独立实验。")
    print("\n## 固定使用各节点基线最优分块\n")
    print("从各轮调优日志取同一组 SM、NVL 和 RDMA 参数，单位为 GB/s。各轮按日志前缀顺序排列。\n")
    print("| 节点 | 项目 | 参数 | 基线 | 各轮 | 新版中位数 | 变化 |")
    print("|---|---|---|---:|---|---:|---:|")
    wins = 0
    for n, mode, op, args, a, samples in fixed:
        b = median(samples)
        wins += b > a
        rates = " / ".join(f"{v:.2f}" for v in samples)
        print(f"| {n} | {mode} {op} | {args} | {a:.2f} | {rates} | {b:.2f} | {100*(b/a-1):+.1f}% |")
    print(f"\n同参数超过基线的对照共 {wins}/{len(fixed)} 项。")
    print("\n## 每轮逐端实测\n")
    print("每格按节点 1 / 节点 2 的顺序列出结果。带星号的单次结果未严格超过本端基线。\n")
    print("| 指标 | 单位 | " + " | ".join(opts.runs) + " |")
    print("|---|---|" + "---:|" * len(opts.runs))
    for key in nodes[0][0]:
        name, unit = key
        sign = -1 if unit == "µs" else 1
        cells = []
        for prefix in opts.runs:
            scores = []
            for ref, runs in nodes:
                value = runs[prefix][key]
                mark = "" if sign * (value - ref[key]) > 0 else "★"
                scores.append(f"{value:.2f}{mark}")
            cells.append(" / ".join(scores))
        print(f"| {name} | {unit} | " + " | ".join(cells) + " |")
    return int(passed != 23 or wins != len(fixed))


if __name__ == "__main__":
    raise SystemExit(main())
