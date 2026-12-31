"""Compare both servers' original PyTorch 2.9 logs to the installed cp312 wheel."""
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
old = ROOT / "logs/torch29"
stats = [{}, {}]
fixed = []
for i in (0, 1):
    new = ROOT / f"logs/node{i+1}/logs"
    best = {}
    for edition, paths in enumerate((
        [old/f"server{i+1}_intranode.log", old/f"node{i}_dual8_norm.log",
         old/f"server{i+1}_lowl-intra.log", old/f"node{i}_dual8_lowl.log"],
        [new/f"{m}.log" for m in ("intra", "norm", "lli", "lowl")],
    )):
        def add(metric, values):
            stats[edition].setdefault(metric, []).extend(map(float, values))

        for dual, p in enumerate(paths[:2]):
            s = p.read_text()
            assert "num_tokens=4096, hidden=7168" in s and "num_topk=8" in s
            assert s.count(" passed") == (32 if dual else 24)
            prefix = "双机" if dual else "单机"
            if dual:
                assert s.count("[tuning] SMs") == 102
                if not edition:
                    assert (new.parent / "bnxt.topo").read_text().strip() in s
            sections = s.split("[tuning] Best ")
            assert len(sections) == 4
            for j, op in enumerate(("FP8 Dispatch","BF16 Dispatch","Combine")):
                row = sections[j+1].splitlines()[0]
                for bw, link in re.findall(r"([\d.]+) GB/s \((RDMA|NVL)\)", row):
                    add(f"{prefix} {op} · {link}", [bw])
                if dual:
                    sizes = re.search(r"NVL chunk (\d+), RDMA chunk (\d+)", row).groups()
                    if not edition:
                        best[op] = sizes, float(re.search(r"([\d.]+) GB/s",row)[1])
                    else:
                        (n,r), prev = best[op]
                        match = re.search(fr"NVL chunk {n}, RDMA chunk {r}: .*? ([\d.]+) GB/s", sections[j])
                        fixed.append((i+1, op, n, r, prev, float(match[1])))
        for dual, p in enumerate(paths[2:]):
            s = p.read_text()
            assert "num_topk=8 num_experts=256 num_tokens=128" in s
            assert f"enable_ll_layered_opt={bool(dual)}" in s
            prefix = "双机" if dual else "单机"
            for key, op in (("Dispatch + combine","D+C"), ("Dispatch","Dispatch"), ("Combine","Combine")):
                samples = re.findall(re.escape(key) + r" bandwidth: ([\d.]+) GB/s, avg_t=([\d.]+) us", s)
                assert len(samples)==8, (p,key,len(samples))
                speeds, times = zip(*samples)
                add(f"{prefix}低延迟 {op}",speeds)
                add(f"{prefix}低延迟 {op} 时间",times)

print("""# DeepEP 在 BW1000 上的性能对比

基线取自两台 pytorch29-server 容器的原始测试日志，使用 PyTorch 2.9.0、DTK 26.04、Python 3.10 和 deliver 的 bnxt.tailhash 包。新版为 vLLM 0.28.1 镜像，使用 PyTorch 2.11.0、DTK 26.10、Python 3.12 和本仓库自编 wheel。两次测试同时改变了软件栈和 DeepEP 实现，不能把差异单独归因于 PyTorch 版本。

单机为每台 8 卡独立测试，双机为 16 卡、8 口 PCIe 本地 1:1。高吞吐为 4096 × 7168、top-k 8，单机 60 SM、双机 24 SM。低延迟为 128 × 7168、256 专家、top-k 8。高吞吐按两端各自最优结果取均值，低延迟按所有 16 个 rank 样本取均值。变化率由未舍入的均值计算。带宽越高越好，时间越低越好。

| 指标 | 单位 | Torch 2.9.0 | vLLM / Torch 2.11.0 | 变化 |
|---|---|---:|---:|---:|""")
for metric in stats[0]:
    a,b = [mean(d[metric]) for d in stats]
    unit = "µs" if metric.endswith("时间") else "GB/s"
    print(f"| {metric} | {unit} | {a:.2f} | {b:.2f} | {100*(b/a-1):+.1f}% |")
print("""
## 固定分块参数复查

对每个节点选用旧版最优的 NVL 和 RDMA chunk，从新版的 102 项调优日志中查找同一组参数。下表仅列 RDMA 带宽，单位 GB/s。

| 节点 | 操作 | NVL / RDMA chunk | Torch 2.9.0 | 新版同参数 | 变化 |
|---|---|---|---:|---:|---:|""")
for node,op,n,r,a,b in fixed:
    print(f"| server{node} | {op} | {n} / {r} | {a:.2f} | {b:.2f} | {100*(b/a-1):+.1f}% |")
print("""
## 复算口径

基线文件位于两端 /workspace/logs/deepep，已取回本地 logs/torch29。使用 server{1,2}_intranode.log、server{1,2}_lowl-intra.log、node{0,1}_dual8_norm.log 和 node{0,1}_dual8_lowl.log，排除单独的 RCCL 实验及压测。新版使用 logs/node{1,2}/logs 下的 intra、lli、norm、lowl 日志。运行 python3 thor2/ops/compare.py 可重算本表。

低延迟 D+C 使用连续调用的事件计时。拆分 Dispatch 和 Combine 来自另外的 profiler 采样，不能直接相加替代 D+C。单机 IPC 同样出现回退，现有证据不足以将双机低延迟差距归因于网卡。""")
