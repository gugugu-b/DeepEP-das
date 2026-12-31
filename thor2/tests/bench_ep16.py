"""Time the public EP16 dispatch/combine calls, including notification overhead."""
import argparse
import hashlib
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

import deep_ep
from utils import init_dist, per_token_cast_to_fp8, per_token_cast_pg_back


def worker(local_rank, args):
    rank, size, group = init_dist(local_rank, 8)
    assert size == 16
    # Six SMs give two channels. In wrap mode the first channel has a
    # one-token tail in its 65th chunk, reusing barrier slot zero.
    sms = 6 if args.wrap else 24
    deep_ep.Buffer.set_num_sms(sms)
    n, hidden = (12289, 1024) if args.wrap else (args.tokens + (rank if args.ragged else 0), 7168)
    torch.manual_seed(2026 + rank)
    x = torch.randint(-8, 9, (n, hidden), device="cuda").bfloat16()
    x[:, ::128] = 448
    if args.wrap:
        ids = torch.arange(8, device="cuda") * 32 + (torch.arange(n, device="cuda")[:, None] + rank) % 32
    else:
        ids = torch.rand(n, 256, dtype=torch.float, device="cuda").topk(8).indices
    # Vary the scale by token and group. Powers of two preserve exact BF16
    # round trips and make a wrong scale stride visible in the reference.
    x.view(n, -1, 128).mul_(2.0 ** torch.randint(-1, 2, (n, hidden // 128, 1), device="cuda"))
    fp8 = per_token_cast_to_fp8(x)
    configs = [deep_ep.Buffer.get_dispatch_config(size), deep_ep.Buffer.get_combine_config(size)]
    trials = [("default", None)]
    if args.wrap:
        trials.clear()
    for spec in (["4/64/192", "4/96/288"] if args.wrap else args.chunks):
        local, send, recv = map(int, spec.split("/"))
        config = deep_ep.Config(sms, local, 512, send, recv)
        configs.append(config)
        trials.append((spec, config))
    nvl = max(c.get_nvl_buffer_size_hint(hidden * 2, size) for c in configs)
    rdma = max(c.get_rdma_buffer_size_hint(hidden * 2, size) for c in configs)
    buf = deep_ep.Buffer(group, nvl, rdma, num_qps_per_rank=24, explicitly_destroy=True)
    per_rank, per_node, per_expert, mask, _ = buf.get_dispatch_layout(ids, 256)
    ref = (x.float() * mask.sum(1, keepdim=True)).bfloat16()
    if rank == 0:
        print(f"EP16 tokens={n} ragged={args.ragged} nvl={nvl} rdma={rdma} samples={args.samples}", flush=True)

    def measure(fn):
        starts, ends = [[torch.cuda.Event(enable_timing=True) for _ in range(args.samples)] for _ in range(2)]
        for _ in range(5):
            fn()
        dist.barrier(group=group)
        torch.cuda.synchronize()
        for start, end in zip(starts, ends):
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        times = torch.tensor([a.elapsed_time(b) for a, b in zip(starts, ends)], dtype=torch.float32)
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
        return median(times.tolist())

    for name, config in trials:
        def dispatch(data):
            return buf.dispatch(data, num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_node,
                                is_token_in_rank=mask, num_tokens_per_expert=per_expert, config=config)
        rec, _, _, _, handle, _ = dispatch(x)

        def combine(data):
            return buf.combine(data, handle, config=config)[0]

        def cached(data):
            return buf.dispatch(data, handle=handle, config=config)[0]

        assert torch.equal(combine(rec), ref), (rank, name, "uncached")
        assert torch.equal(combine(cached(x)), ref), (rank, name, "BF16")
        assert torch.equal(combine(per_token_cast_pg_back(*cached(fp8))), ref), (rank, name, "FP8")
        if not args.skip_strides:
            values, scales = fp8
            transposed = values, scales.T.contiguous().T
            assert torch.equal(combine(per_token_cast_pg_back(*cached(transposed))), ref), (rank, name, "strided FP8")
            received, _, _, _, fresh, _ = dispatch(transposed)
            back = buf.combine(per_token_cast_pg_back(*received), fresh, config=config)[0]
            assert torch.equal(back, ref), (rank, name, "uncached strided FP8")
        timings = [measure(lambda: cached(fp8)), measure(lambda: cached(x)), measure(lambda: combine(rec)),
                   measure(lambda: dispatch(fp8)), measure(lambda: dispatch(x))]
        if rank == 0:
            print(f"EP16 config={name} fp8_ms={timings[0]:.4f} bf16_ms={timings[1]:.4f} "
                  f"combine_ms={timings[2]:.4f} fresh_fp8_ms={timings[3]:.4f} "
                  f"fresh_bf16_ms={timings[4]:.4f}", flush=True)
    dist.barrier(group=group)
    print(f"EP16_PASS rank={rank} configs={len(trials)}", flush=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--wrap", action="store_true", help="Exercise 64-slot Combine barrier reuse")
    parser.add_argument("--ragged", action="store_true", help="Add the global rank to the token count")
    parser.add_argument("--skip-strides", action="store_true", help="Allow comparisons to builds without strided FP8")
    parser.add_argument("--chunks", nargs="*", default=[], help="NVL send/RDMA send/RDMA receive")
    args = parser.parse_args()
    digest = hashlib.sha256(Path(deep_ep.deep_ep_cpp.__file__).read_bytes()).hexdigest()
    assert digest == Path(os.getenv("EP_EXPECTED_SHA", "../ext.sha")).read_text().strip()
    py_digest = hashlib.sha256(Path(deep_ep.buffer.__file__).read_bytes()).hexdigest()
    print("EP16 extension", digest, "buffer.py", py_digest, "strides", not args.skip_strides, flush=True)
    torch.multiprocessing.spawn(worker, nprocs=8, args=(args,))
