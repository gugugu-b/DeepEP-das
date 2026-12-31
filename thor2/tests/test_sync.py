"""Check synchronous FP8 dispatch + BF16 combine, including skew and empty routes."""
import torch
import torch.distributed as dist
import deep_ep
from utils import init_dist, per_token_cast_pg_back


def worker(local_rank):
    rank, size, group = init_dist(local_rank, 8)
    assert size in (8, 16)
    cap, hidden, experts, topk = 128, 7168, 256, 8
    per_rank = experts // size
    nbytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(cap, hidden, size, experts, num_topk=topk)
    buf = deep_ep.Buffer(group, num_rdma_bytes=nbytes, low_latency_mode=True,
                         num_qps_per_rank=per_rank, explicitly_destroy=True)
    torch.manual_seed(rank + 2026)
    cases = ("random", "local", "remote", "masked", "empty", "random")
    for iteration in range(18):
        mode = cases[iteration % len(cases)]
        n = (128, 17, 1)[iteration // len(cases)]
        # Exact FP8 E4M3 inputs with a unit scale for every 128 elements.
        x = torch.randint(-8, 9, (n, hidden), device="cuda").bfloat16()
        x[:, ::128] = 448
        ids = torch.rand(n, experts, device="cuda", dtype=torch.float).topk(topk).indices
        if mode in ("local", "remote"):
            peer = rank if mode == "local" else (rank + size // 2) % size
            ids = (peer * per_rank + torch.arange(topk, device="cuda")).repeat(n, 1)
        if mode == "masked":
            ids[::2, 2:] = -1
            ids[-1] = -1
        if mode == "empty":
            ids.fill_(-1)
        weights = torch.randint(1, 3, (n, topk), device="cuda").float() * 0.5
        counts = torch.bincount(ids[ids >= 0], minlength=experts)
        dist.all_reduce(counts, group=group)
        recv, count, handle, _, _ = buf.low_latency_dispatch(
            x, ids, weights, cap, experts, quant_type=2, quant_group_size=128,
            fp8_round_scale=True, async_finish=False)
        assert torch.equal(count, counts.view(size, per_rank)[rank]), (rank, iteration, "counts")
        values, scales = recv
        bf16 = per_token_cast_pg_back(values.view(-1, hidden),
                                      scales.contiguous().view(-1, hidden // 128)).view(values.shape)
        out, _, _ = buf.low_latency_combine(bf16, ids, weights, handle, async_finish=False)
        ref = x.float() * weights.masked_fill(ids < 0, 0).sum(1, keepdim=True)
        torch.testing.assert_close(out.float(), ref, rtol=0, atol=0)
    dist.barrier(group=group)
    print(f"SYNC_PASS rank={rank} iterations=18", flush=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.spawn(worker, nprocs=8)
