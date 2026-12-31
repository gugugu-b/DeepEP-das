"""Two-node SGLang 0.5.18 DeepEPMode.AUTO communication check."""
import gc
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer, _low_latency_dispatch_compat
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.srt.runtime_context import reset_context


def calc_diff(x, y):
    x, y = x.double() + 1, y.double() + 1
    denom = (x * x + y * y).sum()
    return (1 - 2 * (x * y).sum() / denom).item()


def check_modes(group, rank):
    num_tokens = 128
    hidden = 7168
    num_experts = 256
    num_topk = 8

    buf = DeepEPBuffer.get_deepep_buffer(
        group=group,
        hidden_size=hidden,
        param_bytes=2,
        deepep_mode=DeepEPMode.AUTO,
        num_max_dispatch_tokens_per_rank=num_tokens,
        num_experts=num_experts,
        num_topk=num_topk,
    )

    torch.manual_seed(42 + rank)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="cuda")
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="cuda").abs() + 1.0
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)[1]
    topk_weights = torch.full((num_tokens, num_topk), 1.0 / num_topk, dtype=torch.float32, device="cuda")

    # Normal mode with top-k metadata
    DeepEPBuffer.set_dispatch_mode_as_normal()
    num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, _ = (
        buf.get_dispatch_layout(topk_idx, num_experts)
    )
    recv_x, _, recv_topk_weights, _, handle, _ = buf.dispatch(
        x,
        num_tokens_per_rank=num_tokens_per_rank,
        num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
        is_token_in_rank=is_token_in_rank,
        num_tokens_per_expert=num_tokens_per_expert,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
    )
    combined_x, _, _ = buf.combine(recv_x, handle, topk_weights=recv_topk_weights)
    expected_norm = x.float() * is_token_in_rank.sum(dim=-1, keepdim=True).float()
    diff_norm = calc_diff(combined_x, expected_norm)
    assert diff_norm < 1e-4, f"rank {rank} normal combine diff={diff_norm}"

    # Low latency with BF16 activations
    DeepEPBuffer.set_dispatch_mode_as_low_latency()
    DeepEPBuffer.clean_buffer()
    packed_recv, recv_count, ll_handle, _, _ = buf.low_latency_dispatch(
        x, topk_idx, topk_weights, num_tokens, num_experts, quant_type=0, fp8_round_scale=False
    )
    packed_x = packed_recv[0] if isinstance(packed_recv, tuple) else packed_recv
    ll_combined, _, _ = buf.low_latency_combine(
        packed_x, topk_idx, topk_weights, ll_handle, packed_recv_count=recv_count
    )
    diff_ll = calc_diff(ll_combined, x)
    assert diff_ll < 1e-4, f"rank {rank} ll combine diff={diff_ll}"

    # SGLang FP8 dispatcher
    packed_fp8, recv_count_fp8, ll_handle_fp8, _, _ = _low_latency_dispatch_compat(
        buf,
        x,
        topk_idx,
        topk_weights,
        num_tokens,
        num_experts,
        use_fp8=True,
        use_nvfp4=False,
        input_global_scale=None,
        round_scale=False,
        use_ue8m0=False,
        async_finish=False,
        return_recv_hook=False,
    )
    assert isinstance(packed_fp8, tuple) and len(packed_fp8) == 2, f"unexpected fp8 out {type(packed_fp8)}"
    assert int(recv_count_fp8.sum().item()) > 0

    return diff_norm, diff_ll, int(recv_count_fp8.sum().item())


def worker(local_rank, node_rank, world_size):
    rank = node_rank * 8 + local_rank
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        world_size=world_size,
        rank=rank,
    )
    group = dist.group.WORLD
    t = torch.ones(16, device="cuda", dtype=torch.float32) * (rank + 1)
    dist.all_reduce(t, group=group)
    expected_sum = world_size * (world_size + 1) / 2.0
    assert torch.allclose(t, torch.full_like(t, expected_sum)), f"rank {rank} all_reduce mismatch"

    norm, bf16, count = check_modes(group, rank)
    torch.cuda.synchronize()
    dist.barrier()
    # SGLang owns the Buffer. Drop the test context while the group is live.
    reset_context()
    gc.collect()
    dist.barrier()
    dist.destroy_process_group()
    print(f"SGLANG_DEEPEP_BUFFER_PASS rank={rank} norm_diff={norm:.2e} "
          f"ll_bf16_diff={bf16:.2e} ll_fp8_tokens={count}", flush=True)


if __name__ == "__main__":
    mp.spawn(worker, args=(int(sys.argv[1]), 16), nprocs=8, join=True)
