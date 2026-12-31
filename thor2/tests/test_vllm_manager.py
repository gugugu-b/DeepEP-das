"""16-rank MoE communication only. This test never loads model weights."""
import os
import sys
import torch
import torch.distributed as dist


def check_high_throughput(mgr, rank):
    buf = mgr.get_handle({})
    assert mgr.get_handle({}) is buf
    n, hidden, experts = 1025 + rank, 7168, 256
    torch.manual_seed(rank)
    x = torch.randint(-8, 9, (n, hidden), device="cuda").bfloat16()
    ids = torch.rand(n, experts, device="cuda").topk(8).indices
    per_rank, per_node, per_expert, mask, _ = buf.get_dispatch_layout(ids, experts)
    ref = (x.float() * mask.sum(1, keepdim=True)).bfloat16()
    recv, _, _, _, handle, _ = buf.dispatch(
        x, num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_node,
        is_token_in_rank=mask, num_tokens_per_expert=per_expert)
    assert torch.equal(buf.combine(recv, handle)[0], ref)
    recv = buf.dispatch(-x, handle=handle)[0]
    assert torch.equal(buf.combine(recv, handle)[0], -ref)
    print(f"vLLM DeepEPHTAll2AllManager PASS rank={rank}", flush=True)


def worker(local_rank, node, mode):
    rank = node * 8 + local_rank
    os.environ.update(LOCAL_RANK=str(local_rank), RANK=str(rank), WORLD_SIZE="16")
    torch.cuda.set_device(local_rank)
    from vllm.config import VllmConfig, ModelConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.device_communicators.all2all import DeepEPHTAll2AllManager, DeepEPLLAll2AllManager

    # The HCU plugin validates model metadata even for a communication-only run.
    metadata = ModelConfig(model="/work/tests/synthetic", skip_tokenizer_init=True,
                           max_model_len=2048, enforce_eager=True)
    with set_current_vllm_config(VllmConfig(model_config=metadata)):
        ps.set_custom_all_reduce(False)
        ps.init_distributed_environment(16, rank, "env://", local_rank, "nccl")
        ps.initialize_model_parallel()
        world = ps.get_world_group()
        manager = DeepEPHTAll2AllManager if mode == "ht" else DeepEPLLAll2AllManager
        mgr = manager(world.cpu_group)
        assert mgr.internode and mgr.world_size == 16
        if mode == "ht":
            check_high_throughput(mgr, rank)
        else:
            tokens, hidden, experts, k = 32, 5120, 384, 6
            kwargs = dict(max_num_tokens_per_dp_rank=tokens, token_hidden_size=hidden,
                          num_ep_ranks=16, num_global_experts=experts, num_local_experts=24)
            buf = mgr.get_handle(kwargs)
            assert mgr.get_handle(kwargs) is buf
            torch.manual_seed(rank)
            x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
            # All ranks, including cross-node peers, own part of the top-k.
            routes = torch.arange(tokens, device="cuda")[:, None] + torch.arange(k, device="cuda") * 3
            ids = ((routes + rank) % 16 * 24 + routes % 24).contiguous()
            weights = torch.full((tokens, k), 1.0/k, dtype=torch.float32, device="cuda")
            for step in range(4):
                x.mul_(-1)
                recv, count, handle, _, _ = buf.low_latency_dispatch(
                    x, ids, weights, tokens, experts, quant_type=0)
                out, _, _ = buf.low_latency_combine(recv.clone(), ids, weights, handle)
                torch.testing.assert_close(out.float(), x.float(), atol=0.02, rtol=0.02)
                total = count.long().sum()
                dist.all_reduce(total)
                assert total.item() == 16*tokens*k
            print(f"vLLM DeepEPLLAll2AllManager PASS rank={rank}", flush=True)
        dist.barrier()
        mgr.destroy()
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else "ll"
    assert mode in ("ht", "ll")
    torch.multiprocessing.spawn(worker, args=(int(sys.argv[1]), mode), nprocs=8)
