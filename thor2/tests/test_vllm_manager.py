"""16-rank MoE communication only. This test never loads model weights."""
import os
import sys
import torch
import torch.distributed as dist


def worker(local_rank, node):
    rank = node * 8 + local_rank
    os.environ.update(LOCAL_RANK=str(local_rank), RANK=str(rank), WORLD_SIZE="16")
    torch.cuda.set_device(local_rank)
    from vllm.config import VllmConfig, ModelConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager

    # The HCU plugin validates model metadata even for a communication-only run.
    metadata = ModelConfig(model="/work/tests/synthetic", skip_tokenizer_init=True,
                           max_model_len=2048, enforce_eager=True)
    with set_current_vllm_config(VllmConfig(model_config=metadata)):
        ps.set_custom_all_reduce(False)
        ps.init_distributed_environment(16, rank, "env://", local_rank, "nccl")
        ps.initialize_model_parallel()
        world = ps.get_world_group()
        mgr = DeepEPLLAll2AllManager(world.cpu_group)
        assert mgr.internode and mgr.world_size == 16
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
    torch.multiprocessing.spawn(worker, args=(int(sys.argv[1]),), nprocs=8)
