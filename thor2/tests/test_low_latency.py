import argparse
import os
import random
import time
from pathlib import Path
import torch
import torch.distributed as dist
from functools import partial
from typing import Literal, Set
from typing import Literal, Set
import deep_ep
from utils import init_dist, bench, bench_kineto, calc_diff, hash_tensor, per_token_cast_pg_back, per_token_cast_pc_back

def check_unbalanced_tokens(local_num_tokens):
    local_tensor = torch.tensor([local_num_tokens], dtype=torch.int64)

    max_tensor = local_tensor.clone()
    min_tensor = local_tensor.clone()

    dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(min_tensor, op=dist.ReduceOp.MIN)
    max_num_tokens = max_tensor.item()
    unbalanced_token_test = (max_tensor.item() != min_tensor.item())

    return unbalanced_token_test, max_num_tokens

def simulate_failure_and_skip(rank: int, api: Literal["dispatch", "combine", "clean"], expected_masked_ranks: Set[int]):
    # Simulates rank failure when the rank first calls the corresponding communication API
    failed_api_ranks = {
        # API -> rank to fail (rank fails when it first calls the corresponding communication API)
        'dispatch': 1,
        'combine': 3,
        'clean': 5
    }
    if rank in expected_masked_ranks:
        # Rank already failed
        return True
    if api in failed_api_ranks.keys():
        expected_masked_ranks.add(failed_api_ranks[api])
        if failed_api_ranks[api] == rank:
            print(f"Rank {rank} failed when first calling {api} communication API, exit...", flush=True)
            return True
    return False


def query_mask_buffer_and_check(api: Literal["dispatch", "combine", "clean"], buffer: deep_ep.Buffer, mask_status: torch.Tensor,
                                expected_masked_ranks: Set[int]):
    buffer.low_latency_query_mask_buffer(mask_status)
    assert set(mask_status.nonzero().squeeze(-1).tolist()) == expected_masked_ranks


def ceil_div(a, b):
    return (a + b - 1) // b

def quant_diff_tol(num_ranks: int, dispatch_use_quant: bool, fp8_round_scale: bool) -> float:
    if not dispatch_use_quant:
        return 1e-5
    # Every row of `x` is the constant `rank - rank_offset`. With `fp8_round_scale` the scale is a power
    # of two, so values with |v| in [64, 128) land on an 8-wide FP8 E4M3 grid. Ranks with
    # `rank % 8 == 4` sit right between two grid points, and the relative error grows as |v| shrinks
    # (ranks 32+). The worst case for all supported ranks is ~1.83e-3, which is quantization error,
    # not a communication error.
    if fp8_round_scale and num_ranks > 32:
        return 2.5e-3
    return 9e-4


def dump_combine_mismatch(context, actual, expected, x, topk_idx, weights, counts, handle):
    """Capture this rank only. Peers may already be exiting when a check fails."""
    print("LOWL_MISMATCH", context, flush=True)
    folder = Path(__file__).resolve().parents[1] / "logs" / "mismatches"
    path = folder / f"lowl-{time.time_ns()}-rank{context['rank']}.pt"
    tmp = path.with_suffix(".pt.tmp")
    try:
        payload = dict(context=context, actual=actual.detach().cpu(), expected=expected.detach().cpu(),
                       x=x.detach().cpu(), topk_idx=topk_idx.cpu(), weights=weights.cpu(), counts=counts.cpu())
        if torch.is_tensor(handle[4]):
            try:
                # Layered dispatch initializes only the expert slots selected by the last row.
                src = handle[0].to(device="cpu", copy=True)
                for expert, row in enumerate(src[:-1]):
                    row.masked_fill_(((src[-1] >> expert) & 1) == 0, 0)
                unique_count = int(handle[2].item())
                valid = max(0, min(unique_count, handle[3].numel()))
                payload.update(local_src_info=src, unique_count=unique_count,
                               token_meta=handle[3][:valid].cpu().clone(),
                               local_forward_mask=handle[4].cpu(), node_tokens=handle[5].cpu(),
                               layout=handle[6].cpu())
            except Exception as exc:
                print("LOWL_METADATA_FAILED", str(exc), flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp)
        tmp.replace(path)
        print("LOWL_DUMP", path, flush=True)
    except Exception as exc:
        print("LOWL_DUMP_FAILED", str(exc), flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return

    try:
        delta = payload["actual"].float() - payload["expected"].float()
        worst = int(delta.square().sum(1).nan_to_num(nan=float("inf")).argmax().item())
        print("LOWL_WORST_ROW", worst, "L2 by 512 elements",
              [v.norm().item() for v in delta[worst].split(512)], flush=True)
    except Exception as exc:
        print("LOWL_SUMMARY_FAILED", str(exc), flush=True)


def test_main(num_tokens: int,
              max_num_tokens: int,
              hidden: int,
              num_experts: int,
              num_topk: int,
              rank: int,
              num_ranks: int,
              group: dist.ProcessGroup,
              buffer: deep_ep.Buffer,
              enable_combine_overlap: bool = False,
              unbalanced_token_test: bool = False,
              use_logfmt: bool = False,
              seed: int = 0,
              repeat: int = -1,
              trace=None):
    enable_ll_layered_opt = deep_ep.Buffer.is_ll_layered_opt_enabled(num_ranks)
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    if rank % 8 == 0:
        print(f"enable_ll_layered_opt={enable_ll_layered_opt}, enable_combine_overlap={enable_combine_overlap}, use_logfmt={use_logfmt} num_topk={num_topk} num_experts={num_experts} num_tokens={num_tokens} num_ranks={num_ranks}", flush=True)

    assert not (use_logfmt and enable_combine_overlap), \
        "use_logfmt=True and enable_combine_overlap conflict"
    assert num_experts % num_ranks == 0
    num_local_experts = num_experts // num_ranks

    # NOTES: the integers greater than 256 exceed the BF16 precision limit
    rank_offset = 128
    assert num_ranks - rank_offset < 257, 'Too many ranks (exceeding test precision limit)'

    x = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank - rank_offset)
    x[:, -128:] = torch.arange(num_tokens, device='cuda').to(torch.bfloat16).view(-1, 1)
    x_list = [x]
    for _ in range(4 if use_logfmt else 0):
        # NOTES: make more LogFMT casts and also with some BF16
        x_list.append(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.5 * random.random())
    # NOTES: the last one is for performance testing
    # Most of the values in the perf case is lower than the threshold, casting most channels
    x_list.append(torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * 0.1)

    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=True)[1]
    topk_weights = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda').abs()

    # Randomly mask some positions
    if num_tokens != 0:
        for _ in range(10):
            topk_idx[random.randint(0, num_tokens - 1), random.randint(0, num_topk - 1)] = -1
    if not unbalanced_token_test:
        all_topk_idx = torch.empty((num_ranks, num_tokens, num_topk), dtype=topk_idx.dtype, device='cuda')
        dist.all_gather_into_tensor(all_topk_idx, topk_idx, group=group)

    # For failure simulation and shrink testing
    mask_status = torch.zeros((num_ranks,), dtype=torch.int, device='cuda')
    expected_masked_ranks = set()

    # Check dispatch correctness
    do_check = True
    hash_value, num_times = 0, 0

    def checked_hash(tensor, field, expert=None, zero_copy=False):
        value = hash_tensor(tensor)
        if trace is not None:
            trace.observe((field, expert, zero_copy), tensor, value)
        return value

    for x_i, current_x in enumerate(x_list):
        for return_recv_hook in (False, True):
            if enable_combine_overlap and (not return_recv_hook):  # return_recv_hook 为False 时，不能启用 overlop
                continue

            for quant_type in (0, 1, 2,): # 0: 不量化, 1: int8, 2: FP8_E4M3, 3: FP8_UE8M0 (仅支持round_scale=True), 4: FP8_E5M2
                dispatch_use_quant = quant_type > 0
                for fp8_round_scale in (False, True) if (quant_type != 3 and not enable_ll_layered_opt) else (True,):
                    for quant_group_size in (0, 128,):
                        if quant_type == 3 and (fp8_round_scale == False or quant_group_size == 0):
                            continue
                            if rank % 8 == 0:
                                print(f"data:{x_i}, return_recv_hook:{return_recv_hook}, quant_type:{quant_type}, ",
                                 f"fp8_round_scale:{fp8_round_scale}, quant_group_size:{quant_group_size} dispatch begin", flush=True)
                        num_times += 1
                        for _ in range((num_times % 2) + 1):
                            packed_recv_x, packed_recv_count, handle, event, hook = \
                                buffer.low_latency_dispatch(current_x, topk_idx, topk_weights, max_num_tokens, num_experts,
                                                            quant_type=quant_type, fp8_round_scale=fp8_round_scale, quant_group_size=quant_group_size,
                                                            async_finish=not return_recv_hook, return_recv_hook=return_recv_hook)
                            hook() if return_recv_hook else event.current_stream_wait()
                        packed_recv_x = (packed_recv_x[0], packed_recv_x[1].contiguous()) if dispatch_use_quant else packed_recv_x
                        if not dispatch_use_quant:
                            simulated_gemm_x = packed_recv_x.clone()
                        elif quant_group_size == 0:
                            simulated_gemm_x = per_token_cast_pc_back(packed_recv_x[0].view(-1, hidden), packed_recv_x[1].reshape(-1)).view(packed_recv_x[0].shape)
                        elif quant_group_size == 128:
                            simulated_gemm_x = per_token_cast_pg_back(packed_recv_x[0].view(-1, hidden), packed_recv_x[1].view(-1, hidden // 128)).view(packed_recv_x[0].shape)
                        if trace is not None:
                            trace.begin_case(repeat, num_times, x_i, return_recv_hook, quant_type, quant_group_size,
                                             fp8_round_scale, handle, current_x, topk_idx, topk_weights)
                        for i in range(num_local_experts if do_check else 0):
                            expert_id = rank * num_local_experts + i
                            if not dispatch_use_quant:
                                recv_x = packed_recv_x[i]
                            elif quant_group_size == 0:
                                recv_x = per_token_cast_pc_back(packed_recv_x[0][i], packed_recv_x[1][i])
                            elif quant_group_size == 128:
                                recv_x = per_token_cast_pg_back(packed_recv_x[0][i], packed_recv_x[1][i])

                            recv_count, recv_src_info, recv_layout_range = packed_recv_count[i], handle[0][i], handle[6][i]

                            # Check expert indices
                            int_mask = (2 ** 32) - 1
                            num_valid_tokens = recv_count.item()
                            assert num_valid_tokens == (
                                    recv_layout_range
                                    & int_mask).sum().item(), f'{num_valid_tokens} != {recv_layout_range & int_mask}.sum().item()'
                            if not unbalanced_token_test:
                                assert num_valid_tokens == (all_topk_idx == expert_id).sum(dim=[1, 2])[mask_status == 0].sum().item(
                                ), f'{num_valid_tokens} != {(all_topk_idx == expert_id).sum(dim=[1, 2])[mask_status == 0].sum().item()}'

                            if num_valid_tokens == 0:
                                continue
                            # Check received data
                            if current_x is x:
                                recv_x = recv_x[:num_valid_tokens]
                                recv_x_amin = recv_x[:, :-128].amin(dim=-1)
                                recv_x_amax = recv_x[:, :-128].amax(dim=-1)

                                if enable_combine_overlap:
                                    recv_src_info = recv_src_info[:num_valid_tokens] & int_mask  # 掩掉多余的信息
                                else:
                                    recv_src_info = recv_src_info[:num_valid_tokens]

                                assert torch.equal(recv_x_amin, recv_x_amax)

                                if dispatch_use_quant and not enable_ll_layered_opt:
                                    assert calc_diff(recv_x[:, -1], recv_src_info.view(-1)) < 0.007

                                assert torch.equal(recv_x_amin, recv_x[:, :-128].amax(dim=-1))
                                if quant_group_size != 0:
                                    if not enable_ll_layered_opt:
                                        if fp8_round_scale:
                                            assert calc_diff(recv_x[:, -1], recv_src_info.view(-1)) < 0.007
                                        else:
                                            if not unbalanced_token_test:
                                                assert (recv_x[:, -128:] - recv_src_info.view(-1, 1) % num_tokens).sum().item() == 0
                                    for j in range(num_ranks):
                                        begin_idx, count = (recv_layout_range[j] >> 32).item(), (recv_layout_range[j] & int_mask).item()
                                        if not fp8_round_scale:
                                            if not unbalanced_token_test:
                                                assert (recv_x_amin == j - rank_offset).sum().item() == (all_topk_idx[j] == expert_id).sum().item()
                                            assert (recv_x[begin_idx:begin_idx + count, :-128] - j + rank_offset).sum().item() == 0

                            if dispatch_use_quant:
                                hash_value ^= checked_hash(packed_recv_x[0][i, :num_valid_tokens], 'payload', i)
                                hash_value ^= checked_hash(packed_recv_x[1][i, :num_valid_tokens], 'scale', i)
                            else:
                                hash_value ^= checked_hash(packed_recv_x[i, :num_valid_tokens], 'payload', i)

                        # Check combine correctness
                        for zero_copy in (False,) if (use_logfmt or enable_ll_layered_opt) else (False, True,):
                            if zero_copy:
                                buffer.get_next_low_latency_combine_buffer(handle)[:, :, :] = simulated_gemm_x
                            out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
                            if enable_combine_overlap:
                                block_m, threshold, num_sms = 64, 10, 3
                                total_num_per_expert = ceil_div(num_tokens * num_ranks, block_m)  # 每个本地专家 总的信号数
                                comp_signal = torch.zeros(num_local_experts * total_num_per_expert, dtype=torch.int32, device='cuda')

                                for i in range(num_local_experts):
                                    vaild_num = ceil_div(packed_recv_count[i], block_m)
                                    comp_signal[i * total_num_per_expert:i * total_num_per_expert + vaild_num] = threshold
                                combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                                                     topk_idx,
                                                                                     topk_weights,
                                                                                     handle,
                                                                                     packed_recv_count=packed_recv_count,
                                                                                     comp_signal=comp_signal,
                                                                                     block_m=block_m,
                                                                                     threshold=threshold,
                                                                                     num_sms=num_sms,
                                                                                     async_finish=not return_recv_hook,
                                                                                     zero_copy=zero_copy,
                                                                                     return_recv_hook=return_recv_hook,
                                                                                     out=out)
                            else:
                                combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                                                     topk_idx,
                                                                                     topk_weights,
                                                                                     handle,
                                                                                     use_logfmt=use_logfmt,
                                                                                     async_finish=not return_recv_hook,
                                                                                     zero_copy=zero_copy,
                                                                                     return_recv_hook=return_recv_hook,
                                                                                     out=out)

                            hook() if return_recv_hook else event.current_stream_wait()
                            if do_check and num_tokens != 0:
                                expected = current_x * topk_weights.masked_fill(topk_idx == -1, 0).sum(dim=1).view(-1, 1)
                                diff = calc_diff(expected, combined_x)
                                nan_count = torch.isnan(combined_x).sum().item()
                                tol = quant_diff_tol(num_ranks, dispatch_use_quant, fp8_round_scale)
                                if nan_count or not (diff < tol):
                                    context = dict(rank=rank, seed=seed, repeat=repeat, case=num_times, x_i=x_i,
                                                   hook=return_recv_hook, quant_type=quant_type, group_size=quant_group_size,
                                                   fp8_round_scale=fp8_round_scale, zero_copy=zero_copy, diff=diff,
                                                   tol=tol, nan_count=nan_count, num_ranks=num_ranks, num_experts=num_experts,
                                                   max_num_tokens=max_num_tokens, dispatch_mode=handle[10], combine_mode=handle[11])
                                    dump_combine_mismatch(context, combined_x, expected, current_x, topk_idx,
                                                          topk_weights, packed_recv_count, handle)
                                del expected
                                assert nan_count == 0, f'Error: nan_count={nan_count}'
                                assert diff < tol, f'Error: diff={diff}, dispatch_use_quant={dispatch_use_quant}, fp8_round_scale={fp8_round_scale}, zero_copy={zero_copy}'
                                hash_value ^= checked_hash(combined_x, 'combine', zero_copy=zero_copy)

                        if rank % 8 == 0:
                            print(f"data:{x_i}, return_recv_hook:{return_recv_hook}, quant_type:{quant_type}, ",
                                  f"fp8_round_scale:{fp8_round_scale}, quant_group_size:{quant_group_size} pass", flush=True)

    print("deep_ep 全部正确性测试完成", flush=True)
    if enable_combine_overlap:
        return hash_value

    # noinspection PyShadowingNames
    def large_gemm_with_hook(hook):
        mat_0 = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        mat_1 = torch.randn((8192, 8192), dtype=torch.float, device='cuda')
        mat_0 @ mat_1
        mat_0 @ mat_1
        hook()

    # noinspection PyShadowingNames
    def test_func(return_recv_hook: bool):
        recv_x, recv_count, handle, event, hook = \
            buffer.low_latency_dispatch(current_x, topk_idx, topk_weights, max_num_tokens, num_experts,
                                        quant_type=2, quant_group_size=128,
                                        async_finish=False, return_recv_hook=return_recv_hook)
        large_gemm_with_hook(hook) if return_recv_hook else None
        combined_x, event, hook = buffer.low_latency_combine(simulated_gemm_x,
                                                             topk_idx,
                                                             topk_weights,
                                                             handle,
                                                             use_logfmt=use_logfmt,
                                                             return_recv_hook=return_recv_hook)
        large_gemm_with_hook(hook) if return_recv_hook else None

    # Calculate bandwidth
    num_fp8_bytes, num_bf16_bytes = (hidden + hidden / 128 * 4 + 16), hidden * 2
    num_logfmt10_bytes = hidden * 10 / 8 + hidden / 128 * 4
    num_dispatch_comm_bytes, num_combine_comm_bytes = 0, 0
    for i in range(num_tokens):
        num_selections = (topk_idx[i] != -1).sum().item()
        num_dispatch_comm_bytes += num_fp8_bytes * num_selections
        num_combine_comm_bytes += num_bf16_bytes * num_selections

    # Dispatch + combine testing
    avg_t, min_t, max_t = bench(partial(test_func, return_recv_hook=False))
    print(f'[rank {rank}] Dispatch + combine bandwidth: {(num_dispatch_comm_bytes + num_combine_comm_bytes) / 1e9 / avg_t:.2f} GB/s, '
          f'avg_t={avg_t * 1e6:.2f} us, min_t={min_t * 1e6:.2f} us, max_t={max_t * 1e6:.2f} us',
          flush=True)

    # Separate profiling
    for return_recv_hook in (False, True):
        group.barrier()
        dispatch_t, combine_t = bench_kineto(partial(test_func, return_recv_hook=return_recv_hook),
                                             kernel_names=('dispatch', 'combine'),
                                             barrier_comm_profiling=True,
                                             suppress_kineto_output=True,
                                             num_kernels_per_period=2 if return_recv_hook else 1)
        if not return_recv_hook:
            print(f'[rank {rank}] Dispatch bandwidth: {num_dispatch_comm_bytes / 1e9 / dispatch_t:.2f} GB/s, avg_t={dispatch_t * 1e6:.2f} us | '
                  f'Combine bandwidth: {num_combine_comm_bytes / 1e9 / combine_t:.2f} GB/s, avg_t={combine_t * 1e6:.2f} us',
                  flush=True)
        else:
            print(f'[rank {rank}] Dispatch send/recv time: {dispatch_t[0] * 1e6:.2f} + {dispatch_t[1] * 1e6:.2f} us | '
                  f'Combine send/recv time: {combine_t[0] * 1e6:.2f} + {combine_t[1] * 1e6:.2f} us',
                  flush=True)
    return hash_value


# noinspection PyUnboundLocalVariable,PyShadowingNames
def test_loop(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_tokens, hidden = args.num_tokens, args.hidden
    num_topk, num_experts = args.num_topk, args.num_experts

    # if rank == 4:
    #     num_tokens = 0

    enable_combine_overlap = args.enable_combine_overlap
    unbalanced_token_test, max_num_tokens  = check_unbalanced_tokens(num_tokens)

    num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(max_num_tokens, hidden, num_ranks, num_experts, num_topk=num_topk)
    if local_rank == 0:
        print(f'Allocating buffer size: {num_rdma_bytes / 1e6} MB ...', flush=True)
    buffer = deep_ep.Buffer(group,
                            num_rdma_bytes=num_rdma_bytes,
                            low_latency_mode=True,
                            num_qps_per_rank=num_experts // num_ranks,
                            allow_nvlink_for_low_latency_mode=not args.disable_nvlink,
                            explicitly_destroy=True,
                            allow_mnnvl=args.allow_mnnvl,
                            enable_combine_overlap=enable_combine_overlap,
                            )
    print("deep_ep 初始化完成")

    test_main(num_tokens,
              max_num_tokens,
              hidden,
              num_experts,
              num_topk,
              rank,
              num_ranks,
              group,
              buffer,
              use_logfmt=args.use_logfmt,
              unbalanced_token_test=unbalanced_token_test,
              enable_combine_overlap=enable_combine_overlap,
              seed=1)

    do_pressure_test = args.pressure_test
    first_seed = int(os.environ.get('DEEPEP_LOWL_START_SEED', '0')) if do_pressure_test else 0
    if not 0 <= first_seed < 100:
        raise ValueError('DEEPEP_LOWL_START_SEED must be in [0, 99]')
    end = int(os.getenv("DEEPEP_LOWL_END_SEED", "99"))
    assert first_seed <= end <= 99
    seeds = range(first_seed, end + 1)
    if os.environ.get("DEEPEP_LOWL_SEEDS"):
        seeds = [int(s) for s in os.environ["DEEPEP_LOWL_SEEDS"].split(",")]
        assert all(0 <= i <= 99 for i in seeds)
    for seed in seeds if do_pressure_test else ():
        if local_rank == 0:
            print(f'Testing with seed {seed} ...', flush=True)
        trace = None
        if os.environ.get('DEEPEP_LOWL_HASH_TRACE', '1') == '1':
            from lowl_hash_trace import HashTrace
            trace = HashTrace(seed, rank)
        ref_hash = test_main(num_tokens,
                             max_num_tokens,
                             hidden,
                             num_experts,
                             num_topk,
                             rank,
                             num_ranks,
                             group,
                             buffer,
                             use_logfmt=args.use_logfmt,
                             unbalanced_token_test=unbalanced_token_test,
                             enable_combine_overlap=enable_combine_overlap,
                             seed=seed, repeat=0, trace=trace)
        for repeat in range(1, 21):
            actual_hash = test_main(num_tokens,
                             max_num_tokens,
                             hidden,
                             num_experts,
                             num_topk,
                             rank,
                             num_ranks,
                             group,
                             buffer,
                             use_logfmt=args.use_logfmt,
                             enable_combine_overlap=enable_combine_overlap,
                             seed=seed, repeat=repeat, trace=trace)
            assert actual_hash == ref_hash, (f'Error: seed={seed} repeat={repeat} rank={rank} '
                                             f'ref_hash={ref_hash} actual_hash={actual_hash}')

        if trace is not None and trace.differences:
            raise AssertionError(f"rank={rank} seed={seed} differences={trace.differences}")
        print(f"LOWL_SEED_PASS rank={rank} seed={seed} runs=21 trace={trace is not None}", flush=True)

    # Destroy the buffer runtime and communication group
    buffer.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    # TODO: you may modify NUMA binding for less CPU overhead
    # TODO: buggy with `num_tokens=512`
    parser = argparse.ArgumentParser(description='Test low-latency EP kernels')
    parser.add_argument('--num-processes', type=int, default=8, help='Number of processes to spawn (default: 8)')
    parser.add_argument('--num-tokens', type=int, default=128, help='Number of tokens (default: 128)')
    parser.add_argument('--hidden', type=int, default=7168, help='Hidden dimension size (default: 7168)')
    parser.add_argument('--num-topk', type=int, default=8, help='Number of top-k experts (default: 8)')
    parser.add_argument('--num-experts', type=int, default=256, help='Number of experts (default: 288)')
    parser.add_argument('--allow-mnnvl', action="store_true", help='Allow MNNVL for communication')
    parser.add_argument('--disable-nvlink', action='store_true', help='Whether to disable NVLink for testing')
    parser.add_argument("--pressure-test", action='store_true', help='Whether to do pressure test')
    parser.add_argument("--shrink-test", action='store_true', help='Whether to simulate failure and test shrink mode')
    parser.add_argument('--use-logfmt', action='store_true', help='Whether to test LogFMT combine')
    parser.add_argument("--enable-combine-overlap", action='store_true', help='Enable GEMM-compute/communication overlap in the combine phase')

    args = parser.parse_args()

    num_processes = args.num_processes
    torch.multiprocessing.spawn(test_loop, args=(num_processes, args), nprocs=num_processes)
