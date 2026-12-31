"""Verify the EP16 RDMA histogram against independent token masks and the legacy kernel."""
import torch
import torch.distributed as dist
import deep_ep
from utils import init_dist


def worker(local_rank):
    rank, size, group = init_dist(local_rank, 8)
    assert size == 16
    deep_ep.Buffer.set_num_sms(24)
    config = deep_ep.Buffer.get_dispatch_config(size)
    buf = deep_ep.Buffer(group, config.get_nvl_buffer_size_hint(14336, size),
                         config.get_rdma_buffer_size_hint(14336, size),
                         num_qps_per_rank=24, explicitly_destroy=True)
    torch.manual_seed(7000 + rank)
    lengths = (0, 1, 17, 63, 64, 65, 255, 256, 257, 4096, 20481)
    for n in lengths:
        ids = torch.randint(256, (n, 8), device="cuda")
        ids[::4] = -1
        ids[1::4] = torch.tensor([0, 0, 2, 15, 16, 31, 96, 127], device="cuda")
        ids[2::4] = torch.tensor([128, 128, 175, 200, 255, -1, -1, -1], device="cuda")
        present = ((ids[:, :, None] // 16) == torch.arange(16, device="cuda")).any(dim=1)
        refs = (present.int().sum(0), present.view(n, 2, 8).any(dim=2).int().sum(0),
                torch.bincount(ids[ids >= 0], minlength=256), present)
        for opt in (True, False):
            buf.use_layout_opt = opt
            result = buf.get_dispatch_layout(ids, 256)
            for index, (actual, expected) in enumerate(zip(result, refs)):
                assert torch.equal(actual, expected), (rank, n, opt, index)
    dist.barrier(group=group)
    print(f"LAYOUT_PASS rank={rank} lengths={len(lengths)} paths=2", flush=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    torch.multiprocessing.spawn(worker, nprocs=8)
