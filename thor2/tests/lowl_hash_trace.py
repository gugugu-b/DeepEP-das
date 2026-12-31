"""Per-seed diagnostics for the existing low-latency XOR checksum."""
from pathlib import Path
import time
import torch


def save_hash_difference(context, current, reference, handle, old_handle, x, topk_idx, weights):
    """Copy only the first differing expert per field to disk. Row order can vary."""
    folder = Path(__file__).resolve().parents[1] / 'logs' / 'mismatches'
    path = folder / f"hash-{time.time_ns()}-rank{context['rank']}-{context['field']}.pt"
    tmp = path.with_suffix('.pt.tmp')
    try:
        payload = dict(context=context, actual=current.detach().cpu().clone(), reference=reference.cpu(),
                       x=x.detach().cpu(), topk_idx=topk_idx.cpu(), weights=weights.cpu())
        for prefix, info in (('actual', handle), ('reference', old_handle)):
            if info is None:
                continue
            src, mask, tokens, layout = info
            src = src.to(device='cpu', copy=True)
            for expert, row in enumerate(src[:-1]):
                row.masked_fill_(((src[-1] >> expert) & 1) == 0, 0)
            payload[prefix+'_src_info'] = src
            payload[prefix+'_forward_mask'] = mask.cpu()
            payload[prefix+'_node_tokens'] = tokens.cpu()
            payload[prefix+'_layout'] = layout.cpu()
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp)
        tmp.replace(path)
        print(f'LOWL_HASH_DUMP {path}', flush=True)
    except Exception as exc:
        print(f'LOWL_HASH_DUMP_FAILED {exc}', flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


class HashTrace:
    """Keep reference data for one seed. Reuse the hashes already computed by the test."""
    def __init__(self, seed, rank):
        self.seed, self.rank = seed, rank
        self.reference = {}
        self.metadata = {}
        self.dumped = set()
        self.differences = 0

    def begin_case(self, repeat, case, x_i, hook, quant, group_size, scale, handle, x, idx, weights):
        self.repeat, self.case = repeat, case
        self.context = dict(rank=self.rank, seed=self.seed, repeat=repeat, case=case, x_i=x_i,
                            hook=hook, quant_type=quant, group_size=group_size, fp8_round_scale=scale)
        self.input = x, idx, weights
        self.handle = (handle[0],handle[4],handle[5],handle[6]) if torch.is_tensor(handle[4]) else None
        if repeat == 0:
            self.metadata[case] = self.handle

    def observe(self, key, tensor, value):
        field, expert, zero_copy = key
        index = self.case, key
        if self.repeat == 0:
            self.reference[index] = (value, tensor.detach().clone())
            return
        previous, ref = self.reference[index]
        if previous == value and ref.shape == tensor.shape:
            return
        self.differences += 1
        ctx = dict(self.context, field=field, expert=expert, zero_copy=zero_copy,
                   expected_hash=previous, actual_hash=value, dtype=str(tensor.dtype),
                   expected_rows=ref.shape[0], actual_rows=tensor.shape[0])
        if self.differences <= 16:
            print(f'LOWL_HASH_MISMATCH {ctx}', flush=True)
        if field not in self.dumped:
            self.dumped.add(field)
            save_hash_difference(ctx, tensor, ref, self.handle, self.metadata[self.case], *self.input)
