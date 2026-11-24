import math
import random

import numpy as np
import torch
import torch.distributed as dist

from ct_data import CT_TYPES
from losses import candidate_scores, pair_masks


def setup(seed, device="auto"):
    import os
    use_cuda = device == "cuda" or (device == "auto" and torch.cuda.is_available())
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if use_cuda:
        torch.cuda.manual_seed_all(seed + rank)
    return device, rank, world


def cosine_with_warmup(optimizer, total, warmup):
    def factor(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def cached_backward(forward_chunk, size, sub_batch, loss_fn, device):
    """Gradient caching: the loss sees the full batch while activations are held for one sub-batch at a time."""
    device = torch.device(device)
    cuda = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    states, parts, bounds = [], [], []
    with torch.no_grad():
        for start in range(0, size, sub_batch):
            end = min(start + sub_batch, size)
            states.append((torch.get_rng_state(), torch.cuda.get_rng_state(device) if cuda else None))
            parts.append(tuple(x.detach() for x in forward_chunk(start, end)))
            bounds.append((start, end))
    cached = [torch.cat([x[k] for x in parts]).requires_grad_(True) for k in range(len(parts[0]))]
    loss, stats = loss_fn(cached)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")
    loss.backward()
    grads = [x.grad for x in cached]
    with torch.random.fork_rng(devices=cuda):
        for (start, end), (cpu_rng, cuda_rng) in zip(bounds, states):
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
            torch.autograd.backward(forward_chunk(start, end), [g[start:end] for g in grads])
    return loss.detach(), stats


def average_gradients(model):
    if not dist.is_initialized():
        return
    groups = {}
    for p in model.parameters():
        if p.requires_grad:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            groups.setdefault(p.grad.dtype, []).append(p.grad)
    for grads in groups.values():
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        flat.div_(dist.get_world_size())
        offset = 0
        for grad in grads:
            grad.copy_(flat[offset:offset + grad.numel()].view_as(grad))
            offset += grad.numel()


def unique_indices(ids):
    return torch.from_numpy(np.unique(ids.cpu().numpy(), return_index=True)[1]).long()


@torch.no_grad()
def ct_retrieval(base, conditioned, ct, meta, device="cpu", chunk=256):
    """Radiograph<->CT recall@k overall and within each CT protocol; selection score = mean within-protocol conditioned R@5."""
    image_index, ct_index = unique_indices(meta["image_id"]), unique_indices(meta["study_id"])
    base, conditioned, ct = base[image_index].float(), conditioned[image_index].float(), ct[ct_index].float()
    positive_ids, image_patients = meta["positive_ids"][image_index], meta["patient_id"][image_index]
    ct_patients, ct_ids, ct_types = meta["patient_id"][ct_index], meta["study_id"][ct_index], meta["ct_type"][ct_index]

    def scope(type_id=None):
        cidx = torch.arange(len(ct)) if type_id is None else torch.where(ct_types.eq(type_id))[0]
        qidx = torch.where(torch.isin(positive_ids, ct_ids[cidx]).any(1))[0]
        if not len(qidx) or not len(cidx):
            return {}
        b, q, c, types = base[qidx].to(device), conditioned[qidx].to(device), ct[cidx].to(device), ct_types[cidx].to(device)
        pos, cid, qp, cp = positive_ids[qidx].to(device), ct_ids[cidx].to(device), image_patients[qidx].to(device), ct_patients[cidx].to(device)
        out = {}
        for head in ("conditioned", "standalone"):
            out[head] = {}
            for direction in ("cxr_to_ct", "ct_to_cxr"):
                n_query, n_gallery = (len(q), len(c)) if direction == "cxr_to_ct" else (len(c), len(q))
                hits, eligible = {1: 0, 5: 0, 10: 0}, 0
                for start in range(0, n_query, chunk):
                    end = min(start + chunk, n_query)
                    if direction == "cxr_to_ct":
                        positives, valid = pair_masks(pos[start:end], cid, qp[start:end], cp)
                        scores = candidate_scores(q[start:end], c, types) if head == "conditioned" else b[start:end] @ c.T
                    else:
                        positives, valid = [x.T for x in pair_masks(pos, cid[start:end], qp, cp[start:end])]
                        scores = candidate_scores(q, c[start:end], types[start:end]).T if head == "conditioned" else c[start:end] @ b.T
                    keep = positives.any(1) & (valid & ~positives).any(1)
                    eligible += int(keep.sum())
                    values, indices = scores.masked_fill(~valid, -torch.inf).topk(min(10, n_gallery), dim=1)
                    matched = positives.gather(1, indices) & values.isfinite()
                    for k in hits:
                        hits[k] += int((matched[:, :min(k, n_gallery)].any(1) & keep).sum())
                out[head][direction] = {"queries": eligible, **{f"r@{k}": hits[k] / eligible if eligible else None for k in hits}}
        return out

    result = {"overall": scope(), "within_protocol": {name: scope(i) for name, i in CT_TYPES.items()}}
    r5 = [m["conditioned"][d]["r@5"] for m in result["within_protocol"].values() if m
          for d in ("cxr_to_ct", "ct_to_cxr") if m["conditioned"][d]["r@5"] is not None]
    result["selection_score"] = float(np.mean(r5)) if r5 else None
    return result


@torch.no_grad()
def report_retrieval(image, text, image_ids, text_ids):
    img, txt = unique_indices(image_ids), unique_indices(text_ids)
    q, tq, g, tg = image[img].float(), text_ids[img], text[txt].float(), text_ids[txt]
    out = {}
    for direction, (a, ia, b, ib) in {"cxr_to_report": (q, tq, g, tg), "report_to_cxr": (g, tg, q, tq)}.items():
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, len(a), 256):
            _, idx = (a[start:start + 256] @ b.T).topk(min(10, len(b)), dim=1)
            matched = ia[start:start + 256, None].eq(ib[None, :]).gather(1, idx)
            for k in hits:
                hits[k] += int(matched[:, :k].any(1).sum())
        out[direction] = {f"r@{k}": v / len(a) for k, v in hits.items()}
    return out
