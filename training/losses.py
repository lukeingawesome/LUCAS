import math

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as autograd_all_gather
from torch.nn import functional as F


def gather(x, grad=False):
    if not dist.is_initialized():
        return x
    if grad:
        return torch.cat(autograd_all_gather(x.contiguous()), dim=0)
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return torch.cat(parts, dim=0)


def candidate_scores(cxr, ct, ct_types):
    """cxr: [images, protocols, dim]; each CT candidate is scored with the CXR embedding of its own protocol."""
    scores = torch.einsum("btd,nd->btn", cxr.float(), ct.float())
    return scores.gather(1, ct_types[None, None, :].expand(len(cxr), 1, -1)).squeeze(1)


def pair_masks(positive_ids, ct_ids, cxr_patients, ct_patients):
    positives = ((positive_ids[:, :, None] == ct_ids[None, None, :]) & (positive_ids[:, :, None] >= 0)).any(1)
    valid = positives | cxr_patients[:, None].ne(ct_patients[None, :])
    return positives, valid


def anchor_loss(logits, positives, valid):
    count = positives.sum(1, keepdim=True)
    if not bool(count.gt(0).all()):
        raise ValueError("every anchor needs a paired positive")
    signs = torch.where(positives, 1.0, -1.0)
    weights = torch.where(positives, count.float().reciprocal(), 1.0) * valid
    return (-F.logsigmoid(signs * logits.float()) * weights).sum(1).mean()


def cxr_ct_loss(outputs, meta, logit_scale, logit_bias, base_weight=1.0):
    """Multi-positive sigmoid loss between radiographs and CT studies; other studies of the same patient are not negatives."""
    base, conditioned, ct = outputs
    global_base, global_conditioned, global_ct = [gather(x, grad=True) for x in outputs]
    all_meta = {k: gather(meta[k]) for k in ("positive_ids", "study_id", "patient_id", "ct_type")}
    forward = pair_masks(meta["positive_ids"], all_meta["study_id"], meta["patient_id"], all_meta["patient_id"])
    reverse = tuple(x.T for x in pair_masks(all_meta["positive_ids"], meta["study_id"],
                                            all_meta["patient_id"], meta["patient_id"]))
    scale = logit_scale.float().clamp(max=math.log(100.0)).exp()
    c_forward = candidate_scores(conditioned, global_ct, all_meta["ct_type"])
    c_reverse = candidate_scores(global_conditioned, ct, meta["ct_type"]).T
    conditioned_loss = 0.5 * (anchor_loss(c_forward * scale + logit_bias, *forward) +
                              anchor_loss(c_reverse * scale + logit_bias, *reverse))
    b_forward, b_reverse = base.float() @ global_ct.float().T, ct.float() @ global_base.float().T
    base_loss = 0.5 * (anchor_loss(b_forward * scale + logit_bias, *forward) +
                       anchor_loss(b_reverse * scale + logit_bias, *reverse))
    total = (conditioned_loss + base_weight * base_loss) / (1.0 + base_weight)
    return total, {"conditioned_loss": conditioned_loss.detach(), "base_loss": base_loss.detach()}


def report_loss(image, text, text_ids, logit_scale, logit_bias):
    """Sigmoid image-report loss; identical reports in a batch are positives with shared weight."""
    all_text, all_ids = gather(text, grad=True), gather(text_ids)
    logits = image @ all_text.T * logit_scale.clamp(max=math.log(100.0)).exp() + logit_bias
    targets = torch.where(text_ids[:, None].eq(all_ids[None, :]), 1.0, -1.0)
    terms = -F.logsigmoid(targets * logits)
    positive = targets.gt(0)
    weights = torch.where(positive, positive / positive.sum(dim=1, keepdim=True).clamp_min(1), torch.ones_like(terms))
    return (terms * weights).sum(dim=-1).mean()
