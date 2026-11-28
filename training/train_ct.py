"""Train LUCAS-CT (radiograph <-> CT volume) or LUCAS-Tri (radiograph <-> CT volume + CT report).

    torchrun --standalone --nproc_per_node=5 train_ct.py --pairs pairs.parquet --embeddings ct_features/ \
        --ct-types ct_types.parquet --vision dinov2_cxr --output runs/lucas_tri --text-weight 1 --text chest2vec_report
"""
import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Sampler, Subset
from transformers import AutoModel

from ct_data import CXRCTDataset, fingerprint, prepare_data
from ct_model import CXRCTModel
from engine import average_gradients, cached_backward, cosine_with_warmup, ct_retrieval, report_retrieval, setup
from losses import cxr_ct_loss, report_loss
from lucas.text import CT_TYPE_PREFIX, TextTower, load_tokenizer, tokenize

RESUME_KEYS = ("vision", "projection_dim", "slots", "heads", "seed", "batch_size", "epochs", "image_size", "base_weight",
               "lr_vision", "lr_head", "weight_decay", "warmup_ratio", "text_weight", "text", "lr_text", "lora_rank",
               "max_length", "selection")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["audit", "train"], default="train")
    p.add_argument("--pairs", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--ct-types", required=True)
    p.add_argument("--ct-feature", default="s4_patch")
    p.add_argument("--exclude", default="", help="parquet with a cxr_image_path column of films to leave out")
    p.add_argument("--vision", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--projection-dim", type=int, default=512)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--base-weight", type=float, default=1.0)
    p.add_argument("--text-weight", type=float, default=0.0, help="0 = LUCAS-CT, 1 = LUCAS-Tri")
    p.add_argument("--text", default="")
    p.add_argument("--lr-text", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--selection", choices=["ct", "text", "mean"], default="mean")
    p.add_argument("--image-size", type=int, default=560)
    p.add_argument("--batch-size", type=int, default=48, help="per GPU")
    p.add_argument("--sub-batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr-vision", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--resume", default="")
    args = p.parse_args()
    if args.text_weight > 0 and not args.text:
        p.error("--text is required when --text-weight > 0")
    return args


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


class SkipBatches(Sampler):
    def __init__(self, sampler, batch_size, skip):
        self.batches, self.skip = BatchSampler(sampler, batch_size, drop_last=True), skip

    def __len__(self):
        return max(0, len(self.batches) - self.skip)

    def __iter__(self):
        for i, batch in enumerate(self.batches):
            if i >= self.skip:
                yield batch


def add_text_columns(frames):
    for frame in frames.values():
        if frame.empty:
            continue
        frame["text_prefix"] = frame.ct_type_name.map(CT_TYPE_PREFIX).fillna(CT_TYPE_PREFIX[""])
        full = (frame.text_prefix + " " + frame.train_text.str.replace(r"\s+", " ", regex=True).str.strip()).str.strip()
        frame["text_id"] = pd.factorize(full, sort=True)[0]


def build_model(args, device):
    vision = AutoModel.from_pretrained(args.vision, dtype=torch.float32)
    if args.gradient_checkpointing:
        vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = CXRCTModel(vision, args.ct_dim, args.projection_dim, args.slots, args.heads)
    if args.text_weight > 0:
        model.attach_text(TextTower(args.text, args.projection_dim, args.lora_rank), args.projection_dim)
    model.to(device)
    if dist.is_initialized():
        for value in model.state_dict().values():
            dist.broadcast(value, src=0)
    return model


def save_checkpoint(path, model, optimizer, scheduler, args, audit, epoch, cursor, step, best, metrics, rank, world):
    if rank == 0:
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "args": vars(args),
                    "epoch": epoch, "cursor": cursor, "step": step, "best": best, "metrics": metrics,
                    "world_size": world, "fingerprint": fingerprint(audit)}, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
    if world > 1:
        dist.barrier()


@torch.no_grad()
def evaluate(model, frame, args, device, rank, world, tokenizer):
    frame = frame.iloc[:args.eval_limit] if args.eval_limit else frame
    dataset = CXRCTDataset(frame, Path(args.embeddings) / f"val_{args.ct_feature}.npy", args.image_size, with_text=tokenizer is not None)
    loader = DataLoader(Subset(dataset, range(rank, len(dataset), world)), batch_size=args.eval_batch_size, num_workers=args.num_workers)
    model.eval()
    outputs, meta = [], []
    for batch in loader:
        extra = tokenize(tokenizer, batch["text"], args.max_length) if tokenizer else ()
        with torch.autocast(device.type, dtype=torch.bfloat16) if device.type == "cuda" else nullcontext():
            encoded = model(batch["pixel_values"].to(device), batch["ct_tokens"].to(device), batch["ct_type"].to(device),
                            *[x.to(device) for x in extra])
        outputs.append(tuple(x.float().cpu() for x in encoded))
        meta.append({k: v for k, v in batch.items() if k not in ("pixel_values", "ct_tokens", "text")})
    parts = [None] * world if rank == 0 else None
    if world > 1:
        dist.gather_object((outputs, meta), parts, dst=0)
    else:
        parts = [(outputs, meta)]
    result = None
    if rank == 0:
        outputs = [o for part in parts for o in part[0]]
        meta = [m for part in parts for m in part[1]]
        arrays = [torch.cat([o[k] for o in outputs]) for k in range(len(outputs[0]))]
        meta = {k: torch.cat([m[k] for m in meta]) for k in meta[0]}
        result = ct_retrieval(*arrays[:3], meta, device=device)
        ct_score = result["selection_score"]
        if tokenizer:
            result["report"] = report_retrieval(arrays[3], arrays[4], meta["image_id"], meta["text_id"])
            text_score = sum(result["report"][d]["r@5"] for d in ("cxr_to_report", "report_to_cxr")) / 2
            result["selection_score"] = {"ct": ct_score, "text": text_score,
                                         "mean": None if ct_score is None else (ct_score + text_score) / 2}[args.selection]
    if world > 1:
        box = [result]
        dist.broadcast_object_list(box, src=0)
        result = box[0]
    model.train()
    return result


def main(args):
    frames, audit = prepare_data(args.pairs, args.embeddings, args.ct_types, args.ct_feature, args.exclude)
    if args.text_weight > 0:
        add_text_columns(frames)
    if int(os.getenv("RANK", "0")) == 0:
        print(json.dumps({"event": "audit", **audit}), flush=True)
    if not audit["ready"] or args.mode == "audit":
        return 0 if audit["ready"] else 2
    args.ct_dim = audit["splits"]["train"]["array"]["shape"][-1]
    device, rank, world = setup(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        changed = [k for k in RESUME_KEYS if checkpoint["args"][k] != getattr(args, k)]
        if changed or checkpoint["world_size"] != world or checkpoint["fingerprint"] != fingerprint(audit):
            raise ValueError(f"cannot resume: settings, GPU count or inputs changed {changed}")
    elif (output / "last.pt").exists():
        raise ValueError(f"{output} already has last.pt; pass --resume")
    model = build_model(args, device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])

    with_text = args.text_weight > 0
    tokenizer = load_tokenizer(args.text) if with_text else None
    dataset = CXRCTDataset(frames["train"], Path(args.embeddings) / f"train_{args.ct_feature}.npy", args.image_size,
                           train=True, seed=args.seed, with_text=with_text)
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=args.seed, drop_last=False)
    per_epoch = len(sampler) // args.batch_size
    text_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("text_tower.text.")]
    heads = [p for n, p in model.named_parameters()
             if p.requires_grad and not n.startswith(("vision.", "text_tower.text."))]
    groups = [{"params": [p for p in model.vision.parameters() if p.requires_grad], "lr": args.lr_vision},
              {"params": heads, "lr": args.lr_head}]
    if text_params:
        groups.append({"params": text_params, "lr": args.lr_text})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    total = args.epochs * per_epoch
    scheduler = cosine_with_warmup(optimizer, total, int(total * args.warmup_ratio))
    epoch0, cursor, step, best, metrics = 0, 0, 0, -1.0, {}
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        epoch0, cursor, step, best, metrics = (checkpoint[k] for k in ("epoch", "cursor", "step", "best", "metrics"))
    if rank == 0:
        write_json(output / "run_config.json", {"args": vars(args), "world_size": world, "audit": audit})

    model.train()
    for epoch in range(epoch0, args.epochs):
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        skip = cursor if epoch == epoch0 else 0
        loader = DataLoader(dataset, batch_sampler=SkipBatches(sampler, args.batch_size, skip), num_workers=args.num_workers,
                            pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(args.seed + rank + epoch * 1_000_003))
        started = time.monotonic()
        next_epoch, next_cursor = epoch, skip
        for number, batch in enumerate(loader, start=skip):
            optimizer.zero_grad(set_to_none=True)
            meta = {k: batch[k].to(device) for k in ("study_id", "patient_id", "ct_type", "positive_ids")}
            text = ()
            if with_text:
                text = tuple(x.to(device) for x in tokenize(tokenizer, batch["text"], args.max_length))
                meta["text_id"] = batch["text_id"].to(device)

            def forward_chunk(a, b):
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    return model(batch["pixel_values"][a:b].to(device, non_blocking=True),
                                 batch["ct_tokens"][a:b].to(device, non_blocking=True), meta["ct_type"][a:b],
                                 *[x[a:b] for x in text])

            def loss_fn(encoded):
                loss, stats = cxr_ct_loss(encoded[:3], meta, model.logit_scale, model.logit_bias, args.base_weight)
                if with_text:
                    t = report_loss(encoded[3], encoded[4], meta["text_id"], model.text_logit_scale, model.text_logit_bias)
                    stats = {**stats, "ct_loss": loss.detach(), "text_loss": t.detach()}
                    loss = loss + args.text_weight * t
                return loss, stats

            loss, stats = cached_backward(forward_chunk, len(batch["study_id"]), args.sub_batch, loss_fn, device)
            average_gradients(model)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            next_epoch, next_cursor = (epoch + 1, 0) if number + 1 == per_epoch else (epoch, number + 1)
            if rank == 0 and (step % args.log_every == 0 or step == 1):
                print(json.dumps({"event": "train", "epoch": epoch + 1, "step": step, "loss": float(loss),
                                  **{k: float(v) for k, v in stats.items()}, "grad_norm": float(grad_norm),
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(output / "last.pt", model, optimizer, scheduler, args, audit,
                                next_epoch, next_cursor, step, best, metrics, rank, world)
            if args.max_steps and step >= args.max_steps:
                break
        metrics = evaluate(model, frames["val"], args, device, rank, world, tokenizer)
        if metrics["selection_score"] is not None and metrics["selection_score"] > best:
            best = metrics["selection_score"]
            save_checkpoint(output / "best.pt", model, optimizer, scheduler, args, audit,
                            next_epoch, next_cursor, step, best, metrics, rank, world)
        if rank == 0:
            write_json(output / "val_retrieval.json", metrics)
            print(json.dumps({"event": "validation", "step": step, **metrics}), flush=True)
        save_checkpoint(output / "last.pt", model, optimizer, scheduler, args, audit,
                        next_epoch, next_cursor, step, best, metrics, rank, world)
        if args.max_steps and step >= args.max_steps:
            break
    if rank == 0:
        selected = output / "best.pt" if (output / "best.pt").exists() else output / "last.pt"
        model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=False)["model"])
        model.vision.save_pretrained(output / "encoder", safe_serialization=True)
        print(json.dumps({"event": "done", "selected": str(selected), "encoder": str(output / "encoder")}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(parse_args()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
