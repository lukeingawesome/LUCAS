"""Train LUCAS-Report (radiograph <-> paired CT report).

    torchrun --standalone --nproc_per_node=5 train_report.py --pairs pairs.parquet --vision dinov2_cxr \
        --text chest2vec_report --output runs/lucas_report
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision.transforms import InterpolationMode, v2
from transformers import AutoModel, get_cosine_schedule_with_warmup

from losses import report_loss
from lucas.encoder import pad_square
from lucas.text import augment_report, epoch_rng, load_tokenizer, tokenize

MEAN, STD = 0.5307, 0.2583


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", required=True)
    p.add_argument("--vision", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--exclude", default="", help="parquet with a cxr_image_path column of films to leave out")
    p.add_argument("--image-size", type=int, default=560)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=48, help="per GPU")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr-vision", type=float, default=2e-5)
    p.add_argument("--lr-text-lora", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--resume", default="")
    return p.parse_args()


def load_split(path, split, exclude=""):
    df = pd.read_parquet(path, columns=["split", "rid", "object_id", "cxr_image_path", "train_text"])
    df = df[df.split.eq(split)].copy()
    df["train_text"] = df.train_text.fillna("").astype(str).str.strip()
    df = df[df.train_text.ne("")].drop_duplicates(["cxr_image_path", "train_text"]).reset_index(drop=True)
    if exclude and Path(exclude).exists():
        df = df[~df.cxr_image_path.isin(set(pd.read_parquet(exclude).cxr_image_path))].reset_index(drop=True)
    normalized = " " + df.train_text.str.replace(r"\s+", " ", regex=True).str.strip()
    df["text_id"] = normalized.map({t: i for i, t in enumerate(sorted(normalized.unique()))})
    return df


class ReportDataset(Dataset):
    def __init__(self, frame, tokenizer, image_size, max_length, train, seed):
        self.df, self.tok, self.max_length, self.train, self.seed, self.epoch = frame, tokenizer, max_length, train, seed, 0
        base = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
        resize = v2.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True)
        if train:
            steps = [*base, v2.RandomChoice([v2.RandomCrop((image_size, image_size)), resize]),
                     v2.RandomApply([v2.RandomAffine(3.0, translate=(0.015, 0.015), interpolation=InterpolationMode.BILINEAR,
                                                     fill=MEAN)], p=0.35),
                     v2.RandomApply([v2.ColorJitter(brightness=0.08, contrast=0.08)], p=0.50)]
        else:
            steps = [*base, resize]
        self.transform = v2.Compose(steps + [v2.Normalize(mean=[MEAN] * 3, std=[STD] * 3)])

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(row.cxr_image_path) as image:
            pixels = self.transform(pad_square(image))
        text = augment_report(row.train_text, epoch_rng(self.seed, self.epoch, index)) if self.train else row.train_text
        return pixels, text, int(row.text_id)

    def collate(self, batch):
        images, texts, ids = zip(*batch)
        input_ids, attention_mask = tokenize(self.tok, texts, self.max_length)
        return {"pixel_values": torch.stack(images), "input_ids": input_ids, "attention_mask": attention_mask,
                "text_ids": torch.tensor(ids)}


class CXRReportModel(nn.Module):
    def __init__(self, vision_path, text_path, projection_dim=512, lora_rank=16, lora_alpha=32):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        self.vision = AutoModel.from_pretrained(vision_path, dtype=torch.float32)
        self.vision.embeddings.mask_token.requires_grad_(False)
        self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        text = AutoModel.from_pretrained(text_path, trust_remote_code=True, dtype=torch.bfloat16)
        self.text = get_peft_model(text, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        text.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        width = self.vision.config.hidden_size
        self.image_projection = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, projection_dim, bias=False))
        self.text_projection = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, projection_dim, bias=False))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def forward(self, pixel_values, input_ids, attention_mask):
        tokens = self.vision(pixel_values=pixel_values, interpolate_pos_encoding=True).last_hidden_state
        image = torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1).float()
        text = self.text(input_ids=input_ids, attention_mask=attention_mask, normalize=False).pooler_output.float()
        return F.normalize(self.image_projection(image), dim=-1), F.normalize(self.text_projection(text), dim=-1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    images, texts, ids = [], [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            i, t = model(batch["pixel_values"].to(device), batch["input_ids"].to(device), batch["attention_mask"].to(device))
        images.append(i.cpu())
        texts.append(t.cpu())
        ids.append(batch["text_ids"])
    images, texts, ids = torch.cat(images), torch.cat(texts), torch.cat(ids)
    out = {}
    for direction, q, c in (("i2t", images, texts), ("t2i", texts, images)):
        hits = {1: 0, 5: 0, 10: 0}
        for start in range(0, len(q), 512):
            top = (q[start:start + 512].to(device) @ c.to(device).T).topk(10, dim=1).indices.cpu()
            match = ids[top].eq(ids[start:start + len(top), None])
            for k in hits:
                hits[k] += int(match[:, :k].any(1).sum())
        out.update({f"{direction}_r@{k}": v / len(q) for k, v in hits.items()})
    model.train()
    return out


def trainable_state(model):
    keep = ("vision.", "image_projection.", "text_projection.", "logit_")
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(keep) or "lora_" in k}


def main(args):
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (output / "run_config.json").write_text(json.dumps({"args": vars(args), "world_size": world}, indent=1))

    tok = load_tokenizer(args.text)
    train_df, val_df = load_split(args.pairs, "train", args.exclude), load_split(args.pairs, "val", args.exclude)
    train_ds = ReportDataset(train_df, tok, args.image_size, args.max_length, True, args.seed)
    val_ds = ReportDataset(val_df, tok, args.image_size, args.max_length, False, args.seed)
    sampler = DistributedSampler(train_ds, world, rank, shuffle=True, seed=args.seed) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=train_ds.collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=max(1, args.num_workers // 2),
                            pin_memory=True, collate_fn=val_ds.collate)

    model = CXRReportModel(args.vision, args.text).to(device)
    raw = model
    if world > 1:
        model = DDP(model, device_ids=[local], broadcast_buffers=False)
    groups = [{"params": [p for p in raw.vision.parameters() if p.requires_grad], "lr": args.lr_vision},
              {"params": [p for p in raw.text.parameters() if p.requires_grad], "lr": args.lr_text_lora},
              {"params": [*raw.image_projection.parameters(), *raw.text_projection.parameters(), raw.logit_scale, raw.logit_bias],
               "lr": args.lr_head}]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay, betas=(0.9, 0.98), eps=1e-6)
    total = len(train_loader) * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total * args.warmup_ratio), total)
    step, start_epoch, best = 0, 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best = ckpt["epoch"], ckpt["step"], ckpt["best"]

    def save(path, epoch, metrics):
        torch.save({"model": trainable_state(raw), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "metrics": metrics, "args": vars(args)}, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        if sampler:
            sampler.set_epoch(epoch)
        started, running = time.time(), 0.0
        for i, batch in enumerate(train_loader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                image, text = model(batch["pixel_values"].to(device, non_blocking=True),
                                    batch["input_ids"].to(device, non_blocking=True),
                                    batch["attention_mask"].to(device, non_blocking=True))
                loss = report_loss(image, text, batch["text_ids"].to(device), raw.logit_scale, raw.logit_bias)
            loss.backward()
            running += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if rank == 0 and step % 50 == 0:
                print(json.dumps({"epoch": epoch + 1, "step": step, "loss": running / (i + 1),
                                  "seconds": round(time.time() - started, 1)}), flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if world > 1:
            dist.barrier()
        if rank == 0:
            metrics = evaluate(raw, val_loader, device)
            print(json.dumps({"epoch": epoch + 1, "step": step, **metrics}), flush=True)
            score = (metrics["i2t_r@1"] + metrics["t2i_r@1"]) / 2
            if score > best:
                best = score
                save(output / "best.pt", epoch + 1, metrics)
            save(output / "last.pt", epoch + 1, metrics)
        if world > 1:
            dist.barrier()
        if args.max_steps and step >= args.max_steps:
            break
    if rank == 0:
        raw.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=False)["model"], strict=False)
        raw.vision.save_pretrained(output / "encoder", safe_serialization=True)
        print(json.dumps({"event": "done", "encoder": str(output / "encoder")}), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
