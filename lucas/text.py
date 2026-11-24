import random
import re

import torch
from torch import nn
from torch.nn import functional as F

SECTION_RE = re.compile(r"^\s*\[([^]]+)\]\s*$")
ITEM_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
CT_TYPE_PREFIX = {"ldct": "Low-dose chest CT.", "contrast": "Contrast-enhanced chest CT.",
                  "non-contrast": "Non-contrast chest CT.", "": "Chest CT."}


def split_units(line):
    line = ITEM_RE.sub("", line.strip())
    return [x.strip() for x in SENTENCE_RE.split(line) if x.strip()]


def augment_report(text, rng):
    """Shuffle sentences within each [section], or across the report when it has no sections."""
    text = str(text or "").strip()
    if not text:
        return text
    sections, current, structured = [], [], False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if SECTION_RE.match(line):
            structured = True
            if current:
                sections.append(current)
            current = []
            continue
        current.extend(split_units(line))
    if current:
        sections.append(current)
    if not sections:
        return text
    if structured:
        out = []
        for units in sections:
            rng.shuffle(units)
            out.extend(units)
    else:
        out = [x for units in sections for x in units]
        rng.shuffle(out)
    return " ".join(out)


def epoch_rng(seed, epoch, index):
    return random.Random(seed + epoch * 1_000_003 + index)


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize(tok, texts, max_length):
    """End-of-document token appended, then left padding (last-token pooling)."""
    raw = tok(list(texts), padding=False, truncation=True, max_length=max_length - 1,
              add_special_tokens=False, return_attention_mask=False)["input_ids"]
    eod = tok.convert_tokens_to_ids("<|endoftext|>")
    if eod is None or eod < 0:
        eod = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eod
    seqs = [x + [eod] for x in raw]
    width = max(len(x) for x in seqs)
    input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in seqs], dtype=torch.long)
    attention_mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in seqs], dtype=torch.long)
    return input_ids, attention_mask


class TextTower(nn.Module):
    def __init__(self, path, projection_dim=512, lora_rank=16, lora_alpha=32, gradient_checkpointing=False):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel
        base = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16)
        lora = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.05, bias="none",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        self.text = get_peft_model(base, lora)
        if gradient_checkpointing:
            base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.text_projection = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, projection_dim, bias=False))

    def encode(self, input_ids, attention_mask):
        out = self.text(input_ids=input_ids, attention_mask=attention_mask, normalize=False)
        return F.normalize(self.text_projection(out.pooler_output.float()).float(), dim=-1)
