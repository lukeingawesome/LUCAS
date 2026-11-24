import math

import torch
from torch import nn
from torch.nn import functional as F


class ProtocolPool(nn.Module):
    """Attention pooling with one learned query set per CT protocol (non-contrast, contrast, low-dose)."""

    def __init__(self, in_dim, out_dim=512, slots=4, heads=8):
        super().__init__()
        self.slots = slots
        self.input = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim))
        self.queries = nn.Parameter(torch.randn(slots, out_dim) * 0.02)
        self.protocol = nn.Embedding(3, out_dim)
        nn.init.normal_(self.protocol.weight, std=0.02)
        self.attention = nn.MultiheadAttention(out_dim, heads, dropout=0, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(slots * out_dim), nn.Linear(slots * out_dim, out_dim, bias=False))

    def forward(self, tokens, ct_type=None):
        kv = self.input(tokens.float())
        batch = len(tokens)
        if ct_type is None:
            query = (self.queries[None] + self.protocol.weight[:, None]).reshape(3 * self.slots, -1)[None].expand(batch, -1, -1)
            pooled, _ = self.attention(query, kv, kv, need_weights=False)
            pooled = (pooled + query).reshape(batch, 3, -1)
        else:
            query = self.queries[None] + self.protocol(ct_type)[:, None]
            pooled, _ = self.attention(query, kv, kv, need_weights=False)
            pooled = (pooled + query).flatten(1)
        return F.normalize(self.output(pooled).float(), dim=-1)


class CXRCTModel(nn.Module):
    def __init__(self, vision, ct_dim, projection_dim=512, slots=4, heads=8):
        super().__init__()
        self.vision = vision
        width = vision.config.hidden_size
        self.image_projection = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, projection_dim, bias=False))
        self.image_pool = ProtocolPool(width, projection_dim, slots, heads)
        self.ct_pool = ProtocolPool(ct_dim, projection_dim, slots, heads)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))
        if hasattr(getattr(vision, "embeddings", None), "mask_token"):
            vision.embeddings.mask_token.requires_grad_(False)
        self.text_tower = None

    def attach_text(self, text_tower, projection_dim=512):
        width = self.vision.config.hidden_size
        self.text_tower = text_tower
        self.image_text_projection = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, projection_dim, bias=False))
        self.text_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.text_logit_bias = nn.Parameter(torch.tensor(-10.0))

    def forward(self, pixel_values, ct_tokens, ct_type, input_ids=None, attention_mask=None):
        tokens = self.vision(pixel_values=pixel_values, interpolate_pos_encoding=True).last_hidden_state.float()
        pooled = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), dim=-1)
        base = F.normalize(self.image_projection(pooled).float(), dim=-1)
        conditioned = self.image_pool(tokens)
        ct = self.ct_pool(ct_tokens, ct_type)
        if self.text_tower is None:
            return base, conditioned, ct
        cxr_text = F.normalize(self.image_text_projection(pooled).float(), dim=-1)
        return base, conditioned, ct, cxr_text, self.text_tower.encode(input_ids, attention_mask)
