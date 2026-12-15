"""FX-traceable full-prefix oracle for the single-sequence CPU decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.width = width
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ln2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        qkv = self.qkv(self.ln1(x)).reshape(-1, 3, self.heads, self.dim)
        q, k, v = (qkv[:, i].transpose(0, 1) for i in range(3))
        scores = (q @ k.transpose(-1, -2)) * self.dim**-0.5
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
        attn = scores.masked_fill(mask, float("-inf")).softmax(-1)
        ctx = (attn @ v).transpose(0, 1).reshape(-1, self.width)
        x = x + self.proj(ctx)
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, context=128, width=64, heads=4, layers=2, vocab=256):
        super().__init__()
        if min(context, width, heads, layers, vocab) < 1 or width % heads:
            raise ValueError("invalid GPT dimensions")
        self.heads = heads
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.final = nn.LayerNorm(width)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids, positions):
        x = self.token(ids) + self.position(positions)
        for layer in self.blocks:
            x = layer(x)
        return F.linear(self.final(x), self.token.weight)
