import torch
from torch import nn
from torch.nn import functional as F


class TransformerBlock(nn.Module):
    """Fixed-shape pre-LN causal attention followed by a residual FFN."""

    def __init__(self, bench=False):
        super().__init__()
        b, s, d, h, f = (2, 128, 256, 4, 1024) if bench else (1, 8, 32, 2, 64)
        self.shape = (b, s, d)
        self.head_shape = (b, s, h, d // h)
        self.scale = (d // h) ** -0.5
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.up = nn.Linear(d, f)
        self.down = nn.Linear(f, d)
        self.register_buffer("mask", torch.triu(torch.full((s, s), -1e9), diagonal=1))

    def heads(self, x):
        return x.reshape(self.head_shape).transpose(1, 2)

    def forward(self, x):
        u = self.ln1(x)
        q, k, v = self.heads(self.q(u)), self.heads(self.k(u)), self.heads(self.v(u))
        scores = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(scores + self.mask, dim=-1)
        context = (attn @ v).transpose(1, 2).contiguous().reshape(self.shape)
        x1 = x + self.out(context)
        return x1 + self.down(F.gelu(self.up(self.ln2(x1)), approximate="none"))
