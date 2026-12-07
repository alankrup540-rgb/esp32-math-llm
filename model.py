"""Small character-level transformer (no biases, RMSNorm, ReLU, tied output layer)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import BLOCK, V


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w


class Layer(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.n1, self.n2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.w1, self.w2 = nn.Linear(d, ff, bias=False), nn.Linear(ff, d, bias=False)


class Net(nn.Module):
    def __init__(self, d=192, layers=6, heads=6, ff=768):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, ff=ff)
        self.d, self.h = d, heads
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.zeros(BLOCK, d))
        self.layers = nn.ModuleList(Layer(d, ff) for _ in range(layers))
        self.nf = nn.Parameter(torch.ones(d))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos[:T]
        hd = self.d // self.h
        for L in self.layers:
            h = rms(x, L.n1)
            q, k, v = (f(h).view(B, T, self.h, hd).transpose(1, 2) for f in (L.wq, L.wk, L.wv))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + L.wo(a.transpose(1, 2).reshape(B, T, self.d))
            x = x + L.w2(F.relu(L.w1(rms(x, L.n2))))
        return rms(x, self.nf) @ self.tok.weight.T

    def count(self):
        return sum(p.numel() for p in self.parameters())
