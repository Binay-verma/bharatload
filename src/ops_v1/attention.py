"""Transformer trained from scratch on the same data, inputs, loss and training days as the recurrent network (gru.py).

Encoder: self-attention over the last 56 days, either one token per day or one per week (patch = 7). Decoder: the next 14 days with the inputs that are
known in advance (temperature forecast, calendar, festivals) attend to each other and to the encoder. Nine deciles out, one network for all series.
Added during the audit of the paper (exploratory).
"""
import torch
from torch import nn

import core
from gru import CTX


class Block(nn.Module):
    """Normalisation before every part, as is usual today; the decoder block has a second attention to the past days."""

    def __init__(self, width, heads, drop, cross):
        super().__init__()
        self.n1, self.att = nn.LayerNorm(width), nn.MultiheadAttention(width, heads, dropout=drop, batch_first=True)
        self.n2, self.cross = (nn.LayerNorm(width), nn.MultiheadAttention(width, heads, dropout=drop, batch_first=True)) if cross else (None, None)
        self.n3, self.ff = nn.LayerNorm(width), nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, x, past=None):
        y = self.n1(x)
        x = x + self.drop(self.att(y, y, y, need_weights=False)[0])
        if self.cross is not None:
            x = x + self.drop(self.cross(self.n2(x), past, past, need_weights=False)[0])
        return x + self.drop(self.ff(self.n3(x)))


class Net(nn.Module):
    def __init__(self, n_series, enc_in, dec_in, n_flags, hidden=96, emb=8, layers=2, heads=4, drop=.1, patch=7):
        super().__init__()
        self.emb = nn.Embedding(n_series, emb)
        self.flag = nn.Linear(n_flags, 8, bias=False) if n_flags else None
        self.patch = patch
        self.ie, self.id = nn.Linear(patch * enc_in + emb, hidden), nn.Linear(dec_in + emb + (8 if n_flags else 0), hidden)
        self.pe, self.pd = nn.Parameter(torch.randn(CTX // patch, hidden) * .02), nn.Parameter(torch.randn(core.H, hidden) * .02)
        self.enc = nn.ModuleList(Block(hidden, heads, drop, False) for _ in range(layers))
        self.dec = nn.ModuleList(Block(hidden, heads, drop, True) for _ in range(layers))
        self.ne, self.nd = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(hidden + emb, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 9))

    def forward(self, xe, xd, fl, sid):
        e = self.emb(sid)
        wide = lambda x: e[:, None].expand(-1, x.shape[1], -1)
        xe = xe.reshape(xe.shape[0], CTX // self.patch, -1)
        x = self.ie(torch.cat([xe, wide(xe)], -1)) + self.pe
        for b in self.enc:
            x = b(x)
        x = self.ne(x)
        d = [xd, wide(xd)] + ([self.flag(fl)] if self.flag is not None else [])
        o = self.id(torch.cat(d, -1)) + self.pd
        for b in self.dec:
            o = b(o, x)
        q = self.head(torch.cat([self.nd(o), wide(xd)], -1))
        mid = q[..., 4:5]                                    # deciles that cannot cross, as in gru.py
        up = torch.cumsum(nn.functional.softplus(q[..., 5:]), -1)
        dn = torch.cumsum(nn.functional.softplus(q[..., :4].flip(-1)), -1).flip(-1)
        return torch.cat([mid - dn, mid, mid + up], -1) * 0.05
