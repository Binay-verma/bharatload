"""Neural network trained from scratch on the same data: one encoder-decoder GRU for all series, nine deciles out.

Encoder: the last 56 days (log demand minus the last week's level, temperature, public holiday, weekday, season).
Decoder: the next 14 days (temperature as known at the origin, holiday flags, weekday, season).
"""
import numpy as np
import torch
from torch import nn

import core

LEVELS = torch.arange(1, 10) / 10
CTX = 56


class Net(nn.Module):
    def __init__(self, n_series, enc_in, dec_in, n_flags, hidden=96, emb=8):
        super().__init__()
        self.emb = nn.Embedding(n_series, emb)
        self.flag = nn.Linear(n_flags, 8, bias=False) if n_flags else None
        self.enc = nn.GRU(enc_in + emb, hidden, batch_first=True)
        self.dec = nn.GRU(dec_in + emb + (8 if n_flags else 0), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + emb, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 9))

    def forward(self, xe, xd, fl, sid):
        e = self.emb(sid)
        h = self.enc(torch.cat([xe, e[:, None].expand(-1, xe.shape[1], -1)], -1))[1]
        d = [xd, e[:, None].expand(-1, xd.shape[1], -1)]
        if self.flag is not None:
            d.append(self.flag(fl))
        o = self.dec(torch.cat(d, -1), h)[0]
        q = self.head(torch.cat([o, e[:, None].expand(-1, o.shape[1], -1)], -1))
        mid = q[..., 4:5]                                    # deciles that cannot cross: steps up and down from the median
        up = torch.cumsum(nn.functional.softplus(q[..., 5:]), -1)
        dn = torch.cumsum(nn.functional.softplus(q[..., :4].flip(-1)), -1).flip(-1)
        return torch.cat([mid - dn, mid, mid + up], -1) * 0.05


class Data:
    """Arrays by series for fast window slicing. temp / tempfc: observed and horizon-specific temperatures or None."""

    def __init__(self, ly, pooled, typed, temp, names, use_flags=True, use_temp=True):
        self.names, self.idx = names, ly.index
        self.Y = ly[names].to_numpy(np.float32)
        c = np.cumsum(np.vstack([np.zeros((1, len(names))), self.Y]), 0)
        self.L = np.full(self.Y.shape, np.nan, np.float32)
        self.L[6:] = (c[7:] - c[:-7]) / 7
        dow = ly.index.dayofweek.to_numpy()
        ang = 2 * np.pi * ly.index.dayofyear.to_numpy() / 365.25
        self.cal = np.concatenate([np.eye(7)[dow], np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1)], 1).astype(np.float32)
        self.typed = typed.astype(np.float32)
        self.pool = np.stack([pooled[s][:, 0] for s in names], 1).astype(np.float32)
        self.use_flags, self.use_temp = use_flags, use_temp
        if use_temp:
            t = temp[names].to_numpy(np.float32)
            ref = t[:1460]
            self.mu, self.sd = np.nanmean(ref, 0), np.nanstd(ref, 0) + .5
            self.T = (t - self.mu) / self.sd
        self.scale = 0.05

    def enc_dim(self):
        return 1 + 11 + int(self.use_flags) + int(self.use_temp)

    def dec_dim(self):
        return 11 + int(self.use_flags) + 2 * int(self.use_temp)

    def batch(self, t, j, tfc=None):
        """t, j: arrays of origins and series numbers; tfc: function (h) -> standardised date x series temperature."""
        w = t[:, None] + np.arange(-CTX + 1, 1)[None]
        f = t[:, None] + np.arange(1, core.H + 1)[None]
        L = self.L[t, j][:, None]
        xe = [((self.Y[w, j[:, None]] - L) / self.scale)[..., None], self.cal[w]]
        xd = [self.cal[f]]
        if self.use_flags:
            xe.append(self.pool[w, j[:, None]][..., None]); xd.append(self.pool[f, j[:, None]][..., None])
        if self.use_temp:
            T7 = self.T[t[:, None] - np.arange(7)[None], j[:, None]].mean(1, keepdims=True)
            xe.append((self.T[w, j[:, None]] - T7)[..., None])
            F = self.T[f, j[:, None]] if tfc is None else np.stack([tfc[h][t + h, j] for h in range(1, core.H + 1)], 1)
            xd += [(F - T7)[..., None], F[..., None]]
        z = (self.Y[f, j[:, None]] - L) if tfc is None or f.max() < len(self.Y) else None
        to = lambda a: torch.from_numpy(np.concatenate(a, -1).astype(np.float32))
        return to(xe), to(xd), torch.from_numpy(self.typed[f]), torch.from_numpy(j.astype(np.int64)), z


def train(D, origins, epochs=14, per_epoch=30000, seed=0, lr=2e-3, hidden=96, bs=256, make=None):
    """make: another network with the same inputs and outputs (attention.py)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = (make or Net)(len(D.names), D.enc_dim(), D.dec_dim(), D.typed.shape[1] if D.use_flags else 0, hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * (per_epoch // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    age = (origins.max() - origins) / 730.0
    p = 0.5 ** age; p = p / p.sum()                          # recent days are drawn more often (half-life two years)
    net.train()
    for _ in range(epochs):
        for _ in range(per_epoch // bs):
            t = rng.choice(origins, bs, p=p); j = rng.integers(0, len(D.names), bs)
            xe, xd, fl, sid, z = D.batch(t, j)
            q = net(xe, xd, fl, sid)
            e = torch.from_numpy(z)[..., None] - q
            loss = torch.maximum(LEVELS * e, (LEVELS - 1) * e).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sch.step()
    return net.eval()


@torch.no_grad()
def predict(net, D, origins, tfc=None, bs=1024):
    """Log deciles [origin, series, horizon, 9]."""
    n, m = len(origins), len(D.names)
    t = np.repeat(origins, m); j = np.tile(np.arange(m), n)
    out = []
    for a in range(0, len(t), bs):
        xe, xd, fl, sid, _ = D.batch(t[a:a + bs], j[a:a + bs], tfc)
        out.append(net(xe, xd, fl, sid).numpy() + D.L[t[a:a + bs], j[a:a + bs]][:, None, None])
    return np.concatenate(out).reshape(n, m, core.H, 9)
