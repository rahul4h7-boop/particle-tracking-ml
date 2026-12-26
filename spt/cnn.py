"""A small multi-task 1-D convolutional network on raw trajectory increments.

Input: per-frame displacements (dx, dy), rescaled by their RMS, plus the step length.
Output: (a) logits over the 4 motion models, (b) the anomalous exponent alpha.
Alpha loss is only applied to fBM/CTRW tracks, where alpha is defined.
Global average + max pooling makes the network work for any trajectory length.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .features import normalise


def to_input(xy: np.ndarray) -> torch.Tensor:
    d = np.diff(normalise(xy), axis=1)
    step = np.linalg.norm(d, axis=-1, keepdims=True)
    x = np.concatenate([d, step], axis=-1)            # (B, N-1, 3)
    return torch.tensor(x.transpose(0, 2, 1), dtype=torch.float32)


class Block(nn.Module):
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, 3, padding=dilation, dilation=dilation)
        self.bn = nn.BatchNorm1d(c_out)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return torch.relu(self.bn(self.conv(x))) + self.skip(x)


class TrajNet(nn.Module):
    def __init__(self, n_classes: int = 4, width: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            Block(3, width, 1), Block(width, width, 2), Block(width, width, 4),
            Block(width, width, 8), Block(width, width, 16),
        )
        self.head = nn.Sequential(nn.Linear(2 * width + 1, 128), nn.ReLU(), nn.Dropout(0.1))
        self.cls = nn.Linear(128, n_classes)
        self.reg = nn.Linear(128, 1)

    def forward(self, x):
        h = self.body(x)
        n = torch.full((x.shape[0], 1), float(np.log(x.shape[-1] + 1)))
        z = self.head(torch.cat([h.mean(-1), h.amax(-1), n], dim=1))
        return self.cls(z), self.reg(z).squeeze(-1)


def train(buckets, epochs=12, batch=256, lr=2e-3, seed=0, log=print):
    """buckets: list of (X tensor, y_class array, alpha array) of equal length within a bucket."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = TrajNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n_batches = sum(int(np.ceil(len(b[1]) / batch)) for b in buckets)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches)
    ce = nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train()
        jobs = []
        for bi, (X, y, a) in enumerate(buckets):
            idx = rng.permutation(len(y))
            jobs += [(bi, idx[i : i + batch]) for i in range(0, len(y), batch)]
        rng.shuffle(jobs)
        tot = 0.0
        for bi, ix in jobs:
            X, y, a = buckets[bi]
            logits, ahat = net(X[ix])
            yt = torch.tensor(y[ix]); at = torch.tensor(a[ix], dtype=torch.float32)
            m = ~torch.isnan(at)
            loss = ce(logits, yt)
            if m.any():
                loss = loss + 2.0 * nn.functional.smooth_l1_loss(ahat[m], at[m], beta=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        log(f"  epoch {ep + 1:2d}/{epochs}  loss {tot / len(jobs):.4f}")
    return net


@torch.no_grad()
def predict(net, X, batch=1024):
    net.eval()
    ps, als = [], []
    for i in range(0, X.shape[0], batch):
        lg, a = net(X[i : i + batch])
        ps.append(torch.softmax(lg, -1).numpy()); als.append(a.numpy())
    return np.concatenate(ps), np.concatenate(als)
