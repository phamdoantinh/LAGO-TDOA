"""Folds and causal windows (doc 2.8, 5.2)."""
import numpy as np

from ..config import PRIOR


class Split:
    """For every packet of gidx, W holds the last K packets of the same segment (-1 = none). A segment breaks at a
    time gap > 2 s and wherever packets were removed (other split, buffer), so windows never cross a split."""

    def __init__(self, t_all, gidx, K):
        self.gidx = np.asarray(gidx)
        self.t = t_all[self.gidx]
        brk = np.r_[True, (np.diff(self.t) > PRIOR["gap_s"]) | (np.diff(self.gidx) != 1)]
        self.seg = np.cumsum(brk)
        pos = np.arange(len(self.gidx))
        W = pos[:, None] - np.arange(K - 1, -1, -1)[None]
        ok = (W >= 0) & (self.seg[np.clip(W, 0, None)] == self.seg[:, None])
        self.W = np.where(ok, W, -1)


def make_folds(t):
    """doc 5.2: 5 contiguous-time folds of equal size; training packets within 5 s of the validation fold are dropped."""
    n = len(t)
    edges = np.linspace(0, n, PRIOR["folds"] + 1).round().astype(int)
    out = []
    for f in range(PRIOR["folds"]):
        val = np.zeros(n, bool)
        val[edges[f]:edges[f + 1]] = True
        t0, t1 = t[edges[f]], t[edges[f + 1] - 1]
        near = (t >= t0 - PRIOR["buffer_s"]) & (t <= t1 + PRIOR["buffer_s"]) & ~val
        out.append((np.flatnonzero(~val & ~near), np.flatnonzero(val)))
    return out


def fold_ids(n):
    edges = np.linspace(0, n, PRIOR["folds"] + 1).round().astype(int)
    return np.searchsorted(edges, np.arange(n), side="right") - 1


def audit(tr, va, t_all):
    assert np.intersect1d(tr.gidx, va.gidx).size == 0, "train and validation overlap"
    tt, tv = np.sort(t_all[tr.gidx]), t_all[va.gidx]
    j = np.clip(np.searchsorted(tt, tv), 1, len(tt) - 1)
    gap = np.minimum(np.abs(tt[j] - tv), np.abs(tt[j - 1] - tv)).min()
    assert gap >= PRIOR["buffer_s"] - 1e-6, f"train packet {gap:.2f} s from validation"
    for sp in (tr, va):
        valid = sp.W >= 0
        member = np.where(valid, sp.W, 0)
        assert (sp.W[:, -1] == np.arange(len(sp.gidx))).all()
        assert (sp.seg[member][valid] == np.broadcast_to(sp.seg[:, None], sp.W.shape)[valid]).all(), "window crosses a segment"
        assert (sp.t[member][valid] <= np.broadcast_to(sp.t[:, None], sp.W.shape)[valid] + 1e-3).all(), "window uses a future packet"
        assert (np.diff(sp.gidx[member], axis=1)[valid[:, 1:] & valid[:, :-1]] == 1).all(), "window not contiguous"
    return float(gap)
