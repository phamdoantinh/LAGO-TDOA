"""P1 training variants and validation views (doc 2.12, 5.3); p_TDoA re-solved without ground truth.
The views depend only on the data and fixed seeds, so they are cached once in cache/views.npz for all variants."""
import numpy as np

from ..config import PRIOR, Q
from ..paths import P, log
from .splits import fold_ids
from .tdoa import solve_many


def drop_masks(avail, rng):
    """One drop pattern per block of 64 consecutive packets; each anchor dropped with p = 0.3, at least 3 anchors kept."""
    p, block, m = PRIOR["drop_p"], PRIOR["drop_block_packets"], PRIOR["min_anchors"]
    N, A = avail.shape
    out = avail.copy()
    for b0 in range(0, N, block):
        drop = rng.random(A) < p
        for i in range(b0, min(N, b0 + block)):
            a = avail[i]
            keep = a & ~drop
            if keep.sum() < m:
                lost = np.flatnonzero(a & drop)
                rng.shuffle(lost)
                keep[lost[:m - keep.sum()]] = True
            out[i] = keep
    return out


def make_views(d, anchors, n_ext, bounds):
    """Variant 0 original | 1..8 dropout | 9..16 dropout + per-anchor offsets per block | 17 view D | 18 view O.
    The P1 prior trains on variants 0..16. Random draws in the same order as the PA1 study."""
    path = P.cache / "views.npz"
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    N, A = d["avail"].shape
    V0, V1 = PRIOR["drop_variants"], Q["off_variants"]
    nV = V0 + V1 + 3
    av = np.repeat(d["avail"][None], nV, 0)
    td = np.repeat(d["tdoa"][None].astype(np.float32), nV, 0)
    off = np.zeros((nV, N, A), np.float32)
    rng = np.random.default_rng(PRIOR["drop_seed"])
    for v in range(1, V0 + 1):
        av[v] = drop_masks(d["avail"], rng)
    rng = np.random.default_rng(Q["off_seed"])
    blk = np.arange(N) // Q["off_block"]
    for v in range(V0 + 1, V0 + V1 + 1):
        av[v] = drop_masks(d["avail"], rng)
        off[v] = rng.normal(0, Q["sigma_off"], (blk.max() + 1, A))[blk]
    vD, vO = nV - 2, nV - 1
    av[vD] = drop_masks(d["avail"], np.random.default_rng(Q["view_seed_D"]))
    av[vO] = av[vD]
    off_fold = np.random.default_rng(Q["view_seed_O"]).normal(0, Q["sigma_off"], (PRIOR["folds"], n_ext)).astype(np.float32)
    off[vO] = off_fold[fold_ids(N)][:, :A]
    jobs, where = [], []
    for v in range(1, nV):
        need = np.ones(N, bool) if off[v].any() else (av[v] != d["avail"]).any(1)
        for i in np.flatnonzero(need):
            keep = av[v, i]
            jobs.append(((d["dt_m"][i] + off[v, i])[keep].astype(float), anchors[keep].astype(float)))
            where.append((v, i))
    log(f"views: solving {len(jobs)} GT-free TDoA fixes")
    for (v, i), (x, _) in zip(where, solve_many(jobs, bounds)):
        td[v, i] = x
    out = {"avail": av, "tdoa": td, "off_fold": off_fold, "n_train": np.int64(V0 + V1 + 1), "vD": np.int64(vD), "vO": np.int64(vO)}
    np.savez_compressed(path, **out)
    log(f"views: anchors/packet original {d['avail'].sum(1).mean():.2f}, dropout {av[vD].sum(1).mean():.2f}")
    return out


def view_arrays(view, fold, g, L, views, c):
    """Inputs of blocks 3-4 for validation view S, D or O (15 common anchors)."""
    av, rho = L["avail"][g][:, :c].copy(), L["rho"][g][:, :c].astype(np.float64)
    if view in ("D", "O"):
        av = views["avail"][int(views["vD"])][g]
    if view == "O":
        rho = rho + views["off_fold"][fold][None, :c]
    return rho, av
