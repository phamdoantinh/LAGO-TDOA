"""Training wrappers around lago_pkg.training for experiments."""
from pathlib import Path

import numpy as np
import torch

from lago_pkg.data.cache import links_gpu, to_gpu
from lago_pkg.data.splits import Split, audit
from lago_pkg.models.prior import PriorNet
from lago_pkg.paths import P
from lago_pkg.training.train_link import train_link
from lago_pkg.training.train_prior import train_prior


def train_priors(ctx, out_dir, pool, window, seed_base=None):
    """Train priors across all folds into out_dir using lago_pkg.training.train_prior."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_out = P.out
    P.out = out_dir
    ds = to_gpu(ctx.racks, ctx.views["avail"], ctx.views["tdoa"], ctx.dev)
    r2 = to_gpu(ctx.racks2, ctx.racks2["avail"][None], ctx.racks2["tdoa"][None], ctx.dev)
    te = Split(ctx.racks2["t"], np.arange(len(ctx.racks2["t"])), window)
    runs = []
    try:
        for f in ctx.folds:
            tr = Split(ctx.racks["t"], ctx.fold_sets[f][0], window)
            va = Split(ctx.racks["t"], ctx.fold_sets[f][1], window)
            assert tr.W.shape[1] == window
            audit(tr, va, ctx.racks["t"])
            seed = None if seed_base is None else seed_base + f
            runs.append(train_prior(f, pool, ds, r2, tr, va, te, ctx.anchors, ctx.scale, ctx.dev, ctx.epochs, ctx.views, seed=seed))
    finally:
        P.out = saved_out
        del ds, r2
        torch.cuda.empty_cache()
    return [{k: r[k] for k in ("fold", "seed", "best_epoch", "best_val_mse", "seconds", "train_variants")} for r in runs]


def train_links_seeded(ctx, out_dir, seed_base):
    """Train LinkNet across all folds into out_dir with explicit seed = seed_base + fold."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_out = P.out
    P.out = out_dir
    Lg, L2g = links_gpu(ctx.L, ctx.dev), links_gpu(ctx.L2, ctx.dev)
    try:
        for f in ctx.folds:
            train_link(f, ctx.L, Lg, L2g, ctx.racks, ctx.fold_sets[f][0], ctx.fold_sets[f][1], ctx.c, ctx.dev, ctx.link_epochs, seed=seed_base + f)
    finally:
        P.out = saved_out
        del Lg, L2g
        torch.cuda.empty_cache()


def load_priornet(ctx, path):
    m = PriorNet(ctx.anchors, ctx.scale).to(ctx.dev)
    m.load_state_dict(torch.load(path, map_location=ctx.dev))
    m.eval()
    return m
