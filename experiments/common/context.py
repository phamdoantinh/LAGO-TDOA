"""Shared experiment context: loads cache, views.npz, official runs, and manages output directories."""
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lago_pkg.config import LAGO, PRIOR, Q, VIEWS, apply_variant, out_dir_for
from lago_pkg.data.cache import setup as cache_setup
from lago_pkg.data.splits import make_folds
from lago_pkg.paths import P, ROOT

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")


def load_prior_dir(d, folds, fold_sets, prefix="P1"):
    mu_val, mu_r2 = {}, {}
    for f in folds:
        with np.load(Path(d) / f"{prefix}_f{f}.npz") as z:
            assert (z["val_gidx"] == fold_sets[f][1]).all(), f"{d}: validation packets differ in fold {f}"
            mu_val[f] = {v: z[f"val_{v}"].astype(np.float64) for v in VIEWS}
            mu_r2[f] = z["r2_pred"].astype(np.float64)
    return mu_val, mu_r2


def load_links(d, folds):
    return {f: dict(np.load(Path(d) / f"link_f{f}.npz")) for f in folds}


def load_context(variant="lago", smoke=False, out_dir=None, official_dir=None, cache_dir=None, baseline_dir=None):
    """Load prepared tensors, views, and official trained artifacts into a shared context object."""
    apply_variant(variant, out=official_dir, cache=cache_dir)
    off = Path(official_dir) if official_dir else out_dir_for(variant)
    exp_root = ROOT / "exp_runs"
    base_out = Path(out_dir) if out_dir else (exp_root / (f"{variant}_smoke" if smoke else variant))
    base_out.mkdir(parents=True, exist_ok=True)
    b_dir = Path(baseline_dir) if baseline_dir else (exp_root / "baselines" / ("coppens2026_smoke" if smoke else "coppens2026"))

    ctx = SimpleNamespace()
    ctx.variant = variant
    ctx.smoke = smoke
    ctx.folds = [0, 1] if smoke else list(range(PRIOR["folds"]))
    ctx.epochs = 2 if smoke else PRIOR["epochs"]
    ctx.link_epochs = 2 if smoke else Q["link_epochs"]
    ctx.c9_epochs = 2 if smoke else 350
    ctx.n_boot = 50 if smoke else 1000
    ctx.cache_dir = P.cache
    ctx.official_dir = off
    ctx.out_dir = base_out
    ctx.baseline_dir = b_dir
    ctx.real_out_dir = exp_root / variant

    def log(*parts):
        line = time.strftime("%H:%M:%S ") + " ".join(str(p) for p in parts)
        print(line, flush=True)
        with open(ctx.out_dir / "experiments.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    ctx.log = log
    ctx.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta, D, Ls, anchors, scale, bounds = cache_setup(ctx.dev)
    ctx.meta, ctx.anchors, ctx.scale, ctx.bounds = meta, anchors, scale, bounds
    ctx.racks, ctx.racks2, ctx.L, ctx.L2 = D["RACKS"], D["RACKS2"], Ls["RACKS"], Ls["RACKS2"]
    ctx.c = len(anchors)
    ctx.lo = [float(x) for x in bounds[0][:2]]
    ctx.hi = [float(x) for x in bounds[1][:2]]

    views_path = P.cache / "views.npz"
    assert views_path.exists(), f"{views_path} missing: run `python lago.py prepare` or `run` first"
    with np.load(views_path) as z:
        ctx.views = {k: z[k] for k in z.files}
    ctx.n_train_p1 = int(ctx.views["n_train"])
    ctx.n_train_p0 = PRIOR["drop_variants"] + 1

    ctx.fold_sets = make_folds(ctx.racks["t"])
    ctx.zbars = {f: float(ctx.racks["gt"][ctx.fold_sets[f][0], 2].mean()) for f in range(PRIOR["folds"])}
    ctx.gt2 = ctx.racks2["gt"].astype(np.float64)
    n2 = ctx.racks2["avail"].sum(1)
    ctx.groups2 = {
        "3 anchors": n2 == 3,
        "4-5 anchors": (n2 >= 4) & (n2 <= 5),
        ">=6 anchors": n2 >= 6,
        "west": ctx.gt2[:, 0] < -15.0,
        "middle": (ctx.gt2[:, 0] >= -15.0) & (ctx.gt2[:, 0] < -8.0),
        "east": ctx.gt2[:, 0] >= -8.0,
    }
    ctx.links = load_links(off, ctx.folds)
    ctx.p1_val, ctx.p1_r2 = load_prior_dir(off, ctx.folds, ctx.fold_sets, "P1")
    ctx.K0 = LAGO["K"]
    ctx.KAPPA0 = LAGO["kappa"]
    ctx.log(f"setup: variant {variant} | device {ctx.dev} | RACKS {len(ctx.racks['t'])} | RACKS2 {len(ctx.gt2)} | folds {ctx.folds} | smoke {smoke}")
    return ctx
