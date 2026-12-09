"""Fusion / pipeline evaluation wrappers around lago_pkg.fusion.Fuser."""
import numpy as np
import torch

from lago_pkg.config import LAGO, Q, VIEWS
from lago_pkg.data.splits import Split
from lago_pkg.data.views import view_arrays
from lago_pkg.fusion.fuser import Fuser
from lago_pkg.fusion.solver import gn

from .context import load_prior_dir
from .stats import jfolds, mae, prior_eval, r2_summary, strip

SIG0 = Q["sigma0"]
K0, KAPPA0 = LAGO["K"], LAGO["kappa"]


def link_out(lk, split, n, c, bias=True, weight=True, mult=1.0):
    bh = lk[f"bhat_{split}"][:, :c] if bias else np.zeros((n, c))
    sg = lk[f"sig_{split}"][:, :c] * mult if weight else np.full((n, c), SIG0)
    return bh, sg


def weight_mult(ctx, lk, f):
    """Per-fold scalar so mean link weight (sigma0 / sigma_hat)^2 on validation links equals 1."""
    g = ctx.fold_sets[f][1]
    av = ctx.L["avail"][g][:, :ctx.c]
    return float(np.sqrt(((SIG0 / lk["sig_val"][:, :ctx.c][av]) ** 2).mean()))


def val_fuser(ctx, f, view, mu, lk, bias=True, weight=True, mult=1.0, rho=None, av=None):
    g = ctx.fold_sets[f][1]
    rho_v, av_v = view_arrays(view, f, g, ctx.L, ctx.views, ctx.c)
    rho = rho_v if rho is None else rho
    av = av_v if av is None else av
    bh, sg = link_out(lk, "val", len(g), ctx.c, bias, weight, mult)
    return Fuser(ctx.racks["t"], g, rho, av, bh, sg, mu, ctx.L["apos"][:ctx.c], ctx.zbars[f], ctx.lo, ctx.hi, ctx.dev)


def r2_fuser(ctx, f, mu, lk, bias=True, weight=True, mult=1.0, rho=None, av=None):
    n = len(ctx.gt2)
    rho = ctx.L2["rho"][:, :ctx.c].astype(np.float64) if rho is None else rho
    av = ctx.L2["avail"][:, :ctx.c] if av is None else av
    bh, sg = link_out(lk, "r2", n, ctx.c, bias, weight, mult)
    return Fuser(ctx.racks2["t"], np.arange(n), rho, av, bh, sg, mu, ctx.L2["apos"][:ctx.c], ctx.zbars[f], ctx.lo, ctx.hi, ctx.dev)


def pipeline(ctx, mu_val, mu_r2, links=None, bias=True, weight=True, cal=True, K=K0, kappa=KAPPA0, wnorm=False, views=VIEWS, r2=True):
    """Run Blocks 3-4 across all validation views and RACKS2."""
    links = links or ctx.links
    val, out = {v: [] for v in views}, {}
    preds_val = {}
    for f in ctx.folds:
        mult = weight_mult(ctx, links[f], f) if (wnorm and weight) else 1.0
        for v in views:
            p = val_fuser(ctx, f, v, mu_val[f][v], links[f], bias, weight, mult).run(K, kappa, cal)[0]
            val[v].append(mae(p, ctx.racks["gt"][ctx.fold_sets[f][1]]))
            preds_val[(f, v)] = p
    out["val"] = val
    if tuple(views) == tuple(VIEWS):
        out["J_folds"] = jfolds(val).tolist()
        out["J"] = float(jfolds(val).mean())
    if r2:
        preds = []
        for f in ctx.folds:
            mult = weight_mult(ctx, links[f], f) if (wnorm and weight) else 1.0
            preds.append(r2_fuser(ctx, f, mu_r2[f], links[f], bias, weight, mult).run(K, kappa, cal)[0])
        out["racks2"] = r2_summary(preds, ctx.gt2, ctx.groups2)
        out["_preds_r2"] = preds
    out["_preds_val"] = preds_val
    return out


def eval_prior_dir(ctx, d, prefix="P1", links=None, K=K0, kappa=KAPPA0, cal=True):
    mv, mr = load_prior_dir(d, ctx.folds, ctx.fold_sets, prefix)
    pe = prior_eval(mv, mr, ctx)
    pl = pipeline(ctx, mv, mr, links=links, K=K, kappa=kappa, cal=cal)
    return pe, strip(pl), np.array(pl["_preds_r2"], np.float32)


@torch.no_grad()
def run_record(fu, K, kappa, calibrate):
    """Run Fuser and record per-packet offsets and anchor counts in use before each chunk's update."""
    W = torch.as_tensor(Split(fu.t_all, fu.gidx, K).W, device=fu.dev)
    n, A = len(fu.gidx), fu.rho.shape[1]
    out = torch.zeros(n, 2, dtype=torch.float64, device=fu.dev)
    off = torch.zeros(A, dtype=torch.float64, device=fu.dev)
    cnt = torch.zeros(A, dtype=torch.float64, device=fu.dev)
    used = torch.zeros(n, A, dtype=torch.float64, device=fu.dev)
    used_cnt = torch.zeros(n, A, dtype=torch.float64, device=fu.dev)
    step = Q["cal_chunk"] if calibrate else 4096
    for a in range(0, n, step):
        idx = torch.arange(a, min(n, a + step), device=fu.dev)
        Wi = W[idx]
        ok = Wi >= 0
        Wc = Wi.clamp(min=0)
        tau = (fu.t[idx][:, None] - fu.t[Wc]) * ok
        Rw = fu.rho[Wc] - fu.bhat[Wc] - off
        M = fu.avail[Wc] & ok[..., None]
        used[idx] = off
        used_cnt[idx] = cnt
        p, r = gn(Rw, M, tau, fu.w0[Wc], fu.mu[idx], kappa, fu.z, fu.apos, fu.lo, fu.hi)
        out[idx] = p
        if calibrate:
            m = fu.avail[idx]
            mm = (m & (m.sum(1) >= Q["cal_min_anchors"])[:, None]).double()
            mi = mm.sum(0)
            rbar = (r.clamp(-Q["cal_clip"], Q["cal_clip"]) * mm).sum(0) / mi.clamp(min=1)
            cnt += mi
            off += torch.maximum(mi / cnt.clamp(min=1), mi / Q["cal_tau"]).clamp(max=1.0) * rbar
            seen = cnt > 0
            if seen.any():
                off[seen] -= off[seen].mean()
    p3 = np.concatenate([out.cpu().numpy(), fu.muz], 1)
    return p3, off.cpu().numpy(), cnt.cpu().numpy(), used.cpu().numpy(), used_cnt.cpu().numpy()


def checked_record(fu, K=K0, kappa=KAPPA0, calibrate=True):
    rec = run_record(fu, K, kappa, calibrate)
    ref = fu.run(K, kappa, calibrate)[0]
    assert np.abs(rec[0] - ref).max() < 1e-9, "run_record differs from Fuser.run"
    return rec
