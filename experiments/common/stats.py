"""Statistical, metric, bootstrap, and serialization helpers."""
import hashlib
from pathlib import Path

import numpy as np
from scipy import stats

from lago_pkg.config import VIEWS


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def strip(d):
    """Drop private array entries (keys starting with '_') before saving JSON."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def mae(p, gt):
    return float(np.linalg.norm(np.asarray(p) - gt, axis=1).mean())


def jfolds(val, views=VIEWS):
    """Per-fold J = mean over validation views S, D, O."""
    return np.mean([val[v] for v in views], 0)


def paired(a, b):
    """Paired fold comparison a - b (negative means a is better)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = {
        "mean": float(d.mean()),
        "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "per_fold": d.tolist(),
        "a_better_folds": int((d < 0).sum()),
        "n": int(len(d)),
    }
    if len(d) > 1 and d.std() > 0:
        t, p = stats.ttest_rel(a, b)
        out.update(t=float(t), p=float(p))
    same_sign = max(int((d < 0).sum()), int((d > 0).sum()))
    out["consistent_ignoring_seed"] = bool(abs(out["mean"]) > out["sd"] and same_sign >= min(4, len(d)))
    return out


def r2_summary(preds, gt2, groups2):
    E = [np.linalg.norm(p - gt2, axis=1) for p in preds]
    Exy = [np.linalg.norm(p[:, :2] - gt2[:, :2], axis=1) for p in preds]
    Ez = [np.abs(p[:, 2] - gt2[:, 2]) for p in preds]
    ens = np.mean(preds, 0)
    e = np.linalg.norm(ens - gt2, axis=1)
    sd = (lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)  # noqa: E731
    m = [x.mean() for x in E]
    return {
        "mae_per_model": [float(x) for x in m],
        "mae_mean": float(np.mean(m)),
        "mae_sd": sd(m),
        "rmse_mean": float(np.mean([np.sqrt((x ** 2).mean()) for x in E])),
        "cep50_mean": float(np.mean([np.percentile(x, 50) for x in E])),
        "cep90_mean": float(np.mean([np.percentile(x, 90) for x in E])),
        "xy_mae_mean": float(np.mean([x.mean() for x in Exy])),
        "z_mae_mean": float(np.mean([x.mean() for x in Ez])),
        "ens_mae": float(e.mean()),
        "ens_rmse": float(np.sqrt((e ** 2).mean())),
        **{f"ens_cep{q}": float(np.percentile(e, q)) for q in (50, 90, 95)},
        "groups_mean": {k: float(np.mean([x[g].mean() if g.any() else 0.0 for x in E])) for k, g in groups2.items()},
        "groups_xy_mean": {k: float(np.mean([x[g].mean() if g.any() else 0.0 for x in Exy])) for k, g in groups2.items()},
        "groups_z_mean": {k: float(np.mean([x[g].mean() if g.any() else 0.0 for x in Ez])) for k, g in groups2.items()},
    }


def prior_eval(mu_val, mu_r2, ctx):
    val = {v: [mae(mu_val[f][v], ctx.racks["gt"][ctx.fold_sets[f][1]]) for f in ctx.folds] for v in VIEWS}
    return {
        "val": val,
        "J_folds": jfolds(val).tolist(),
        "J": float(jfolds(val).mean()),
        "racks2": r2_summary([mu_r2[f] for f in ctx.folds], ctx.gt2, ctx.groups2),
    }


def ens_err(preds, gt2):
    return np.linalg.norm(np.mean(preds, 0) - gt2, axis=1)


def block_boot(d, B=4000, blk=128, seed=0):
    """Moving-block bootstrap CI of a mean difference."""
    rng = np.random.default_rng(seed)
    n = len(d)
    nb = int(np.ceil(n / blk))
    starts = rng.integers(0, max(1, n - blk + 1), size=(B, nb))
    idx = (starts[:, :, None] + np.arange(blk)[None, None]).reshape(B, -1)[:, :n]
    m = d[idx].mean(1)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}
