"""LinkNet uncertainty evaluation (former E3): correlation, coverage, NLL, and decile calibration."""
import argparse
import json

import numpy as np
import torch
from scipy import stats

from lago_pkg.config import Q
from lago_pkg.data.cache import links_gpu
from lago_pkg.models.link import LinkNet, predict_links

from .common.context import load_context
from .common.fuser_eval import checked_record, r2_fuser
from .common.report import f3


def _link_labels(ctx, Ld, gt, o):
    c = ctx.c
    av = Ld["avail"][:, :c]
    e = np.where(av, Ld["rho"][:, :c] - np.linalg.norm(gt[:, None].astype(np.float64) - Ld["apos"][None, :c], axis=2), np.nan)
    y = e - o
    y = np.clip(y - np.nanmedian(y, 1, keepdims=True), -Q["link_clip"], Q["link_clip"])
    good = av.sum(1) >= Q["link_min_anchors"]
    return y, av & good[:, None], e


def _link_stats(y, b, s, m, sigma_c):
    yv, bv, sv = y[m], b[m], s[m]
    r = yv - bv
    nll = lambda sig: float(np.mean(0.5 * np.log(2 * np.pi * sig ** 2) + r ** 2 / (2 * sig ** 2)))  # noqa: E731
    return {
        "n": int(m.sum()),
        "mae_raw": float(np.abs(yv).mean()),
        "mae_cor": float(np.abs(r).mean()),
        "rmse_raw": float(np.sqrt((yv ** 2).mean())),
        "rmse_cor": float(np.sqrt((r ** 2).mean())),
        "pearson_absres_sigma": float(np.corrcoef(np.abs(r), sv)[0, 1]),
        "spearman_absres_sigma": float(stats.spearmanr(np.abs(r), sv)[0]),
        "cover_1sigma": float((np.abs(r) <= sv).mean()),
        "cover_2sigma": float((np.abs(r) <= 2 * sv).mean()),
        "nll_sigma_hat": nll(sv),
        "nll_const_sigma": nll(np.full_like(sv, sigma_c)),
        "const_sigma_m": float(sigma_c),
        "sigma_median": float(np.median(sv)),
    }


def _calib_bins(s, r, block, n_boot, n_bins=10):
    edges = np.quantile(s, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges[1:-1], s, side="right"), 0, n_bins - 1)
    ub, bi = np.unique(block, return_inverse=True)
    nb = len(ub)
    S = np.zeros((n_bins, nb))
    N = np.zeros((n_bins, nb))
    np.add.at(S, (b, bi), r ** 2)
    np.add.at(N, (b, bi), 1.0)
    rng = np.random.default_rng(0)
    w = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=n_boot).T.astype(float)
    boot = np.sqrt((S @ w) / np.maximum(N @ w, 1))
    rows = []
    for k in range(n_bins):
        m = b == k
        rows.append({
            "sigma_lo": float(edges[k]), "sigma_hi": float(edges[k + 1]), "n": int(m.sum()),
            "sigma_mean": float(s[m].mean()), "rms_res": float(np.sqrt((r[m] ** 2).mean())),
            "ci95": [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))],
            "mean_abs_res": float(np.abs(r[m]).mean()),
        })
    return rows


def run(ctx):
    c = ctx.c
    gt1 = ctx.racks["gt"].astype(np.float64)
    Lg = links_gpu(ctx.L, ctx.dev)
    val_rows, pools = [], {"val": [], "r2_train": [], "r2_block4": [], "r2_oracle": []}
    sig_c = {}

    av2 = ctx.L2["avail"][:, :c]
    e2 = np.where(av2, ctx.L2["rho"][:, :c] - np.linalg.norm(ctx.gt2[:, None] - ctx.L2["apos"][None, :c], axis=2), np.nan)
    good2 = av2.sum(1) >= 5
    eps2 = e2 - np.nanmedian(e2, 1, keepdims=True)
    o_or = np.array([np.median(eps2[good2 & av2[:, i], i]) if (good2 & av2[:, i]).sum() >= 20 else 0.0 for i in range(c)])
    r2_rows = {"train": [], "block4": [], "oracle": []}

    for f in ctx.folds:
        info = json.loads((ctx.official_dir / f"link_f{f}.json").read_text(encoding="utf-8"))
        o_tr = np.array(info["label_constant_m"])
        lk = ctx.links[f]
        net = LinkNet().to(ctx.dev)
        net.load_state_dict(torch.load(ctx.official_dir / f"link_f{f}.pt", map_location=ctx.dev))
        tr_idx = ctx.fold_sets[f][0]
        bh_tr, _ = predict_links(net, Lg, tr_idx)
        y1, m1, _ = _link_labels(ctx, ctx.L, gt1, o_tr)
        ytr, mtr = y1[tr_idx], m1[tr_idx]
        sig_c[f] = float(np.sqrt(((ytr - bh_tr[:, :c])[mtr] ** 2).mean()))

        g = ctx.fold_sets[f][1]
        yv, mv = y1[g], m1[g]
        st = _link_stats(yv, lk["bhat_val"][:, :c], lk["sig_val"][:, :c], mv, sig_c[f])
        st["pearson_in_link_json"] = info["val_corr_abs_resid_sigma"]
        val_rows.append(st)
        pools["val"].append((lk["sig_val"][:, :c][mv], (yv - lk["bhat_val"][:, :c])[mv], (np.broadcast_to(g[:, None], yv.shape)[mv]) // 64))

        fu = r2_fuser(ctx, f, ctx.p1_r2[f], lk)
        _, _, _, used, _ = checked_record(fu, ctx.K0, ctx.KAPPA0, True)
        for name, o in {"train": o_tr, "block4": used[:, :c], "oracle": o_or}.items():
            y2, m2, _ = _link_labels(ctx, ctx.L2, ctx.gt2, o)
            r2_rows[name].append(_link_stats(y2, lk["bhat_r2"][:, :c], lk["sig_r2"][:, :c], m2, sig_c[f]))
            pools[f"r2_{name}"].append((lk["sig_r2"][:, :c][m2], (y2 - lk["bhat_r2"][:, :c])[m2], np.broadcast_to(np.arange(len(y2))[:, None], y2.shape)[m2] // 64))
        ctx.log(
            f"link_uncertainty fold {f}: val pearson {st['pearson_absres_sigma']:.3f}, spearman {st['spearman_absres_sigma']:.3f}; "
            f"RACKS2 spearman train {r2_rows['train'][-1]['spearman_absres_sigma']:.3f} block4 {r2_rows['block4'][-1]['spearman_absres_sigma']:.3f}"
        )
    del Lg
    torch.cuda.empty_cache()

    def agg(rows):
        keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
        return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0] for k in keys}

    bins = {}
    for k, lst in pools.items():
        s = np.concatenate([a[0] for a in lst])
        r = np.concatenate([a[1] for a in lst])
        blk = np.concatenate([a[2] for a in lst])
        bins[k] = _calib_bins(s, r, blk, ctx.n_boot)

    return {
        "constant_sigma_per_model": sig_c,
        "validation_per_fold": val_rows,
        "validation_mean_sd": agg(val_rows),
        "racks2_per_model": r2_rows,
        "racks2_mean_sd": {k: agg(v) for k, v in r2_rows.items()},
        "calibration_bins": bins,
        "oracle_constants_m": o_or.tolist(),
    }


def format_report(r):
    L = [
        "## LinkNet uncertainty (`link_uncertainty`)",
        "",
        "| Tập | MAE thô → sửa | Pearson | Spearman | Phủ ±1σ̂ | Phủ ±2σ̂ | NLL σ̂ | NLL σ hằng |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = {"validation": r["validation_mean_sd"], **{f"RACKS2, hằng số {k}": v for k, v in r["racks2_mean_sd"].items()}}
    for k, v in rows.items():
        L.append(
            f"| {k} | {f3(v['mae_raw'][0])} → {f3(v['mae_cor'][0])} | {f3(v['pearson_absres_sigma'][0])} | "
            f"{f3(v['spearman_absres_sigma'][0])} | {f3(v['cover_1sigma'][0])} | {f3(v['cover_2sigma'][0])} | "
            f"{f3(v['nll_sigma_hat'][0])} | {f3(v['nll_const_sigma'][0])} |"
        )
    for pool, title in (("val", "validation"), ("r2_block4", "RACKS2, hằng số Block 4")):
        L += ["", f"RMSE phần dư theo 10 nhóm σ̂ ({title}):", "", "| Nhóm σ̂ (m) | n | σ̂ TB | RMSE [CI95] |", "|---|---|---|---|"]
        for a in r["calibration_bins"][pool]:
            L.append(f"| {a['sigma_lo']:.3f}–{a['sigma_hi']:.3f} | {a['n']} | {a['sigma_mean']:.3f} | {a['rms_res']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lago")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ctx = load_context(variant=args.variant, smoke=args.smoke)
    print("\n".join(format_report(run(ctx))))


if __name__ == "__main__":
    main()
