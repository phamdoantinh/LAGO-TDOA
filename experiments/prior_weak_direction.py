"""Prior role in weak geometric directions (former E6): Schur complement, conditioning, shift test, kappa=0."""
import argparse

import numpy as np
from scipy import stats

from lago_pkg.config import Q

from .common.context import load_context
from .common.fuser_eval import pipeline, r2_fuser, val_fuser
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval


def _diag_run(ctx, fu, kappa=None):
    kappa = ctx.KAPPA0 if kappa is None else kappa
    rows = []

    def collect(x, Hd, Mf):
        rows.append((Hd.cpu().numpy(), Mf[:, -1].sum(-1).cpu().numpy()))

    p = fu.run(ctx.K0, kappa, True, hook=collect)[0]
    Hd = np.concatenate([a for a, _ in rows])
    nl = np.concatenate([b for _, b in rows]).astype(int)
    return p, Hd, nl


def _info_measures(Hd, kappa):
    pv = Q["vel_prior"]
    Hpp, Hpv, Hvv = Hd[:, :2, :2], Hd[:, :2, 2:], Hd[:, 2:, 2:]
    S = Hpp - Hpv @ np.linalg.solve(Hvv + pv * np.eye(2)[None], np.transpose(Hpv, (0, 2, 1)))
    S = 0.5 * (S + np.transpose(S, (0, 2, 1)))
    ev, evec = np.linalg.eigh(S)
    lmin, lmax = np.clip(ev[:, 0], 0, None), np.clip(ev[:, 1], 0, None)
    trHpp = Hpp[:, 0, 0] + Hpp[:, 1, 1]
    tv = Hvv[:, 0, 0] + Hvv[:, 1, 1]
    return {
        "S": S,
        "weak_dir": evec[:, :, 0],
        "lmin": lmin,
        "lmax": lmax,
        "share_trace_Hpp": 2 * kappa / (2 * kappa + trHpp),
        "share_trace_schur": 2 * kappa / (2 * kappa + lmin + lmax),
        "share_weak": kappa / (kappa + lmin),
        "share_strong": kappa / (kappa + lmax),
        "cond_data": lmax / np.maximum(lmin, 1e-12),
        "cond_reg": (lmax + kappa) / (lmin + kappa),
        "vel_share_trace": 2 * pv / (2 * pv + tv),
    }


def _summarize_info(m, nl, err_xy, prior_err_xy, zone=None):
    groups = {"3": nl == 3, "4": nl == 4, "5": nl == 5, ">=6": nl >= 6, "all": np.ones(len(nl), bool)}
    if zone is not None:
        groups.update(zone)
    keys = ("share_trace_Hpp", "share_trace_schur", "share_weak", "share_strong", "vel_share_trace")
    out = {}
    for gname, g in groups.items():
        if g.sum() == 0:
            continue
        d = {"n": int(g.sum())}
        for k in keys:
            d[k + "_mean"] = float(m[k][g].mean())
            d[k + "_median"] = float(np.median(m[k][g]))
        d["frac_share_weak_gt_0.5"] = float((m["share_weak"][g] > 0.5).mean())
        d["lmin_median"] = float(np.median(m["lmin"][g]))
        d["cond_data_median"] = float(np.median(m["cond_data"][g]))
        d["cond_reg_median"] = float(np.median(m["cond_reg"][g]))
        d["err_xy_mean"] = float(err_xy[g].mean())
        d["prior_err_xy_mean"] = float(prior_err_xy[g].mean())
        out[gname] = d
    q = np.quantile(m["share_weak"], [0, 0.5, 0.75, 0.9, 1.0])
    bins = []
    for a, b in zip(q[:-1], q[1:]):
        g = (m["share_weak"] >= a) & (m["share_weak"] <= b)
        bins.append({
            "share_weak_range": [float(a), float(b)], "n": int(g.sum()),
            "err_xy_mean": float(err_xy[g].mean()), "prior_err_xy_mean": float(prior_err_xy[g].mean()),
            "spearman_err_vs_prior_err": float(stats.spearmanr(err_xy[g], prior_err_xy[g])[0]) if g.sum() > 10 else None,
        })
    hi = m["share_weak"] > np.median(m["share_weak"])
    out["by_share_weak_quantile"] = bins
    out["spearman_err_xy_vs_share_weak"] = float(stats.spearmanr(err_xy, m["share_weak"])[0])
    out["spearman_err_vs_prior_err_high_share"] = float(stats.spearmanr(err_xy[hi], prior_err_xy[hi])[0])
    out["spearman_err_vs_prior_err_low_share"] = float(stats.spearmanr(err_xy[~hi], prior_err_xy[~hi])[0])
    return out


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    res = {"val_S": {}, "racks2": {}, "shift": {}, "kappa0": {}}
    shift = 0.5
    for split in ("val_S", "racks2"):
        Ms, NL, EXY, PEXY, ZN, per_fold_share = [], [], [], [], [], {}
        for f in ctx.folds:
            if split == "val_S":
                mu, gt = ctx.p1_val[f]["S"], ctx.racks["gt"][ctx.fold_sets[f][1]].astype(np.float64)
                mk = lambda m: val_fuser(ctx, f, "S", m, ctx.links[f])  # noqa: E731
            else:
                mu, gt = ctx.p1_r2[f], ctx.gt2
                mk = lambda m: r2_fuser(ctx, f, m, ctx.links[f])  # noqa: E731
            p, Hd, nl = _diag_run(ctx, mk(mu))
            m = _info_measures(Hd, ctx.KAPPA0)
            Ms.append(m)
            NL.append(nl)
            EXY.append(np.linalg.norm(p[:, :2] - gt[:, :2], axis=1))
            PEXY.append(np.linalg.norm(mu[:, :2] - gt[:, :2], axis=1))
            ZN.append(gt[:, 0])
            per_fold_share[f] = {str(k): float(m["share_trace_Hpp"][nl == k].mean()) for k in range(3, 9) if (nl == k).any()}

            emp, ana = [], []
            for ax in (0, 1):
                mu_s = mu.copy()
                mu_s[:, ax] += shift
                ps = mk(mu_s).run(ctx.K0, ctx.KAPPA0, True)[0]
                e_ax = np.zeros((len(mu), 2))
                e_ax[:, ax] = 1.0
                gain_ana = ctx.KAPPA0 * np.linalg.solve(m["S"] + ctx.KAPPA0 * np.eye(2)[None], e_ax[:, :, None])[:, :, 0]
                emp.append((ps[:, :2] - p[:, :2]) / shift)
                ana.append(gain_ana)
            res["shift"].setdefault(split, []).append({"fold": f, "emp": np.stack(emp, 1), "ana": np.stack(ana, 1), "nl": nl})

        cat = {k: np.concatenate([m[k] for m in Ms]) for k in Ms[0] if k not in ("S", "weak_dir")}
        nl, exy, pexy, zx = map(np.concatenate, (NL, EXY, PEXY, ZN))
        zone = {"west": zx < -15.0, "middle": (zx >= -15.0) & (zx < -8.0), "east": zx >= -8.0}
        res[split] = {"pooled": _summarize_info(cat, nl, exy, pexy, zone), "share_trace_Hpp_by_links_per_fold": per_fold_share}
        ctx.log(
            f"prior_weak_direction {split}: share_weak mean by links "
            + ", ".join(f"{k} {v['share_weak_mean']:.3f}" for k, v in res[split]["pooled"].items() if k in ("3", "4", "5", ">=6"))
        )

    sh = {}
    for split, lst in res["shift"].items():
        emp = np.concatenate([d["emp"] for d in lst])
        ana = np.concatenate([d["ana"] for d in lst])
        nl = np.concatenate([d["nl"] for d in lst])
        de, da = emp[:, [0, 1], [0, 1]].mean(1), ana[:, [0, 1], [0, 1]].mean(1)
        groups = {"3": nl == 3, "4": nl == 4, "5": nl == 5, ">=6": nl >= 6, "all": np.ones(len(nl), bool)}
        sh[split] = {
            g: {
                "n": int(m.sum()), "emp_gain_mean": float(de[m].mean()), "emp_gain_median": float(np.median(de[m])),
                "ana_gain_mean": float(da[m].mean()), "ana_gain_median": float(np.median(da[m])),
                "pearson_emp_ana": float(np.corrcoef(de[m], da[m])[0, 1]) if m.sum() > 2 else None,
            }
            for g, m in groups.items() if m.sum() > 0
        }
    res["shift"] = {"shift_m": shift, "gain_along_shift_axis": sh}
    r0 = pipeline(ctx, ctx.p1_val, ctx.p1_r2, kappa=0.0)
    res["kappa0"] = {"J": r0["J"], "J_folds": r0["J_folds"], "racks2": r0["racks2"], "vs_base": paired(r0["J_folds"], ctx.base["J_folds"])}
    return res


def format_report(r):
    L = [
        "## Prior role in weak directions (`prior_weak_direction`)",
        "",
        "| Tập | Nhóm | n | Vết H_pp | Vết Schur | Hướng yếu κ/(κ+λmin) | Tỷ lệ > 50% | cond trước → sau |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for split in ("val_S", "racks2"):
        for gname, v in r[split]["pooled"].items():
            if isinstance(v, dict) and "share_weak_mean" in v:
                L.append(
                    f"| {split} | {gname} | {v['n']} | {v['share_trace_Hpp_mean']:.4f} | {v['share_trace_schur_mean']:.4f} | "
                    f"{v['share_weak_mean']:.4f} | {v['frac_share_weak_gt_0.5']:.3f} | {v['cond_data_median']:.1f} → {v['cond_reg_median']:.1f} |"
                )
    L += ["", "Thử dịch μ 0,5 m (độ dịch thực đo / công thức):", ""]
    for split, d in r["shift"]["gain_along_shift_axis"].items():
        L.append(f"- {split}: " + "; ".join(f"{g}: đo {v['emp_gain_mean']:.3f} / công thức {v['ana_gain_mean']:.3f}" for g, v in d.items()))
    k0 = r["kappa0"]
    L += ["", f"- κ = 0: J {f3(k0['J'])} ({pfmt(k0['vs_base'])}); RACKS2 {f3(k0['racks2']['mae_mean'])}", ""]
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
