"""Online calibration experiments (former E8 + E12): dynamic tracking (static/step/drift) vs static train constants."""
import argparse
import json

import numpy as np
import torch

from lago_pkg.config import PRIOR, Q, VIEWS
from lago_pkg.data.cache import to_gpu
from lago_pkg.data.splits import Split
from lago_pkg.data.tdoa import solve_many
from lago_pkg.data.views import view_arrays
from lago_pkg.fusion.fuser import Fuser
from lago_pkg.training.pipeline import predict_view

from .common.context import load_context
from .common.fuser_eval import checked_record, link_out, pipeline, r2_fuser, val_fuser
from .common.report import f3, pfmt
from .common.stats import jfolds, mae, paired, prior_eval, r2_summary
from .common.train_helpers import load_priornet


def _tracking(used_s, cnt_s, used_r, cnt_r, inj, t, min_cnt=50):
    n = len(t)
    rms = np.full(n, np.nan)
    for i in range(n):
        m = (cnt_s[i] >= min_cnt) & (cnt_r[i] >= min_cnt)
        if m.sum() < 3:
            continue
        est = used_s[i, m] - used_r[i, m]
        tru = inj[i, m]
        rms[i] = np.sqrt((((est - est.mean()) - (tru - tru.mean())) ** 2).mean())
    return rms


def _binned(series, t, width=30.0):
    b = np.floor((t - t[0]) / width).astype(int)
    out = []
    for k in np.unique(b):
        v = series[b == k]
        v = v[~np.isnan(v)]
        out.append({"t_start_s": float(k * width), "n": int(len(v)), "rms_mean": float(v.mean()) if len(v) else None})
    return out


def _run_tracking_scenarios(ctx):
    c = ctx.c
    res = {"view_O": [], "scenarios": {}}
    for f in ctx.folds:
        g = ctx.fold_sets[f][1]
        t = ctx.racks["t"][g]
        rec = {v: checked_record(val_fuser(ctx, f, v, ctx.p1_val[f][v], ctx.links[f]), ctx.K0, ctx.KAPPA0, True) for v in ("D", "O")}
        inj = np.broadcast_to(ctx.views["off_fold"][f][:c][None], (len(g), c))
        rms = _tracking(rec["O"][3], rec["O"][4], rec["D"][3], rec["D"][4], inj, t)
        res["view_O"].append({
            "fold": f, "rms_by_30s": _binned(rms, t),
            "rms_mean": float(np.nanmean(rms)), "rms_last_quarter": float(np.nanmean(rms[3 * len(rms) // 4:])),
        })

    scen_names = ("static", "step", "drift")
    out = {s: {"mae_cal_on": [], "mae_cal_off": [], "track": []} for s in scen_names}
    ref_mae = {"cal_on": [], "cal_off": []}
    for f in ctx.folds:
        g = ctx.fold_sets[f][1]
        n = len(g)
        t = ctx.racks["t"][g]
        A = np.random.default_rng(9000 + f).normal(0, Q["sigma_off"], c)
        B = np.random.default_rng(9100 + f).normal(0, Q["sigma_off"], c)
        pos = np.arange(n)[:, None]
        offs = {
            "static": np.broadcast_to(A, (n, c)).copy(),
            "step": np.where(pos < n // 2, A[None], B[None]),
            "drift": A[None] + (B - A)[None] * pos / max(n - 1, 1),
        }
        av = ctx.L["avail"][g][:, :c]
        rho_s = ctx.L["rho"][g][:, :c].astype(np.float64)
        model = load_priornet(ctx, ctx.official_dir / f"P1_f{f}.pt")
        va = Split(ctx.racks["t"], g, PRIOR["window"])
        ref = checked_record(val_fuser(ctx, f, "S", ctx.p1_val[f]["S"], ctx.links[f], rho=rho_s, av=av), ctx.K0, ctx.KAPPA0, True)
        ref_off = val_fuser(ctx, f, "S", ctx.p1_val[f]["S"], ctx.links[f], rho=rho_s, av=av).run(ctx.K0, ctx.KAPPA0, False)[0]
        gt = ctx.racks["gt"][g]
        ref_mae["cal_on"].append(mae(ref[0], gt))
        ref_mae["cal_off"].append(mae(ref_off, gt))

        for s in scen_names:
            off = offs[s]
            jobs = [((ctx.racks["dt_m"][gi] + off[i])[av[i]].astype(float), ctx.anchors[av[i]].astype(float)) for i, gi in enumerate(g)]
            td = np.array([x for x, _ in solve_many(jobs, ctx.bounds)], np.float32)
            tdoa_full = ctx.racks["tdoa"].copy()
            tdoa_full[g] = td
            dsm = to_gpu(ctx.racks, ctx.racks["avail"][None], tdoa_full[None], ctx.dev)
            mu = td.astype(np.float64) + predict_view(model, dsm, va, 0, ctx.dev)
            del dsm
            rho = rho_s + off
            on = checked_record(val_fuser(ctx, f, "S", mu, ctx.links[f], rho=rho, av=av), ctx.K0, ctx.KAPPA0, True)
            p_off = val_fuser(ctx, f, "S", mu, ctx.links[f], rho=rho, av=av).run(ctx.K0, ctx.KAPPA0, False)[0]
            out[s]["mae_cal_on"].append(mae(on[0], gt))
            out[s]["mae_cal_off"].append(mae(p_off, gt))
            rms = _tracking(on[3], on[4], ref[3], ref[4], off, t)
            tr = {"fold": f, "rms_by_30s": _binned(rms, t), "rms_mean": float(np.nanmean(rms))}
            if s == "step":
                ts = t[n // 2] - t[0]
                rel = t - t[0] - ts
                tr["step_time_s"] = float(ts)
                tr["rms_before_step"] = float(np.nanmean(rms[(rel > -60) & (rel < 0)]))
                for a, b in ((0, 30), (30, 60), (60, 120), (120, 1e9)):
                    tr[f"rms_after_{a}_{int(min(b, 9999))}s"] = float(np.nanmean(rms[(rel >= a) & (rel < b)])) if ((rel >= a) & (rel < b)).any() else None
            out[s]["track"].append(tr)
        ctx.log(f"online_calibration fold {f}: " + ", ".join(f"{s} on {out[s]['mae_cal_on'][-1]:.3f} off {out[s]['mae_cal_off'][-1]:.3f}" for s in scen_names))
        torch.cuda.empty_cache()

    for s in scen_names:
        out[s]["paired_on_minus_off"] = paired(out[s]["mae_cal_on"], out[s]["mae_cal_off"])
    res["scenarios"] = out
    res["no_injection_view_S"] = {**ref_mae, "paired_on_minus_off": paired(ref_mae["cal_on"], ref_mae["cal_off"])}
    return res


def _run_static_vs_block4(ctx):
    def train_constants(f):
        c = np.asarray(json.loads((ctx.official_dir / f"link_f{f}.json").read_text(encoding="utf-8"))["label_constant_m"], dtype=np.float64)
        assert c.shape == (ctx.c,)
        return c

    def run_variant(use_const, cal):
        val = {v: [] for v in VIEWS}
        preds = []
        for f in ctx.folds:
            const = train_constants(f) if use_const else np.zeros(ctx.c)
            g = ctx.fold_sets[f][1]
            for v in VIEWS:
                rho_v, av_v = view_arrays(v, f, g, ctx.L, ctx.views, ctx.c)
                p = val_fuser(ctx, f, v, ctx.p1_val[f][v], ctx.links[f], rho=rho_v.astype(np.float64) - const[None, :], av=av_v).run(ctx.K0, ctx.KAPPA0, cal)[0]
                val[v].append(mae(p, ctx.racks["gt"][g]))
            rho2 = ctx.L2["rho"][:, :ctx.c].astype(np.float64) - const[None, :]
            preds.append(r2_fuser(ctx, f, ctx.p1_r2[f], ctx.links[f], rho=rho2).run(ctx.K0, ctx.KAPPA0, cal)[0])
        J = jfolds(val)
        return {"val": val, "J_folds": J.tolist(), "J": float(J.mean()), "racks2": r2_summary(preds, ctx.gt2, ctx.groups2)}, preds

    names = {
        "a_caloff_noconst": (False, False),
        "b_caloff_trainconst": (True, False),
        "c_calon_noconst": (False, True),
        "d_calon_trainconst": (True, True),
    }
    res, preds = {}, {}
    for k, (uc, cal) in names.items():
        res[k], preds[k] = run_variant(uc, cal)
        ctx.log(f"static_vs_block4 {k}: J {res[k]['J']:.4f} | RACKS2 {res[k]['racks2']['mae_mean']:.4f}")

    chk_c = max(abs(a - b) for a, b in zip(res["c_calon_noconst"]["J_folds"], ctx.base["J_folds"]))
    chk_c2 = max(float(np.abs(p - q).max()) for p, q in zip(preds["c_calon_noconst"], ctx.base["_preds_r2"]))
    assert chk_c < 1e-9 and chk_c2 < 1e-9

    per_model = {k: v["racks2"]["mae_per_model"] for k, v in res.items()}
    d = lambda a, b: (np.array(per_model[a]) - np.array(per_model[b])).tolist()  # noqa: E731
    return {
        "variants": res,
        "checks": {"c_vs_official_J_maxdiff": chk_c, "c_vs_official_racks2_pred_maxdiff_m": chk_c2},
        "train_constants_m": {f: train_constants(f).tolist() for f in ctx.folds},
        "paired_J": {
            "b - a (constants, cal off)": paired(res["b_caloff_trainconst"]["J_folds"], res["a_caloff_noconst"]["J_folds"]),
            "c - b (Block 4 vs constants)": paired(res["c_calon_noconst"]["J_folds"], res["b_caloff_trainconst"]["J_folds"]),
            "d - c (constants added to Block 4)": paired(res["d_calon_trainconst"]["J_folds"], res["c_calon_noconst"]["J_folds"]),
        },
        "racks2_per_model_diff": {
            "b - a": d("b_caloff_trainconst", "a_caloff_noconst"),
            "c - b": d("c_calon_noconst", "b_caloff_trainconst"),
            "d - c": d("d_calon_trainconst", "c_calon_noconst"),
        },
    }


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)
    return {"tracking": _run_tracking_scenarios(ctx), "static_vs_block4": _run_static_vs_block4(ctx)}


def format_report(r):
    tr = r["tracking"]
    L = [
        "## Online calibration (`online_calibration`)",
        "",
        f"- View O: RMSE khôi phục offset TB {np.mean([d['rms_mean'] for d in tr['view_O']]):.3f} m; 1/4 cuối {np.mean([d['rms_last_quarter'] for d in tr['view_O']]):.3f} m",
        f"- Không bơm offset (view S): calibration bật − tắt: {pfmt(tr['no_injection_view_S']['paired_on_minus_off'])}",
    ]
    for s, d in tr["scenarios"].items():
        L.append(f"- {s}: MAE bật {np.mean(d['mae_cal_on']):.3f}, tắt {np.mean(d['mae_cal_off']):.3f} ({pfmt(d['paired_on_minus_off'])}); RMSE khôi phục TB {np.mean([x['rms_mean'] for x in d['track']]):.3f} m")
    st = tr["scenarios"]["step"]["track"]
    keys = [k for k in st[0] if k.startswith("rms_after") or k == "rms_before_step"]
    L.append("- Đổi đột ngột, RMSE khôi phục: " + "; ".join(f"{k} {np.nanmean([x[k] if x[k] is not None else np.nan for x in st]):.3f}" for k in keys))

    sb = r["static_vs_block4"]
    L += [
        "",
        "### Block 4 vs hằng số anchor tĩnh của fold train",
        "",
        "| Biến thể | J | S | D | O | RACKS2 | West | 3 anchor |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in sb["variants"].items():
        g = v["racks2"]["groups_mean"]
        L.append(
            f"| {k} | {f3(v['J'])} | " + " | ".join(f3(np.mean(v["val"][x])) for x in VIEWS)
            + f" | {f3(v['racks2']['mae_mean'])} ± {f3(v['racks2']['mae_sd'])} | {f3(g['west'])} | {f3(g['3 anchors'])} |"
        )
    L += [""] + [f"- {k}: {pfmt(p)}" for k, p in sb["paired_J"].items()]
    L += [f"- RACKS2 theo model, {k}: " + ", ".join(f"{x:+.4f}" for x in v) for k, v in sb["racks2_per_model_diff"].items()] + [""]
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
