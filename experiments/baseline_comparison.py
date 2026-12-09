"""Baseline comparison (former E5 + E14 + E15 + E16): Coppens2026 (+KF, +Aug9, +Aug17, +Blocks 3-4) vs LAGO."""
import argparse
import json

import numpy as np

from baselines.coppens2026.reference import PAPER_CONFIG9
from baselines.coppens2026.train import train_fold, train_standalone
from lago_pkg.config import VIEWS

from .common.context import load_context, load_prior_dir
from .common.fuser_eval import pipeline
from .common.kalman import kf_bank, kf_select
from .common.report import f3, pfmt
from .common.stats import block_boot, ens_err, paired, prior_eval, r2_summary, strip
from .single_packet_bench import ensure_single_packet

QS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
RS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
GRID_K = [16, 32]
GRID_KAPPA = [0.1, 0.3, 1.0, 3.0]


def ensure_coppens_standalone(ctx):
    """Train or load Coppens2026 standalone 5-seed reproduction."""
    d = ctx.baseline_dir / "standalone"
    train_standalone(ctx.cache_dir, d, epochs=ctx.c9_epochs, smoke=ctx.smoke)
    return d


def _evaluate_prior(ctx, name, mv, mr, qs, rs):
    res, preds = {}, {}
    res["prior"] = prior_eval(mv, mr, ctx)
    preds["prior"] = [mr[f] for f in ctx.folds]

    sel = kf_select(ctx, mv, qs, rs)
    q, r = sel["q"], sel["r"]
    fv = {f: {v: kf_bank(mv[f][v], ctx.racks["t"][ctx.fold_sets[f][1]], [q], [r])[0] for v in VIEWS} for f in ctx.folds}
    fr = {f: kf_bank(mr[f], ctx.racks2["t"], [q], [r])[0] for f in ctx.folds}
    ev = prior_eval(fv, fr, ctx)
    assert abs(ev["J"] - sel["J"]) < 1e-9
    res["kf"] = {"selection": sel, **ev}
    preds["kf"] = [fr[f] for f in ctx.folds]

    for key, cal in (("b3_fixed", False), ("b34_fixed", True)):
        p = pipeline(ctx, mv, mr, cal=cal)
        res[key] = strip(p)
        preds[key] = p["_preds_r2"]

    grid = {}
    for K in GRID_K:
        for kap in GRID_KAPPA:
            grid[f"K={K},kappa={kap}"] = pipeline(ctx, mv, mr, K=K, kappa=kap, cal=True, r2=False)["J"]
    best = min(grid, key=lambda k: (round(grid[k], 6), float(k.split("kappa=")[1]), -int(k.split(",")[0][2:])))
    Ks, kaps = int(best.split(",")[0][2:]), float(best.split("kappa=")[1])
    p = pipeline(ctx, mv, mr, K=Ks, kappa=kaps, cal=True)
    res["b34_selected"] = {"K": Ks, "kappa": kaps, "grid_J": grid, **strip(p)}
    preds["b34_selected"] = p["_preds_r2"]

    for k in ("prior", "kf", "b3_fixed", "b34_fixed", "b34_selected"):
        res[k]["paired_J_vs_LAGO"] = paired(res[k]["J_folds"], ctx.base["J_folds"])
    ctx.log(
        f"baseline_comparison {name}: prior J {res['prior']['J']:.4f} | KF {res['kf']['J']:.4f} | "
        f"B3 {res['b3_fixed']['J']:.4f} | B34 {res['b34_fixed']['J']:.4f} | sel K={Ks} kappa={kaps} J {res['b34_selected']['J']:.4f}"
    )
    return res, preds


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    qs = [1e-2, 0.1] if ctx.smoke else QS
    rs = [0.2, 0.5] if ctx.smoke else RS
    B_boot = 200 if ctx.smoke else 4000

    # 1. Coppens2026 standalone + 5-fold plain + Aug9 + Aug17
    d_std = ensure_coppens_standalone(ctx)
    d_c9 = ctx.baseline_dir / "folds_plain"
    d_aug9 = ctx.baseline_dir / "folds_aug9"
    d_aug17 = ctx.baseline_dir / "folds_aug17"
    runs_c9 = [train_fold(ctx, f, d_c9, pool=1, epochs=ctx.c9_epochs) for f in ctx.folds]

    ref0 = json.loads((d_c9 / "c9_f0.json").read_text(encoding="utf-8"))["history"][:2]
    chk_info = train_fold(ctx, 0, None, pool=1, epochs=ctx.c9_epochs, sched_epochs=ctx.c9_epochs, stop_after=2, save=False)
    d_tr = [abs(a["train_loss"] - b["train_loss"]) for a, b in zip(chk_info["history"], ref0)]
    d_va = [abs(a["val_mse"] - b["val_mse"]) for a, b in zip(chk_info["history"], ref0)]
    copy_check = {"train_loss_diff": d_tr, "val_mse_diff": d_va, "ok": bool(max(d_tr) < 1e-4 and max(d_va) < 1e-4)}
    assert copy_check["ok"], copy_check

    runs_aug9 = [train_fold(ctx, f, d_aug9, pool=ctx.n_train_p0, epochs=ctx.c9_epochs) for f in ctx.folds]
    runs_aug17 = [train_fold(ctx, f, d_aug17, pool=ctx.n_train_p1, epochs=ctx.c9_epochs) for f in ctx.folds]

    # 2. Classic TDoA + KF
    vidx = {"S": 0, "D": int(ctx.views["vD"]), "O": int(ctx.views["vO"])}
    tdv = {f: {v: ctx.views["tdoa"][vi][ctx.fold_sets[f][1]].astype(np.float64) for v, vi in vidx.items()} for f in ctx.folds}
    tdr = {f: ctx.racks2["tdoa"].astype(np.float64) for f in ctx.folds}
    tdoa_ev = prior_eval(tdv, tdr, ctx)
    sel_td = kf_select(ctx, tdv, qs, rs)
    fv_td = {f: {v: kf_bank(tdv[f][v], ctx.racks["t"][ctx.fold_sets[f][1]], [sel_td["q"]], [sel_td["r"]])[0] for v in VIEWS} for f in ctx.folds}
    fr_td = {f: kf_bank(tdr[f], ctx.racks2["t"], [sel_td["q"]], [sel_td["r"]])[0] for f in ctx.folds}
    tdoa_kf_ev = {"selection": sel_td, **prior_eval(fv_td, fr_td, ctx)}

    # 3. Evaluate priors + KF + Blocks 2-4
    d_1pkt, _ = ensure_single_packet(ctx)
    priors = {
        "Config 9": (d_c9, "c9"),
        "C9-Aug9": (d_aug9, "c9"),
        "C9-Aug17": (d_aug17, "c9"),
        "PriorNet P1 (official)": (ctx.official_dir, "P1"),
        "Prior-1pkt": (d_1pkt, "P1"),
    }
    results, allp = {}, {}
    for name, (d, pre) in priors.items():
        mv, mr = load_prior_dir(d, ctx.folds, ctx.fold_sets, pre)
        results[name], allp[name] = _evaluate_prior(ctx, name, mv, mr, qs, rs)

    # 4. Block bootstrap on RACKS2 ensemble error
    e_lago = ens_err(ctx.base["_preds_r2"], ctx.gt2)
    boot = {}
    for name in ("Config 9", "C9-Aug9", "C9-Aug17", "Prior-1pkt"):
        for k in ("b34_fixed", "b34_selected", "kf"):
            boot[f"{name} {k} - LAGO"] = block_boot(ens_err(allp[name][k], ctx.gt2) - e_lago, B=B_boot)
    boot["C9-Aug17 prior - Prior-1pkt prior"] = block_boot(
        ens_err(allp["C9-Aug17"]["prior"], ctx.gt2) - ens_err(allp["Prior-1pkt"]["prior"], ctx.gt2), B=B_boot
    )

    p1_npz = ctx.out_dir / "single_packet" / "predictions_1pkt.npz"
    if p1_npz.exists():
        with np.load(p1_npz) as z:
            e_p1kf = ens_err(list(z["lago_1pkt_kf"]), ctx.gt2)
        e_c9kf = ens_err(allp["Config 9"]["kf"], ctx.gt2)
        boot["LAGO - (LAGO-1pkt + KF)"] = block_boot(e_lago - e_p1kf, B=B_boot)
        boot["(LAGO-1pkt + KF) - (Config 9 + KF)"] = block_boot(e_p1kf - e_c9kf, B=B_boot)

    with np.load(d_std / "config9_racks2.npz") as z:
        gt_std = z["gt"].astype(np.float64)
        grp_std = {k: m[:len(gt_std)] for k, m in ctx.groups2.items()}
        std_r2 = r2_summary(list(z["corrected"]), gt_std, grp_std)

    paired_extra = {
        "LAGO - Config 9+KF": paired(ctx.base["J_folds"], results["Config 9"]["kf"]["J_folds"]),
        "LAGO - Config 9 (folds)": paired(ctx.base["J_folds"], results["Config 9"]["prior"]["J_folds"]),
        "tdoa+KF - tdoa": paired(tdoa_kf_ev["J_folds"], tdoa_ev["J_folds"]),
        "C9-Aug17 prior - Prior-1pkt prior (J)": paired(results["C9-Aug17"]["prior"]["J_folds"], results["Prior-1pkt"]["prior"]["J_folds"]),
        "C9-Aug17 prior - Config 9 prior (J)": paired(results["C9-Aug17"]["prior"]["J_folds"], results["Config 9"]["prior"]["J_folds"]),
        "C9-Aug9 prior - Config 9 prior (J)": paired(results["C9-Aug9"]["prior"]["J_folds"], results["Config 9"]["prior"]["J_folds"]),
    }

    return {
        "copy_check": copy_check,
        "train_runs": {"c9": runs_c9, "c9_aug9": runs_aug9, "c9_aug17": runs_aug17},
        "classic_tdoa": tdoa_ev,
        "tdoa+KF": tdoa_kf_ev,
        "LAGO_official": {"J_folds": ctx.base["J_folds"], "J": ctx.base["J"], "racks2": ctx.base["racks2"]},
        "results": results,
        "bootstrap_racks2_ens": boot,
        "paired_extra": paired_extra,
        "coppens2026_standalone_racks2": std_r2,
        "published_config9": PAPER_CONFIG9,
    }


def format_report(r):
    L = [
        "## Baseline comparison: Coppens et al. (2026) Config 9 (`baseline_comparison`)",
        "",
        f"- Copy check (pool=1, 2 epochs vs Config 9 fold 0): ok={r['copy_check']['ok']}",
        f"- Config 9 standalone RACKS2: {f3(r['coppens2026_standalone_racks2']['mae_mean'])} m (công bố: {r['published_config9']['mae']} m)",
        f"- Classic TDoA: J {f3(r['classic_tdoa']['J'])}, RACKS2 {f3(r['classic_tdoa']['racks2']['mae_mean'])} m | TDoA+KF: J {f3(r['tdoa+KF']['J'])}, RACKS2 {f3(r['tdoa+KF']['racks2']['mae_mean'])} m",
        "",
        "| Prior | Cấu hình | K, κ | J | S | D | O | RACKS2 (TB ± SD) | Ens. | J − LAGO |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    lab = {
        "prior": "prior đơn lẻ", "kf": "prior + KF",
        "b3_fixed": "khối 2–3, cal tắt", "b34_fixed": "khối 2–4 (cố định)", "b34_selected": "khối 2–4 (chọn K, κ)",
    }
    for name, rr in r["results"].items():
        for k in ("prior", "kf", "b3_fixed", "b34_fixed", "b34_selected"):
            v = rr[k]
            kk = (
                f"{v['K']}, {v['kappa']:g}" if k == "b34_selected" else (
                    f"{32}, {0.1}" if k.startswith("b3") else (
                        f"q {v['selection']['q']:g}, r {v['selection']['r']:g}" if k == "kf" else "–"
                    )
                )
            )
            pj = v["paired_J_vs_LAGO"]
            L.append(
                f"| {name} | {lab[k]} | {kk} | {f3(v['J'])} | " + " | ".join(f3(np.mean(v["val"][x])) for x in VIEWS)
                + f" | {f3(v['racks2']['mae_mean'])} ± {f3(v['racks2']['mae_sd'])} | {f3(v['racks2']['ens_mae'])} | "
                f"{pj['mean']:+.4f} ± {pj['sd']:.4f} |"
            )
    L += ["", "Block bootstrap trên RACKS2 (MAE ensemble):", ""]
    for k, v in r["bootstrap_racks2_ens"].items():
        L.append(f"- {k}: {v['mean']:+.4f} m, CI 95% [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    L += ["", "So sánh ghép cặp:", ""] + [f"- {k}: {pfmt(p)}" for k, p in r["paired_extra"].items()] + [""]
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
