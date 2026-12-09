"""Single-packet benchmark (former G3_Test_Bench + E13): Prior-1pkt, LAGO-1pkt (K=1), and LAGO-1pkt + KF."""
import argparse
import json

import numpy as np

from lago_pkg.config import VIEWS

from .common.context import load_context, load_prior_dir
from .common.fuser_eval import pipeline
from .common.kalman import kf_bank, kf_select
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval, strip
from .common.train_helpers import train_priors

KAPPAS = (0.1, 0.3, 1.0, 3.0)
QS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
RS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]


def ensure_single_packet(ctx):
    """Train or load 1-packet prior (window=1, P1 recipe) into out_dir/single_packet."""
    d = ctx.out_dir / "single_packet"
    runs = train_priors(ctx, d, ctx.n_train_p1, window=1)
    return d, runs


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    d, runs = ensure_single_packet(ctx)
    mv, mr = load_prior_dir(d, ctx.folds, ctx.fold_sets, "P1")
    pe = prior_eval(mv, mr, ctx)

    grid = {}
    for kappa in KAPPAS:
        grid[str(kappa)] = strip(pipeline(ctx, mv, mr, K=1, kappa=kappa, cal=False, r2=False))
        ctx.log(f"single_packet kappa={kappa}: J {grid[str(kappa)]['J']:.4f}")

    best_kappa = min(KAPPAS, key=lambda k: (round(grid[str(k)]["J"], 6), k))
    lago_1pkt = pipeline(ctx, mv, mr, K=1, kappa=best_kappa, cal=False)
    lago_1pkt_cal = pipeline(ctx, mv, mr, K=1, kappa=best_kappa, cal=True)

    # Kalman filter on top of LAGO-1pkt (E13)
    sv = {f: {v: lago_1pkt["_preds_val"][(f, v)].astype(np.float64) for v in VIEWS} for f in ctx.folds}
    sr = {f: lago_1pkt["_preds_r2"][i].astype(np.float64) for i, f in enumerate(ctx.folds)}
    qs = [1e-2, 0.1] if ctx.smoke else QS
    rs = [0.2, 0.5] if ctx.smoke else RS
    sel = kf_select(ctx, sv, qs, rs)
    q, r = sel["q"], sel["r"]
    fv = {f: {v: kf_bank(sv[f][v], ctx.racks["t"][ctx.fold_sets[f][1]], [q], [r])[0] for v in VIEWS} for f in ctx.folds}
    fr = {f: kf_bank(sr[f], ctx.racks2["t"], [q], [r])[0] for f in ctx.folds}
    ev_kf = prior_eval(fv, fr, ctx)
    assert abs(ev_kf["J"] - sel["J"]) < 1e-9

    np.savez_compressed(
        d / "predictions_1pkt.npz",
        prior_1pkt=np.array([mr[f] for f in ctx.folds], np.float32),
        lago_1pkt=np.array(lago_1pkt["_preds_r2"], np.float32),
        lago_1pkt_cal=np.array(lago_1pkt_cal["_preds_r2"], np.float32),
        lago_1pkt_kf=np.array([fr[f] for f in ctx.folds], np.float32),
    )

    out = {
        "train": runs,
        "selected_kappa": best_kappa,
        "kappa_grid_J": {str(k): grid[str(k)]["J"] for k in KAPPAS},
        "prior_1pkt": pe,
        "lago_1pkt": strip(lago_1pkt),
        "lago_1pkt_calib": strip(lago_1pkt_cal),
        "lago_1pkt_kf": {"selection": sel, **ev_kf},
        "paired_J": {
            "LAGO - (LAGO-1pkt + KF)": paired(ctx.base["J_folds"], ev_kf["J_folds"]),
            "(LAGO-1pkt + KF) - LAGO-1pkt": paired(ev_kf["J_folds"], lago_1pkt["J_folds"]),
            "LAGO-1pkt - Prior-1pkt": paired(lago_1pkt["J_folds"], pe["J_folds"]),
        },
    }
    (d / "summary.json").write_text(json.dumps({"kappa": best_kappa, "J": lago_1pkt["J"], "racks2": lago_1pkt["racks2"]["mae_mean"]}, indent=1), encoding="utf-8")
    ctx.log(f"single_packet_bench: kappa={best_kappa} | 1pkt J {lago_1pkt['J']:.4f} | 1pkt+KF J {ev_kf['J']:.4f} RACKS2 {ev_kf['racks2']['mae_mean']:.4f}")
    return out


def format_report(r):
    L = [
        "## Single-packet benchmark & Kalman filter (`single_packet_bench`)",
        "",
        f"κ chọn trên validation: **{r['selected_kappa']:g}** (grid J: " + ", ".join(f"{k} → {f3(v)}" for k, v in r["kappa_grid_J"].items()) + ").",
        "",
        "| Phương pháp | J | S | D | O | RACKS2 (TB ± SD) | Ens. |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in (
        ("prior_1pkt", "Prior-1pkt"),
        ("lago_1pkt", "LAGO-1pkt (K=1, cal off)"),
        ("lago_1pkt_calib", "LAGO-1pkt + calib"),
        ("lago_1pkt_kf", "LAGO-1pkt + KF"),
    ):
        v = r[key]
        L.append(
            f"| {label} | {f3(v['J'])} | " + " | ".join(f3(np.mean(v["val"][x])) for x in VIEWS)
            + f" | {f3(v['racks2']['mae_mean'])} ± {f3(v['racks2']['mae_sd'])} | {f3(v['racks2']['ens_mae'])} |"
        )
    L += [""] + [f"- {k}: {pfmt(p)}" for k, p in r["paired_J"].items()] + [""]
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
