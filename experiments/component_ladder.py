"""Component ladder (former g3_ladder.py): P0 -> P1 -> L1 (+Solver) -> L2 (+LinkNet) -> LAGO -> LAGO+Aux."""
import argparse

import numpy as np

from lago_pkg.config import Q, VIEWS
from lago_pkg.fusion.fuser import Fuser

from .augmentation_ablation import ensure_p0
from .common.context import load_context, load_prior_dir
from .common.fuser_eval import pipeline
from .common.report import f3, pfmt
from .common.stats import mae, paired, prior_eval, r2_summary, strip

GRID_K = [16, 32]
GRID_KAP = [0.1, 0.3, 1.0, 3.0]


def run(ctx):
    d_p0, _ = ensure_p0(ctx)
    p0_val, p0_r2 = load_prior_dir(d_p0, ctx.folds, ctx.fold_sets, "P1")
    pe_p0 = prior_eval(p0_val, p0_r2, ctx)
    pe_p1 = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    rungs_cfg = {
        "L1 (+WindowSolver)": dict(bias=False, weight=False, cal=False),
        "L2 (+LinkNet)": dict(bias=True, weight=True, cal=False),
        "LAGO (Blocks 1-4)": dict(bias=True, weight=True, cal=True),
    }

    rungs = {
        "P0 (Prior-Dropout)": {"prior": pe_p0, "J_folds": pe_p0["J_folds"], "J": pe_p0["J"], "racks2": pe_p0["racks2"], "_preds_r2": [p0_r2[f] for f in ctx.folds]},
        "P1 (Prior-Aug)": {"prior": pe_p1, "J_folds": pe_p1["J_folds"], "J": pe_p1["J"], "racks2": pe_p1["racks2"], "_preds_r2": [ctx.p1_r2[f] for f in ctx.folds]},
    }
    grid_out = {}

    for name, cfg in rungs_cfg.items():
        grid = {}
        for K in GRID_K:
            for kap in GRID_KAP:
                grid[(K, kap)] = strip(pipeline(ctx, ctx.p1_val, ctx.p1_r2, K=K, kappa=kap, r2=False, **cfg))
        best_k = min(sorted(grid, key=lambda k: (k[1], k[0])), key=lambda k: round(grid[k]["J"], 12))
        sel_res = pipeline(ctx, ctx.p1_val, ctx.p1_r2, K=best_k[0], kappa=best_k[1], r2=True, **cfg)
        grid_out[name] = {f"K={K},kappa={kap}": grid[(K, kap)]["J"] for K, kap in grid}
        rungs[name] = {
            "selected": {"K": best_k[0], "kappa": best_k[1]},
            **strip(sel_res),
            "_preds_r2": sel_res["_preds_r2"],
        }
        ctx.log(f"component_ladder {name}: selected K={best_k[0]} kappa={best_k[1]} | J {sel_res['J']:.4f} | RACKS2 {sel_res['racks2']['mae_mean']:.4f}")

    # Aux rung: LAGO + 6 RACKS2-only anchors (RACKS2 only)
    K_lago, kap_lago = rungs["LAGO (Blocks 1-4)"]["selected"]["K"], rungs["LAGO (Blocks 1-4)"]["selected"]["kappa"]
    A_ext = ctx.L2["apos"].shape[0]
    preds_aux = []
    for f in ctx.folds:
        lk = ctx.links[f]
        fu = Fuser(
            ctx.racks2["t"], np.arange(len(ctx.gt2)),
            ctx.L2["rho"][:, :A_ext].astype(np.float64), ctx.L2["avail"][:, :A_ext],
            lk["bhat_r2"][:, :A_ext], lk["sig_r2"][:, :A_ext],
            ctx.p1_r2[f], ctx.L2["apos"][:A_ext], ctx.zbars[f], ctx.lo, ctx.hi, ctx.dev,
        )
        preds_aux.append(fu.run(K_lago, kap_lago, True)[0])
    rungs["LAGO+Aux (RACKS2 all anchors)"] = {
        "selected": {"K": K_lago, "kappa": kap_lago},
        "racks2": r2_summary(preds_aux, ctx.gt2, ctx.groups2),
        "_preds_r2": preds_aux,
    }

    np.savez_compressed(
        ctx.out_dir / "ladder_predictions.npz",
        P0=np.array(rungs["P0 (Prior-Dropout)"]["_preds_r2"], np.float32),
        P1=np.array(rungs["P1 (Prior-Aug)"]["_preds_r2"], np.float32),
        L1=np.array(rungs["L1 (+WindowSolver)"]["_preds_r2"], np.float32),
        L2=np.array(rungs["L2 (+LinkNet)"]["_preds_r2"], np.float32),
        LAGO=np.array(rungs["LAGO (Blocks 1-4)"]["_preds_r2"], np.float32),
        LAGO_Aux=np.array(preds_aux, np.float32),
    )

    paired_ladder = {
        "P1 vs P0": paired(rungs["P1 (Prior-Aug)"]["J_folds"], rungs["P0 (Prior-Dropout)"]["J_folds"]),
        "L1 vs P1": paired(rungs["L1 (+WindowSolver)"]["J_folds"], rungs["P1 (Prior-Aug)"]["J_folds"]),
        "L2 vs L1": paired(rungs["L2 (+LinkNet)"]["J_folds"], rungs["L1 (+WindowSolver)"]["J_folds"]),
        "LAGO vs L2": paired(rungs["LAGO (Blocks 1-4)"]["J_folds"], rungs["L2 (+LinkNet)"]["J_folds"]),
        "LAGO vs P1": paired(rungs["LAGO (Blocks 1-4)"]["J_folds"], rungs["P1 (Prior-Aug)"]["J_folds"]),
    }
    return {
        "rungs": {k: strip(v) for k, v in rungs.items()},
        "grid": grid_out,
        "paired_J": paired_ladder,
    }


def format_report(r):
    L = [
        "## Component ladder (`component_ladder`)",
        "",
        "| Bậc | K, κ | J | RACKS2 (TB ± SD) | Ens. | CEP90 |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in r["rungs"].items():
        sel = f"{v['selected']['K']}, {v['selected']['kappa']:g}" if "selected" in v else "–"
        j = f3(v["J"]) if "J" in v else "–"
        r2 = v["racks2"]
        L.append(f"| {name} | {sel} | {j} | {f3(r2['mae_mean'])} ± {f3(r2['mae_sd'])} | {f3(r2['ens_mae'])} | {f3(r2['cep90_mean'])} |")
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
