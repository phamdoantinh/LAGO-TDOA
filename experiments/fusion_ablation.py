"""Blocks 2-4 fusion ablation (former E4): bias, sigma-weighting, weight normalization, and calibration."""
import argparse

import numpy as np

from lago_pkg.config import Q

from .common.context import load_context
from .common.fuser_eval import pipeline, weight_mult
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval, strip

VARIANTS = {
    "none": dict(bias=False, weight=False, wnorm=False),
    "bias": dict(bias=True, weight=False, wnorm=False),
    "weight": dict(bias=False, weight=True, wnorm=False),
    "full": dict(bias=True, weight=True, wnorm=False),
    "weight_norm": dict(bias=False, weight=True, wnorm=True),
    "full_norm": dict(bias=True, weight=True, wnorm=True),
}


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    res, preds = {}, {}
    for cal in (False, True):
        for name, kw in VARIANTS.items():
            key = f"{name}|cal={'on' if cal else 'off'}"
            r = pipeline(ctx, ctx.p1_val, ctx.p1_r2, cal=cal, **kw)
            res[key] = strip(r)
            preds[key] = np.array(r["_preds_r2"], np.float32)
            ctx.log(f"fusion_ablation {key}: J {r['J']:.4f} | RACKS2 {r['racks2']['mae_mean']:.4f} ± {r['racks2']['mae_sd']:.4f}")

    mults = {f: weight_mult(ctx, ctx.links[f], f) for f in ctx.folds}
    comp = {}
    for cal in ("off", "on"):
        J = {n: res[f"{n}|cal={cal}"]["J_folds"] for n in VARIANTS}
        comp[f"cal={cal}"] = {
            "full - none": paired(J["full"], J["none"]),
            "bias - none": paired(J["bias"], J["none"]),
            "weight - none": paired(J["weight"], J["none"]),
            "full - bias": paired(J["full"], J["bias"]),
            "full - weight": paired(J["full"], J["weight"]),
            "weight_norm - weight": paired(J["weight_norm"], J["weight"]),
            "full_norm - full": paired(J["full_norm"], J["full"]),
        }
    comp["cal on - off"] = {n: paired(res[f"{n}|cal=on"]["J_folds"], res[f"{n}|cal=off"]["J_folds"]) for n in VARIANTS}
    official_ok = abs(res["full|cal=on"]["J"] - ctx.base["J"]) < 1e-9
    np.savez_compressed(ctx.out_dir / "fusion_ablation_racks2.npz", **{k.replace("|", "__").replace("=", "-"): v for k, v in preds.items()})
    return {
        "setting": {"K": ctx.K0, "kappa": ctx.KAPPA0, **{k: Q[k] for k in ("vel_prior", "huber", "gn_iters", "lm", "sigma0")}},
        "variants": res,
        "paired_J": comp,
        "weight_norm_multiplier_per_fold": mults,
        "full_cal_on_equals_official": official_ok,
    }


def format_report(r):
    L = [
        "## Fusion ablation: bias / weight / calibration (`fusion_ablation`)",
        "",
        "| Biến thể | J | S | D | O | RACKS2 | CEP90 | 3 anchor | West |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, v in r["variants"].items():
        L.append(
            f"| {k} | {f3(v['J'])} | {f3(np.mean(v['val']['S']))} | {f3(np.mean(v['val']['D']))} | "
            f"{f3(np.mean(v['val']['O']))} | {f3(v['racks2']['mae_mean'])} | {f3(v['racks2']['cep90_mean'])} | "
            f"{f3(v['racks2']['groups_mean']['3 anchors'])} | {f3(v['racks2']['groups_mean']['west'])} |"
        )
    L.append("")
    for grp, d in r["paired_J"].items():
        L += [f"- {grp}, {k}: {pfmt(p)}" for k, p in d.items()]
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
