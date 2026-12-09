"""Seed stability experiment (former E11): retrain Prior + LinkNet under extra seeds (100+f, 200+f)."""
import argparse

import numpy as np

from lago_pkg.config import PRIOR

from .common.context import load_context, load_links
from .common.fuser_eval import eval_prior_dir, pipeline
from .common.report import f3
from .common.stats import prior_eval, strip
from .common.train_helpers import train_links_seeded, train_priors


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    res = {"seeds": {"0 (official: prior=fold, link=1000+fold)": {"prior": ctx.base_prior, "pipeline": strip(ctx.base)}}}
    for s in (100, 200):
        d = ctx.out_dir / f"seed_{s}"
        runs = train_priors(ctx, d, ctx.n_train_p1, PRIOR["window"], seed_base=s)
        train_links_seeded(ctx, d, 1000 + s)
        pe, pl, _ = eval_prior_dir(ctx, d, links=load_links(d, ctx.folds))
        res["seeds"][str(s)] = {"train": runs, "prior": pe, "pipeline": pl}
        ctx.log(f"seed_stability seed {s}: prior J {pe['J']:.4f} | LAGO J {pl['J']:.4f} | RACKS2 {pl['racks2']['mae_mean']:.4f}")

    keys = list(res["seeds"])
    for lvl in ("prior", "pipeline"):
        Jm = np.array([res["seeds"][k][lvl]["J_folds"] for k in keys])
        r2 = np.array([res["seeds"][k][lvl]["racks2"]["mae_mean"] for k in keys])
        res[f"{lvl}_seed_sd_of_J_per_fold"] = Jm.std(0, ddof=1).tolist()
        res[f"{lvl}_seed_sd_of_J_mean_over_folds"] = float(Jm.std(0, ddof=1).mean())
        res[f"{lvl}_J_mean_per_seed"] = Jm.mean(1).tolist()
        res[f"{lvl}_racks2_mae_per_seed"] = r2.tolist()
        res[f"{lvl}_racks2_mae_sd_over_seeds"] = float(r2.std(ddof=1))
    return res


def format_report(r):
    L = [
        "## Seed stability (`seed_stability`)",
        "",
        "| Seed | J prior | J LAGO | RACKS2 LAGO |",
        "|---|---|---|---|",
    ]
    for k, v in r["seeds"].items():
        L.append(f"| {k} | {f3(v['prior']['J'])} | {f3(v['pipeline']['J'])} | {f3(v['pipeline']['racks2']['mae_mean'])} |")
    L += [
        "",
        f"- SD do seed của J (TB qua fold): prior {r['prior_seed_sd_of_J_mean_over_folds']:.4f}, LAGO {r['pipeline_seed_sd_of_J_mean_over_folds']:.4f}",
        f"- SD do seed của MAE RACKS2 (TB các model): prior {r['prior_racks2_mae_sd_over_seeds']:.4f}, LAGO {r['pipeline_racks2_mae_sd_over_seeds']:.4f}",
        "",
    ]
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
