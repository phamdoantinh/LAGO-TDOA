"""Prior augmentation ablation (former E1): NoAug (1) vs P0 dropout-only (9) vs P1 dropout+offset (17)."""
import argparse

import numpy as np

from lago_pkg.config import PRIOR, VIEWS

from .common.context import load_context
from .common.fuser_eval import eval_prior_dir, pipeline
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval, strip
from .common.train_helpers import train_priors


def ensure_p0(ctx):
    """Train or load P0 (9 variants: original + 8 anchor dropout) into out_dir/p0_dropout."""
    d = ctx.out_dir / "p0_dropout"
    runs = train_priors(ctx, d, ctx.n_train_p0, PRIOR["window"])
    return d, runs


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    d_noaug = ctx.out_dir / "noaug"
    runs_noaug = train_priors(ctx, d_noaug, 1, PRIOR["window"])
    pe_n, pl_n, _ = eval_prior_dir(ctx, d_noaug)

    d_p0, runs_p0 = ensure_p0(ctx)
    pe_0, pl_0, _ = eval_prior_dir(ctx, d_p0)

    rows = {
        "NoAug (1 variant)": {"prior": pe_n, "pipeline": pl_n, "train": runs_noaug},
        f"P0 = original + dropout ({ctx.n_train_p0} variants)": {"prior": pe_0, "pipeline": pl_0, "train": runs_p0},
        f"P1 = P0 + dropout+offset ({ctx.n_train_p1} variants)": {"prior": ctx.base_prior, "pipeline": strip(ctx.base)},
    }
    n, z, o = (rows[k] for k in rows)
    comp = {}
    for lvl in ("prior", "pipeline"):
        comp[lvl] = {
            "J: P0 - NoAug": paired(z[lvl]["J_folds"], n[lvl]["J_folds"]),
            "J: P1 - P0": paired(o[lvl]["J_folds"], z[lvl]["J_folds"]),
            "J: P1 - NoAug": paired(o[lvl]["J_folds"], n[lvl]["J_folds"]),
        }
        for v in VIEWS:
            comp[lvl][f"{v}: P0 - NoAug"] = paired(z[lvl]["val"][v], n[lvl]["val"][v])
            comp[lvl][f"{v}: P1 - P0"] = paired(o[lvl]["val"][v], z[lvl]["val"][v])
    ctx.log(f"augmentation_ablation: prior J NoAug {pe_n['J']:.4f} P0 {pe_0['J']:.4f} P1 {ctx.base_prior['J']:.4f}")
    return {"rows": rows, "paired": comp}


def format_report(r):
    L = [
        "## Augmentation ablation (`augmentation_ablation`)",
        "",
        "| Prior | J prior | S | D | O | RACKS2 prior | J LAGO | RACKS2 LAGO |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in r["rows"].items():
        pv = v["prior"]
        L.append(
            f"| {k} | {f3(pv['J'])} | {f3(np.mean(pv['val']['S']))} | {f3(np.mean(pv['val']['D']))} | "
            f"{f3(np.mean(pv['val']['O']))} | {f3(pv['racks2']['mae_mean'])} | {f3(v['pipeline']['J'])} | "
            f"{f3(v['pipeline']['racks2']['mae_mean'])} |"
        )
    L += [""] + [f"- prior, {k}: {pfmt(p)}" for k, p in r["paired"]["prior"].items()] + [""]
    L += [f"- LAGO, {k}: {pfmt(p)}" for k, p in r["paired"]["pipeline"].items() if k.startswith("J")] + [""]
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
