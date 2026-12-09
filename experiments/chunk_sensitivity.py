"""Training chunk-schedule sensitivity (former E2): (chunk x chunks_per_step) vs official 24x16."""
import argparse

from lago_pkg.config import PRIOR

from .common.context import load_context
from .common.fuser_eval import eval_prior_dir, pipeline
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval, strip
from .common.train_helpers import train_priors

CHUNKS = [(12, 32), (48, 8), (24, 8), (24, 32)]


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)

    res = {"variants": {}}
    saved = (PRIOR["chunk"], PRIOR["chunks_per_step"])
    for ch, cps in CHUNKS:
        d = ctx.out_dir / f"chunk_{ch}x{cps}"
        PRIOR["chunk"], PRIOR["chunks_per_step"] = ch, cps
        try:
            runs = train_priors(ctx, d, ctx.n_train_p1, PRIOR["window"])
        finally:
            PRIOR["chunk"], PRIOR["chunks_per_step"] = saved
        pe, pl, _ = eval_prior_dir(ctx, d)
        res["variants"][f"{ch}x{cps}"] = {"train": runs, "prior": pe, "pipeline": pl}
        ctx.log(f"chunk_sensitivity {ch}x{cps}: prior J {pe['J']:.4f} | LAGO J {pl['J']:.4f}")
    assert (PRIOR["chunk"], PRIOR["chunks_per_step"]) == saved
    res["variants"]["24x16 (official)"] = {"prior": ctx.base_prior, "pipeline": strip(ctx.base)}
    ref = res["variants"]["24x16 (official)"]
    res["paired_prior_J_vs_24x16"] = {k: paired(v["prior"]["J_folds"], ref["prior"]["J_folds"]) for k, v in res["variants"].items() if "official" not in k}
    res["paired_pipeline_J_vs_24x16"] = {k: paired(v["pipeline"]["J_folds"], ref["pipeline"]["J_folds"]) for k, v in res["variants"].items() if "official" not in k}
    return res


def format_report(r):
    L = [
        "## Chunk sensitivity (`chunk_sensitivity`)",
        "",
        "| Chunk × số chunk/bước | J prior | J LAGO | RACKS2 LAGO |",
        "|---|---|---|---|",
    ]
    for k, v in r["variants"].items():
        L.append(f"| {k} | {f3(v['prior']['J'])} | {f3(v['pipeline']['J'])} | {f3(v['pipeline']['racks2']['mae_mean'])} |")
    L += [""] + [f"- prior J, {k} − 24x16: {pfmt(p)}" for k, p in r["paired_prior_J_vs_24x16"].items()]
    L += [f"- LAGO J, {k} − 24x16: {pfmt(p)}" for k, p in r["paired_pipeline_J_vs_24x16"].items()] + [""]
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
