"""Temporal evidence experiments (former E7a + E7b): history interventions at inference & window lengths."""
import argparse

import numpy as np
import torch

from lago_pkg.config import PRIOR, V, VIEWS
from lago_pkg.data.cache import to_gpu
from lago_pkg.data.splits import Split

from .common.context import load_context
from .common.fuser_eval import eval_prior_dir, pipeline
from .common.report import f3, pfmt
from .common.stats import paired, prior_eval, strip
from .common.train_helpers import load_priornet, train_priors
from .single_packet_bench import ensure_single_packet

MODES = ["full16", "trunc1", "trunc2", "trunc4", "trunc8", "static", "foreign"]


@torch.no_grad()
def _prior_custom(ctx, model, ds, sp, v, Wfull, age_full):
    out = []
    for s in range(0, len(sp.gidx), PRIOR["eval_batch"]):
        T = np.arange(s, min(len(sp.gidx), s + PRIOR["eval_batch"]))
        Wl = Wfull[T]
        valid = Wl >= 0
        Wc = np.where(valid, Wl, 0)
        keys = np.where(valid, sp.gidx[Wc] * ds["Vp"] + v, -1)
        uniq, inv = np.unique(keys[valid], return_inverse=True)
        Wu = np.full(Wl.shape, -1, np.int64)
        Wu[valid] = inv
        pkt = torch.from_numpy(uniq // ds["Vp"]).to(ctx.dev)
        var = torch.from_numpy(uniq % ds["Vp"]).to(ctx.dev)
        av = ds["avail_var"][var, pkt]
        cir = ds["cir"][pkt].float() * av.unsqueeze(-1)
        tdm = ds["tdoa_var"][var, pkt]
        age = np.where(valid, age_full[T], 0.0).astype(np.float32)
        out.append(model(model.encode(cir), torch.from_numpy(Wu).to(ctx.dev), tdm, torch.from_numpy(age).to(ctx.dev)))
    return torch.cat(out).cpu().numpy()


def _windows(sp, mode):
    n = len(sp.gidx)
    W = sp.W.copy()
    Wc = np.clip(W, 0, None)
    age = np.where(W >= 0, sp.t[:, None] - sp.t[Wc], 0.0)
    K = W.shape[1]
    if mode == "full16":
        return W, age
    if mode.startswith("trunc"):
        w = int(mode[5:])
        W[:, :K - w] = -1
        return W, age
    if mode == "static":
        cur = np.arange(n)[:, None]
        W[:, :K - 1] = np.where(W[:, :K - 1] >= 0, cur, -1)
        return W, age
    if mode == "foreign":
        q = (np.arange(n) + n // 2) % n
        Wf = sp.W[q].copy()
        agef = np.where(Wf >= 0, sp.t[q][:, None] - sp.t[np.clip(Wf, 0, None)], 0.0)
        Wf[:, -1] = np.arange(n)
        agef[:, -1] = 0.0
        return Wf, agef
    raise ValueError(mode)


def _run_interventions(ctx):
    if V["prior_kind"] != "transformer":
        return {"skipped": f"history window intervention only applies to transformer prior, got {V['prior_kind']}"}
    ds = to_gpu(ctx.racks, ctx.views["avail"], ctx.views["tdoa"], ctx.dev)
    r2 = to_gpu(ctx.racks2, ctx.racks2["avail"][None], ctx.racks2["tdoa"][None], ctx.dev)
    te = Split(ctx.racks2["t"], np.arange(len(ctx.gt2)), PRIOR["window"])
    vidx = {"S": 0, "D": int(ctx.views["vD"]), "O": int(ctx.views["vO"])}
    mus = {m: ({}, {}) for m in MODES}
    check = []
    for f in ctx.folds:
        model = load_priornet(ctx, ctx.official_dir / f"P1_f{f}.pt")
        g = ctx.fold_sets[f][1]
        va = Split(ctx.racks["t"], g, PRIOR["window"])
        for mode in MODES:
            Wv, av_ = _windows(va, mode)
            mus[mode][0][f] = {v: ctx.views["tdoa"][vi][g].astype(np.float64) + _prior_custom(ctx, model, ds, va, vi, Wv, av_) for v, vi in vidx.items()}
            W2, a2 = _windows(te, mode)
            mus[mode][1][f] = ctx.racks2["tdoa"].astype(np.float64) + _prior_custom(ctx, model, r2, te, 0, W2, a2)
        check.append(max(float(np.abs(mus["full16"][0][f][v] - ctx.p1_val[f][v]).max()) for v in VIEWS))
        check.append(float(np.abs(mus["full16"][1][f] - ctx.p1_r2[f]).max()))
        ctx.log(f"temporal_evidence interventions fold {f} done (full16 diff {max(check[-2:]):.2e} m)")
    del ds, r2
    torch.cuda.empty_cache()
    res = {"full16_maxdiff_vs_official_m": max(check), "modes": {}}
    for mode in MODES:
        pe = prior_eval(*mus[mode], ctx=ctx)
        pl = pipeline(ctx, *mus[mode])
        res["modes"][mode] = {"prior": pe, "pipeline": strip(pl)}
        ctx.log(f"temporal_evidence {mode}: prior J {pe['J']:.4f} | LAGO J {pl['J']:.4f}")
    base = res["modes"]["full16"]
    res["paired_prior_J_vs_full16"] = {m: paired(res["modes"][m]["prior"]["J_folds"], base["prior"]["J_folds"]) for m in MODES if m != "full16"}
    res["paired_pipeline_J_vs_full16"] = {m: paired(res["modes"][m]["pipeline"]["J_folds"], base["pipeline"]["J_folds"]) for m in MODES if m != "full16"}
    return res


def _run_window_lengths(ctx):
    res = {"windows": {}}
    for w in (4, 8):
        d = ctx.out_dir / f"window_{w}"
        runs = train_priors(ctx, d, ctx.n_train_p1, w)
        pe, pl, _ = eval_prior_dir(ctx, d)
        res["windows"][str(w)] = {"train": runs, "prior": pe, "pipeline": pl}
        ctx.log(f"temporal_evidence window {w}: prior J {pe['J']:.4f} | LAGO J {pl['J']:.4f}")
    d1, _ = ensure_single_packet(ctx)
    pe1, pl1, _ = eval_prior_dir(ctx, d1)
    res["windows"]["1"] = {"prior": pe1, "pipeline": pl1, "source": str(d1)}
    res["windows"]["16"] = {"prior": ctx.base_prior, "pipeline": strip(ctx.base), "source": str(ctx.official_dir)}
    ref = res["windows"]["16"]
    res["paired_prior_J_vs_16"] = {w: paired(res["windows"][w]["prior"]["J_folds"], ref["prior"]["J_folds"]) for w in ("1", "4", "8")}
    res["paired_pipeline_J_vs_16"] = {w: paired(res["windows"][w]["pipeline"]["J_folds"], ref["pipeline"]["J_folds"]) for w in ("1", "4", "8")}
    return res


def run(ctx):
    if not hasattr(ctx, "base"):
        ctx.base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
        ctx.base_prior = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)
    return {"interventions": _run_interventions(ctx), "window_lengths": _run_window_lengths(ctx)}


def format_report(r):
    L = ["## Temporal evidence (`temporal_evidence`)", ""]
    iv = r["interventions"]
    if "skipped" in iv:
        L += [f"- Can thiệp lịch sử bỏ qua: {iv['skipped']}", ""]
    else:
        L += [
            f"### Can thiệp lịch sử (official P1, full16 lệch {iv['full16_maxdiff_vs_official_m']:.1e} m)",
            "",
            "| Chế độ | J prior | RACKS2 prior | J LAGO | RACKS2 LAGO |",
            "|---|---|---|---|---|",
        ]
        for k, v in iv["modes"].items():
            L.append(f"| {k} | {f3(v['prior']['J'])} | {f3(v['prior']['racks2']['mae_mean'])} | {f3(v['pipeline']['J'])} | {f3(v['pipeline']['racks2']['mae_mean'])} |")
        L += [""] + [f"- prior J, {k} − full16: {pfmt(p)}" for k, p in iv["paired_prior_J_vs_full16"].items()] + [""]

    wl = r["window_lengths"]
    L += [
        "### Độ dài cửa sổ (train lại)",
        "",
        "| Cửa sổ | J prior | RACKS2 prior | J LAGO | RACKS2 LAGO |",
        "|---|---|---|---|---|",
    ]
    for k in ("1", "4", "8", "16"):
        v = wl["windows"][k]
        L.append(f"| {k} | {f3(v['prior']['J'])} | {f3(v['prior']['racks2']['mae_mean'])} | {f3(v['pipeline']['J'])} | {f3(v['pipeline']['racks2']['mae_mean'])} |")
    L += [""] + [f"- prior J, cửa sổ {k} − 16: {pfmt(p)}" for k, p in wl["paired_prior_J_vs_16"].items()] + [""]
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
