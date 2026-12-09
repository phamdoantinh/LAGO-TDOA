"""Sanity check and split/configuration audit (former E10 + input check)."""
import argparse
import json

import numpy as np

from lago_pkg.config import ENC, LAGO, PRIOR, Q, V
from lago_pkg.data.splits import Split, audit
from lago_pkg.paths import ROOT

from .common.context import load_context
from .common.fuser_eval import pipeline
from .common.report import f3
from .common.stats import prior_eval, sha


def run(ctx):
    off = json.loads((ctx.official_dir / "results.json").read_text(encoding="utf-8"))
    pe = prior_eval(ctx.p1_val, ctx.p1_r2, ctx)
    base = pipeline(ctx, ctx.p1_val, ctx.p1_r2)
    d_J = max(abs(a - off["validation"]["J"][f]) for a, f in zip(base["J_folds"], ctx.folds))
    with np.load(ctx.official_dir / "predictions.npz") as z:
        d_pred = max(float(np.abs(p - z["racks2"][f]).max()) for p, f in zip(base["_preds_r2"], ctx.folds))
    ok = d_J < 1e-5 and d_pred < 1e-3
    ctx.base = base
    ctx.base_prior = pe
    input_check = {
        "ok": ok,
        "LAGO_J_maxdiff_vs_official": d_J,
        "LAGO_racks2_pred_maxdiff_vs_official_m": d_pred,
        "LAGO_J_folds": base["J_folds"],
        "prior_P1_J_folds": pe["J_folds"],
    }
    ctx.log(f"input check: LAGO J diff {d_J:.2e}, RACKS2 pred diff {d_pred:.2e} m (ok={ok})")

    t, t2 = ctx.racks["t"], ctx.racks2["t"]
    gaps = []
    for f in ctx.folds:
        tr = Split(t, ctx.fold_sets[f][0], PRIOR["window"])
        va = Split(t, ctx.fold_sets[f][1], PRIOR["window"])
        gaps.append(audit(tr, va, t))
        audit(tr, Split(t, ctx.fold_sets[f][1], ctx.K0), t)
        audit(Split(t, ctx.fold_sets[f][0], ctx.K0), Split(t, ctx.fold_sets[f][1], ctx.K0), t)

    cfg = json.loads((ctx.official_dir / "config.json").read_text(encoding="utf-8"))
    rt = lambda d: json.loads(json.dumps(d))  # noqa: E731
    seeds_prior = [json.loads((ctx.official_dir / f"P1_f{f}.json").read_text(encoding="utf-8"))["seed"] for f in ctx.folds]
    fold_sizes = [[int(len(a)), int(len(b))] for a, b in (ctx.fold_sets[f] for f in ctx.folds)]
    return {
        "audit_passed_all_folds": True,
        "min_train_val_gap_s": min(gaps),
        "fold_sizes_train_val": fold_sizes,
        "racks_time": [float(t.min()), float(t.max())],
        "racks2_time": [float(t2.min()), float(t2.max())],
        "racks_racks2_time_overlap": bool(t2.min() <= t.max() and t.min() <= t2.max()),
        "official_config_equals_constants": {
            "variant": cfg.get("variant") == rt(V),
            "prior": cfg["prior"] == rt(PRIOR),
            "params": cfg["params"] == rt(Q),
            "LAGO": cfg.get("LAGO") == rt(LAGO),
            "encoder": cfg["encoder"] == rt(ENC),
            "epochs": cfg["epochs"],
            "folds": cfg["folds"],
        },
        "seeds": {"prior": seeds_prior, "link": [1000 + f for f in ctx.folds]},
        "sha256": {
            "config.py": sha(ROOT / "lago_pkg" / "config.py"),
            "fuser.py": sha(ROOT / "lago_pkg" / "fusion" / "fuser.py"),
            "solver.py": sha(ROOT / "lago_pkg" / "fusion" / "solver.py"),
            **{p.name: sha(p) for p in sorted(ctx.cache_dir.glob("*.npz"))},
        },
        "input_check": input_check,
    }


def format_report(r):
    ic = r["input_check"]
    return [
        "## Kiểm tra đầu vào và split (`sanity_and_audit`)",
        "",
        f"- Tái lập file chính thức: J LAGO lệch {ic['LAGO_J_maxdiff_vs_official']:.1e}; dự đoán RACKS2 lệch {ic['LAGO_racks2_pred_maxdiff_vs_official_m']:.1e} m (đạt: {ic['ok']})",
        f"- Audit split đạt ở mọi fold; khoảng cách nhỏ nhất train–validation {r['min_train_val_gap_s']:.2f} s; RACKS và RACKS2 chồng thời gian: {r['racks_racks2_time_overlap']}",
        f"- Cấu hình chính thức trùng hằng số: {r['official_config_equals_constants']}",
        f"- J chính thức (prior P1 / LAGO): {f3(sum(ic['prior_P1_J_folds']) / len(ic['prior_P1_J_folds']))} / {f3(sum(ic['LAGO_J_folds']) / len(ic['LAGO_J_folds']))}",
        "",
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lago")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ctx = load_context(variant=args.variant, smoke=args.smoke)
    res = run(ctx)
    print("\n".join(format_report(res)))


if __name__ == "__main__":
    main()
