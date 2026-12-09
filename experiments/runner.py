"""Unified runner for the modular experiment suite."""
import argparse
import json
import sys
import time
import traceback

import torch

from lago_pkg.config import LAGO, PRIOR, Q, VARIANTS

from . import (
    augmentation_ablation,
    baseline_comparison,
    chunk_sensitivity,
    component_ladder,
    fusion_ablation,
    link_uncertainty,
    online_calibration,
    prior_weak_direction,
    sanity_and_audit,
    seed_stability,
    single_packet_bench,
    spatial_breakdown,
    temporal_evidence,
)
from .common.context import load_context
from .common.stats import jsonable, strip

STAGES = [
    ("sanity_and_audit", sanity_and_audit),
    ("link_uncertainty", link_uncertainty),
    ("fusion_ablation", fusion_ablation),
    ("prior_weak_direction", prior_weak_direction),
    ("online_calibration", online_calibration),
    ("augmentation_ablation", augmentation_ablation),
    ("single_packet_bench", single_packet_bench),
    ("component_ladder", component_ladder),
    ("temporal_evidence", temporal_evidence),
    ("chunk_sensitivity", chunk_sensitivity),
    ("seed_stability", seed_stability),
    ("baseline_comparison", baseline_comparison),
    ("spatial_breakdown", spatial_breakdown),
]


def write_summary_report(out_dir, results, errors, t0, variant):
    L = [
        f"# Thực nghiệm tổng hợp ({variant})",
        "",
        f"Sinh tự động bởi `python -m experiments.runner` lúc {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 3600:.2f} giờ).",
        "Quy tắc: `experiments/PROTOCOL.md`. Mọi so sánh ghép cặp a − b theo fold, âm = a tốt hơn.",
        "",
    ]
    if errors:
        L += ["## Lỗi", ""] + [f"- {k}: xem `{k}_ERROR.txt`" for k in errors] + [""]
    for name, mod in STAGES:
        if name in results:
            L += mod.format_report(results[name])
    (out_dir / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Run LAGO-TDoA experiment suite")
    ap.add_argument("--variant", choices=list(VARIANTS), default="lago")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exp", nargs="+", default=None, help="Run specific experiment module names only")
    ap.add_argument("--force", action="store_true", help="Re-run even if <exp>.json already exists")
    ap.add_argument("--out", default=None)
    ap.add_argument("--official-dir", default=None)
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()

    t0 = time.time()
    ctx = load_context(variant=args.variant, smoke=args.smoke, out_dir=args.out, official_dir=args.official_dir, cache_dir=args.cache)
    for flag in ("DONE", "FAILED"):
        (ctx.out_dir / flag).unlink(missing_ok=True)

    (ctx.out_dir / "config.json").write_text(json.dumps(jsonable({
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "variant": args.variant,
        "smoke": args.smoke,
        "folds": ctx.folds,
        "epochs": ctx.epochs,
        "link_epochs": ctx.link_epochs,
        "c9_epochs": ctx.c9_epochs,
        "bootstrap": ctx.n_boot,
        "LAGO": LAGO,
        "prior": PRIOR,
        "params": Q,
        "python": sys.version,
        "torch": torch.__version__,
    }), indent=1), encoding="utf-8")

    selected = STAGES if args.exp is None else [(n, m) for n, m in STAGES if n in set(args.exp)]
    results, errors = {}, []

    for name, mod in selected:
        path = ctx.out_dir / f"{name}.json"
        if path.exists() and not args.force:
            results[name] = json.loads(path.read_text(encoding="utf-8"))
            ctx.log(f"{name}: done earlier, loaded")
            if name == "sanity_and_audit" and not results[name]["input_check"]["ok"]:
                ctx.log("INPUT CHECK FAILED in cached sanity_and_audit; stopping.")
                errors.append(name)
                break
            continue

        t1 = time.time()
        ctx.log(f"===== {name} start")
        try:
            res = mod.run(ctx)
            path.write_text(json.dumps(jsonable(strip(res)), indent=1), encoding="utf-8")
            results[name] = json.loads(path.read_text(encoding="utf-8"))
            ctx.log(f"===== {name} done in {(time.time() - t1) / 60:.1f} min")
            if name == "sanity_and_audit" and not results[name]["input_check"]["ok"]:
                ctx.log("INPUT CHECK FAILED: official results not reproduced; stopping.")
                errors.append("input_check")
                break
        except Exception:
            errors.append(name)
            (ctx.out_dir / f"{name}_ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
            ctx.log(f"===== {name} FAILED (see {name}_ERROR.txt):\n{traceback.format_exc()}")
            torch.cuda.empty_cache()

    write_summary_report(ctx.out_dir, results, errors, t0, args.variant)
    (ctx.out_dir / "DONE").write_text(json.dumps({
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hours": (time.time() - t0) / 3600,
        "errors": errors,
    }, indent=1), encoding="utf-8")
    ctx.log(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h; errors: {errors or 'none'}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
