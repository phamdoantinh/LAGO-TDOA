"""Side-by-side comparison of all finished variants -> compare[_tag]/ (png, csv, md). No torch needed."""
import csv
import json

import numpy as np

from ..config import VARIANTS, out_dir_for
from ..paths import ROOT


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def compare(tag=None):
    plt = _plt()
    runs = {}
    for name in VARIANTS:
        out = out_dir_for(name, tag)
        if (out / "results.json").exists():
            runs[name] = (out, json.loads((out / "results.json").read_text(encoding="utf-8")))
    if not runs:
        print("no finished runs found (looking for runs*/results.json)")
        return
    dest = ROOT / ("compare" + (f"_{tag}" if tag else ""))
    dest.mkdir(parents=True, exist_ok=True)

    # ---- mean training curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, (out, res) in runs.items():
        hs = [json.loads(p.read_text(encoding="utf-8"))["history"] for p in sorted(out.glob("P1_f*.json"))]
        n = min(len(h) for h in hs)
        ax[0].plot(np.mean([[x["train_loss"] for x in h[:n]] for h in hs], 0), label=name)
        ax[1].plot(np.mean([[x["val_mse"] for x in h[:n]] for h in hs], 0), label=name)
    ax[0].set_title("Prior training loss (mean over folds)")
    ax[1].set_title("Prior validation MSE (mean over folds)")
    for a in ax:
        a.set_xlabel("epoch")
        a.set_yscale("log")
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(dest / "compare_loss.png", dpi=150)
    plt.close(fig)

    # ---- table
    rows = []
    for name, (out, res) in runs.items():
        v, r = res["validation"], res["racks2"]
        pri = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("P1_f*.json"))]
        rows.append({"variant": name,
                     "val_J": float(np.mean(v["J"])), "val_S": float(np.mean(v["LAGO_mae"]["S"])), "val_D": float(np.mean(v["LAGO_mae"]["D"])),
                     "val_O": float(np.mean(v["LAGO_mae"]["O"])),
                     "val_prior_only_J": float(np.mean([np.mean(v["prior_P1_mae"][k]) for k in ("S", "D", "O")])),
                     "racks2_LAGO_mean": r["LAGO_mae_mean"], "racks2_LAGO_std": r["LAGO_mae_std"] if r["LAGO_mae_std"] is not None else float("nan"),
                     "racks2_LAGO_ensemble": r["LAGO_ensemble"]["mae"], "racks2_prior_only": float(np.mean(r["prior_P1_mae_per_model"])),
                     "racks2_tdoa": r["tdoa_mae"], "params": pri[0]["params"], "mean_best_epoch": float(np.mean([p["best_epoch"] for p in pri])),
                     "prior_train_minutes": float(sum(p["seconds"] for p in pri) / 60)})
    with open(dest / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        md.append("| " + " | ".join(r[k] if isinstance(r[k], str) else (f"{r[k]:.4g}") for k in keys) + " |")
    (dest / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- bars
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    names = [r["variant"] for r in rows]
    xs = np.arange(len(names))
    for i, (k, lab) in enumerate((("val_S", "S"), ("val_D", "D"), ("val_O", "O"), ("val_J", "J"))):
        ax[0].bar(xs + (i - 1.5) * 0.2, [r[k] for r in rows], 0.2, label=lab)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(names)
    ax[0].set_title("RACKS validation, MAE 3D (m)")
    ax[0].legend()
    ax[1].bar(xs - 0.2, [r["racks2_prior_only"] for r in rows], 0.2, label="prior only")
    ax[1].bar(xs, [r["racks2_LAGO_mean"] for r in rows], 0.2, yerr=[0 if np.isnan(r["racks2_LAGO_std"]) else r["racks2_LAGO_std"] for r in rows],
              label="full pipeline (mean ± std)")
    ax[1].bar(xs + 0.2, [r["racks2_LAGO_ensemble"] for r in rows], 0.2, label="full pipeline, ensemble")
    ax[1].axhline(rows[0]["racks2_tdoa"], color="k", ls="--", label="classic TDoA")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(names)
    ax[1].set_title("RACKS2 test, MAE 3D (m)")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(dest / "compare_mae.png", dpi=150)
    plt.close(fig)
    print(f"comparison of {', '.join(names)} -> {dest}")
