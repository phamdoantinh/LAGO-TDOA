"""Loss / validation plots of one run directory. Reads only the JSON files written by `run` (no torch needed).

  plots/prior_loss_all_folds.png   train loss and validation MSE of the prior, every fold overlaid (star = kept epoch)
  plots/prior_loss_per_fold.png    train + validation per fold (SIA: also the other inference mode)
  plots/ae_loss.png                CNN-AE pre-training and joint reconstruction loss (sia_cnnae only)
  plots/link_loss.png              link network train NLL and validation link MAE per epoch
  plots/validation_mae.png         LAGO vs prior-only MAE per fold, views S / D / O (RACKS validation)
  plots/racks2_mae.png             RACKS2 MAE per model, classic TDoA reference, MAE by group
  history_prior.csv, history_link.csv   the same curves as tables
"""
import csv
import json
from pathlib import Path


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _load_folds(out, stem):
    runs = {}
    for p in sorted(out.glob(f"{stem}_f*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[int(r["fold"])] = r
    return runs


def plot_variant(out_dir, title=None):
    plt = _plt()
    out = Path(out_dir)
    pl = out / "plots"
    pl.mkdir(parents=True, exist_ok=True)
    title = title or out.name
    made = []

    # ---------------- prior
    prior = _load_folds(out, "P1")
    if prior:
        _write_csv(out / "history_prior.csv", [dict(fold=f, **h) for f, r in sorted(prior.items()) for h in r["history"]])
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for f, r in sorted(prior.items()):
            h = r["history"]
            ep = [x["epoch"] for x in h]
            line, = ax[0].plot(ep, [x["train_loss"] for x in h], label=f"fold {f}")
            ax[1].plot(ep, [x["val_mse"] for x in h], color=line.get_color(), label=f"fold {f}")
            ax[1].scatter([r["best_epoch"]], [r["best_val_mse"]], marker="*", s=110, color=line.get_color(), edgecolor="k", zorder=3)
        ax[0].set_title("Prior: training loss (MSE of delta p, m$^2$)")
        ax[1].set_title("Prior: validation MSE (star = kept epoch)")
        for a in ax:
            a.set_xlabel("epoch")
            a.set_yscale("log")
            a.grid(alpha=.3)
            a.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(pl / "prior_loss_all_folds.png", dpi=150)
        plt.close(fig)
        made.append("prior_loss_all_folds.png")

        n = len(prior)
        cols = min(3, n)
        rows = -(-n // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False)
        for ax, (f, r) in zip(axes.ravel(), sorted(prior.items())):
            h = r["history"]
            ep = [x["epoch"] for x in h]
            ax.plot(ep, [x["train_loss"] for x in h], label="train")
            ax.plot(ep, [x["val_mse"] for x in h], label=f"validation ({r.get('infer') or 'window'})")
            for key in sorted({k for x in h for k in x if k.startswith("val_mse_")}):
                pts = [(x["epoch"], x[key]) for x in h if key in x]
                ax.scatter(*zip(*pts), s=18, marker="x", label=key.replace("val_mse_", "validation, ") + " mode", zorder=3)
            ax.scatter([r["best_epoch"]], [r["best_val_mse"]], marker="*", s=110, color="k", zorder=4, label="kept epoch")
            ax.set_title(f"fold {f}")
            ax.set_yscale("log")
            ax.set_xlabel("epoch")
            ax.grid(alpha=.3)
            ax.legend(fontsize=8)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.suptitle(title + ": prior loss per fold")
        fig.tight_layout()
        fig.savefig(pl / "prior_loss_per_fold.png", dpi=150)
        plt.close(fig)
        made.append("prior_loss_per_fold.png")

        if any(r.get("ae_pretrain_loss") or any("train_recon" in x for x in r["history"]) for r in prior.values()):
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
            for f, r in sorted(prior.items()):
                if r.get("ae_pretrain_loss"):
                    ax[0].plot(r["ae_pretrain_loss"], label=f"fold {f}")
                h = [x for x in r["history"] if "train_recon" in x]
                if h:
                    ax[1].plot([x["epoch"] for x in h], [x["train_recon"] for x in h], label=f"fold {f}")
            ax[0].set_title("CNN-AE pre-training: reconstruction MSE")
            ax[0].set_xlabel("step")
            ax[1].set_title("Joint fine-tuning: reconstruction MSE per epoch")
            ax[1].set_xlabel("epoch")
            for a in ax:
                a.set_yscale("log")
                a.grid(alpha=.3)
                a.legend()
            fig.suptitle(title)
            fig.tight_layout()
            fig.savefig(pl / "ae_loss.png", dpi=150)
            plt.close(fig)
            made.append("ae_loss.png")

    # ---------------- link network
    link = {f: r for f, r in _load_folds(out, "link").items() if r.get("history")}
    if link:
        _write_csv(out / "history_link.csv", [dict(fold=f, **h) for f, r in sorted(link.items()) for h in r["history"]])
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for f, r in sorted(link.items()):
            h = r["history"]
            ep = [x["epoch"] for x in h]
            line, = ax[0].plot(ep, [x["train_nll"] for x in h], label=f"fold {f}")
            ax[1].plot(ep, [x["val_link_mae"] for x in h], color=line.get_color(), label=f"fold {f} (raw {r['val_link_mae_raw']:.3f})")
        ax[0].set_title("Link network: training Gaussian NLL")
        ax[1].set_title("Link network: validation link MAE (m); raw = before correction")
        for a in ax:
            a.set_xlabel("epoch")
            a.grid(alpha=.3)
            a.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(pl / "link_loss.png", dpi=150)
        plt.close(fig)
        made.append("link_loss.png")

    # ---------------- validation / test results
    rp = out / "results.json"
    if rp.exists():
        res = json.loads(rp.read_text(encoding="utf-8"))
        v, r = res["validation"], res["racks2"]
        n = len(v["J"])
        folds = res.get("folds", list(range(n)))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
        xs = list(range(n))
        for ax, k in zip(axes, ("S", "D", "O")):
            ax.bar([x - 0.2 for x in xs], v["prior_P1_mae"][k], 0.4, label="prior only")
            ax.bar([x + 0.2 for x in xs], v["LAGO_mae"][k], 0.4, label="full pipeline (blocks 1-4)")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"fold {f}" for f in folds])
            ax.set_title(f"view {k}")
            ax.grid(alpha=.3, axis="y")
        axes[0].set_ylabel("MAE 3D (m)")
        axes[0].legend()
        fig.suptitle(f"{title}: RACKS validation, J = {sum(v['J']) / n:.3f} m")
        fig.tight_layout()
        fig.savefig(pl / "validation_mae.png", dpi=150)
        plt.close(fig)
        made.append("validation_mae.png")

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1.3]})
        m = len(r["LAGO_per_model"])
        xs = list(range(m))
        ax[0].bar([x - 0.2 for x in xs], r["prior_P1_mae_per_model"], 0.4, label="prior only")
        ax[0].bar([x + 0.2 for x in xs], [q["mae"] for q in r["LAGO_per_model"]], 0.4, label="full pipeline")
        ax[0].axhline(r["tdoa_mae"], color="k", ls="--", label=f"classic TDoA {r['tdoa_mae']:.3f}")
        ax[0].set_xticks(xs)
        ax[0].set_xticklabels([f"model {f}" for f in folds[:m]])
        ax[0].set_ylabel("MAE 3D (m)")
        ax[0].set_title("RACKS2: MAE per model")
        ax[0].legend()
        names = list(r["LAGO_groups_mean"])
        ax[1].bar(range(len(names)), [r["LAGO_groups_mean"][q] for q in names])
        ax[1].set_xticks(range(len(names)))
        ax[1].set_xticklabels([f"{q}\n(n={r['group_sizes'][q]})" for q in names], fontsize=8)
        ax[1].set_title("RACKS2: MAE by group (mean of models)")
        for a in ax:
            a.grid(alpha=.3, axis="y")
        fig.suptitle(f"{title}: RACKS2 test, LAGO {r['LAGO_mae_mean']:.3f} m")
        fig.tight_layout()
        fig.savefig(pl / "racks2_mae.png", dpi=150)
        plt.close(fig)
        made.append("racks2_mae.png")
    return [str(pl / m) for m in made]
