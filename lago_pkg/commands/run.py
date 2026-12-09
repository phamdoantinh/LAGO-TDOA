"""RUN: train the two networks per fold, evaluate LAGO on validation (S, D, O) and on RACKS2."""
import json
import time
import traceback

import numpy as np
import torch

from ..config import ENC, LAGO, PRIOR, Q, V, VIEWS
from ..data.cache import links_gpu, setup, to_gpu
from ..data.splits import Split, audit, make_folds
from ..data.views import make_views, view_arrays
from ..evaluation.metrics import error_metrics
from ..evaluation.report import report
from ..fusion.fuser import Fuser
from ..paths import P, log
from ..training.train_link import train_link
from ..training.train_prior import train_prior


def cmd_run(args):
    if args.smoke:
        epochs, folds, link_epochs = 2, [0, 1], 2
    else:
        epochs, folds, link_epochs = PRIOR["epochs"], list(range(PRIOR["folds"])), Q["link_epochs"]
    if args.epochs:
        epochs = args.epochs
    if args.folds:
        folds = [int(x) for x in args.folds.split(",")]
    (P.out / "config.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": V, "smoke": args.smoke, "epochs": epochs,
                                                   "folds": folds, "LAGO": LAGO, "encoder": ENC, "prior": PRIOR, "params": Q}, indent=1), encoding="utf-8")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    meta, D, Ls, anchors, scale, bounds = setup(dev)
    racks, racks2, L, L2 = D["RACKS"], D["RACKS2"], Ls["RACKS"], Ls["RACKS2"]
    c = len(anchors)
    lo, hi = [float(x) for x in bounds[0][:2]], [float(x) for x in bounds[1][:2]]
    log(f"variant {V['name']} ({V['prior_kind']} + {V['cir_encoder']}) | device {dev} | RACKS {len(racks['t'])} | RACKS2 {len(racks2['t'])} | "
        f"epochs {epochs} | folds {folds} | LAGO {LAGO} | out {P.out}")
    t_run = time.time()
    views = make_views(racks, anchors.astype(float), L["apos"].shape[0], bounds)
    ds = to_gpu(racks, views["avail"], views["tdoa"], dev)
    r2 = to_gpu(racks2, racks2["avail"][None], racks2["tdoa"][None], dev)
    te = Split(racks2["t"], np.arange(len(racks2["t"])), PRIOR["window"])
    fold_sets = make_folds(racks["t"])
    gaps, runs = [], []
    for f in folds:
        tr = Split(racks["t"], fold_sets[f][0], PRIOR["window"])
        va = Split(racks["t"], fold_sets[f][1], PRIOR["window"])
        gaps.append(audit(tr, va, racks["t"]))
        audit(tr, Split(racks["t"], fold_sets[f][1], LAGO["K"]), racks["t"])  # solver windows obey the same rules
        runs.append(train_prior(f, int(views["n_train"]), ds, r2, tr, va, te, anchors, scale, dev, epochs, views))
    del ds
    Lg, L2g = links_gpu(L, dev), links_gpu(L2, dev)
    links, link_info, zbars = {}, [], {}
    for f in folds:
        links[f], info = train_link(f, L, Lg, L2g, racks, fold_sets[f][0], fold_sets[f][1], c, dev, link_epochs)
        link_info.append(info)
        zbars[f] = float(racks["gt"][fold_sets[f][0], 2].mean())  # tag height: training packets of the fold
    del Lg, L2g
    # ---- validation: the prior of each fold predicted the views S, D, O of its own (unseen) fold
    val = {k: [] for k in VIEWS}
    prior_val = {k: [] for k in VIEWS}
    cal_corr, preds_val = [], {}
    for f in folds:
        g = fold_sets[f][1]
        with np.load(P.out / f"P1_f{f}.npz") as z:
            pri = {k: z[f"val_{k}"] for k in VIEWS}
        offs = {}
        for view in VIEWS:
            rho, av = view_arrays(view, f, g, L, views, c)
            fu = Fuser(racks["t"], g, rho, av, links[f]["bhat_val"][:, :c], links[f]["sig_val"][:, :c], pri[view], L["apos"][:c], zbars[f], lo, hi, dev)
            p, off, cnt, _ = fu.run()
            offs[view] = (off, cnt)
            preds_val[f"f{f}_{view}"] = p.astype(np.float32)
            val[view].append(float(np.linalg.norm(p - racks["gt"][g], axis=1).mean()))
            prior_val[view].append(float(np.linalg.norm(pri[view] - racks["gt"][g], axis=1).mean()))
        (oO, nO), (oD, _) = offs["O"], offs["D"]
        m = nO >= 50
        inj = views["off_fold"][f][:c][m]
        cal_corr.append(float(np.corrcoef(oO[m] - oD[m], inj - inj.mean())[0, 1]))
    J = np.mean([val[k] for k in VIEWS], 0).tolist()
    log(f"validation LAGO: J {np.mean(J):.4f} | S {np.mean(val['S']):.4f} D {np.mean(val['D']):.4f} O {np.mean(val['O']):.4f}")
    # ---- RACKS2: one model per fold, ensemble
    gt2 = racks2["gt"]
    preds, offsets = [], []
    for f in folds:
        with np.load(P.out / f"P1_f{f}.npz") as z:
            mu2 = z["r2_pred"]
        fu = Fuser(racks2["t"], np.arange(len(gt2)), L2["rho"][:, :c].astype(np.float64), L2["avail"][:, :c], links[f]["bhat_r2"][:, :c],
                   links[f]["sig_r2"][:, :c], mu2, L2["apos"][:c], zbars[f], lo, hi, dev)
        p, off, cnt, _ = fu.run()
        preds.append(p)
        offsets.append({"anchors": [str(a) for a in L2["anchors"][:c]], "offset_m": off.tolist(), "samples": cnt.tolist()})
    n_anc = racks2["avail"].sum(1)
    groups = {"3 anchors": n_anc == 3, "4-5 anchors": (n_anc >= 4) & (n_anc <= 5), ">=6 anchors": n_anc >= 6,
              "west x < -15": gt2[:, 0] < -15.0, "middle": (gt2[:, 0] >= -15.0) & (gt2[:, 0] < -8.0), "east x > -8": gt2[:, 0] >= -8.0}
    per = [error_metrics(p, gt2) for p in preds]
    ens = np.mean(preds, 0)
    prior_r2 = []
    for f in folds:
        with np.load(P.out / f"P1_f{f}.npz") as z:
            prior_r2.append(float(np.linalg.norm(z["r2_pred"] - gt2, axis=1).mean()))
    res = {"variant": V["name"], "folds": folds,
           "validation": {"LAGO_mae": val, "J": J, "prior_P1_mae": prior_val, "calibration_check_corr": cal_corr, "min_gap_s": min(gaps)},
           "racks2": {"tdoa_mae": float(np.linalg.norm(racks2["tdoa"] - gt2, axis=1).mean()),
                      "prior_P1_mae_per_model": prior_r2,
                      "LAGO_mae_mean": float(np.mean([m["mae"] for m in per])), "LAGO_mae_std": float(np.std([m["mae"] for m in per], ddof=1)) if len(per) > 1 else None,
                      "LAGO_per_model": per, "LAGO_ensemble": error_metrics(ens, gt2),
                      "LAGO_groups_mean": {q: float(np.mean([np.linalg.norm(p[m] - gt2[m], axis=1).mean() for p in preds])) for q, m in groups.items()},
                      "group_sizes": {q: int(m.sum()) for q, m in groups.items()}, "calibrated_offsets": offsets},
           "link": link_info, "prior_runs": [{k: r[k] for k in ("fold", "best_epoch", "best_val_mse", "seconds")} for r in runs]}
    (P.out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(P.out / "predictions.npz", racks2=np.array(preds, np.float32), **preds_val)
    report(res, folds)
    log(f"RACKS2 LAGO: MAE {res['racks2']['LAGO_mae_mean']:.4f} ± {res['racks2']['LAGO_mae_std'] or 0:.4f}, ensemble {res['racks2']['LAGO_ensemble']['mae']:.4f}")
    try:
        from ..evaluation.plots import plot_variant
        made = plot_variant(P.out, title=V["name"])
        log(f"plots: {len(made)} files -> {P.out / 'plots'}")
    except Exception:                                                  # the run itself is done; never lose it over a plot
        log("WARNING: plotting failed (run `python lago.py plot` after fixing):\n" + traceback.format_exc())
    (P.out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    log(f"done in {(time.time() - t_run) / 3600:.2f} h -> {P.out / 'REPORT.md'}")
