"""doc 4.2 b) labels from the training packets of the fold only; 4.2 c) Gaussian NLL, AdamW, fixed number of epochs.
History (train NLL and validation link MAE per epoch) is stored in link_f{fold}.json for the plots."""
import json
import math
import time

import numpy as np
import torch

from ..config import Q
from ..models.link import LinkNet, predict_links
from ..paths import P, log


def train_link(fold, L, Lg, L2g, racks, tr_idx, va_idx, c, dev, epochs, seed=None):
    path = P.out / f"link_f{fold}"
    if path.with_suffix(".json").exists():
        with np.load(path.with_suffix(".npz")) as f:
            return {k: f[k] for k in f.files}, json.loads(path.with_suffix(".json").read_text())
    assert np.intersect1d(tr_idx, va_idx).size == 0
    seed = (1000 + fold) if seed is None else seed
    torch.manual_seed(seed)
    start = time.time()
    av, gt = L["avail"][:, :c], racks["gt"].astype(np.float64)
    e = np.where(av, L["rho"][:, :c] - np.linalg.norm(gt[:, None] - L["apos"][None, :c], axis=2), np.nan)  # = c_k + eps
    good = av.sum(1) >= Q["link_min_anchors"]
    trm = np.zeros(len(gt), bool)
    trm[tr_idx] = True
    eps = e - np.nanmedian(e, 1, keepdims=True)
    o_tr = np.zeros(c)  # constant of each anchor (left to block 4): training packets of this fold only
    for i in range(c):
        v = eps[trm & good & av[:, i], i]
        if len(v) >= Q["link_min_count"]:
            o_tr[i] = np.median(v)
    y = e - o_tr
    y = np.clip(y - np.nanmedian(y, 1, keepdims=True), -Q["link_clip"], Q["link_clip"])
    pk, an = np.nonzero(av & (trm & good)[:, None])
    PK, AN, Y = torch.from_numpy(pk).to(dev), torch.from_numpy(an).to(dev), torch.from_numpy(y[pk, an].astype(np.float32)).to(dev)
    vm = av[va_idx] & good[va_idx][:, None]  # reporting only: link error on validation packets with >= 5 anchors
    yv = y[va_idx][vm]
    net = LinkNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), Q["link_lr"], weight_decay=Q["link_wd"])
    bs = Q["link_batch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, Q["link_max_lr"], total_steps=epochs * math.ceil(len(pk) / bs))
    history = []
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(pk), device=dev)
        run, n = 0.0, 0
        for s in range(0, len(perm), bs):
            i = perm[s:s + bs]
            o = net(Lg["cir"][PK[i], AN[i]].float(), Lg["sc"][PK[i], AN[i]])
            ls = o[:, 1].clamp(-6, 2)
            loss = (0.5 * (Y[i] - o[:, 0]) ** 2 * torch.exp(-ls) + 0.5 * ls).mean()   # Gaussian NLL
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss.detach())
            n += 1
        bh_e, _ = predict_links(net, Lg, va_idx)                                   # eval mode, no RNG used
        history.append({"epoch": epoch, "train_nll": run / n, "val_link_mae": float(np.abs(yv - bh_e[:, :c][vm]).mean())})
    bh, sg = predict_links(net, Lg, va_idx)
    bh2, sg2 = predict_links(net, L2g, np.arange(L2g["avail"].shape[0]))
    bv = bh[:, :c][vm]
    info = {"fold": fold, "seed": seed, "n_links_train": int(len(pk)), "seconds": time.time() - start, "label_constant_m": o_tr.tolist(),
            "val_link_mae_raw": float(np.abs(yv).mean()), "val_link_mae_corrected": float(np.abs(yv - bv).mean()),
            "val_sigma_median": float(np.median(sg[:, :c][vm])), "val_corr_abs_resid_sigma": float(np.corrcoef(np.abs(yv - bv), sg[:, :c][vm])[0, 1]),
            "history": history}
    out = {"bhat_val": bh, "sig_val": sg, "bhat_r2": bh2, "sig_r2": sg2}
    np.savez_compressed(path.with_suffix(".npz"), **out)
    torch.save(net.state_dict(), path.with_suffix(".pt"))
    path.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    log(f"link fold {fold}: {len(pk)} links, validation link MAE {info['val_link_mae_raw']:.4f} -> {info['val_link_mae_corrected']:.4f} m, {info['seconds']:.0f} s")
    return out, info
