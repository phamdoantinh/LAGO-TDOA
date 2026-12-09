"""doc 4.1 d): MSE on delta p, Adam 1e-3 with 5 % warm-up then linear decay, 16 chunks per step, each chunk on a random
data variant out of `pool` (P1: 17); the epoch with the lowest validation MSE is kept.
History (train loss, validation MSE per epoch, AE losses) is stored in P1_f{fold}.json for the plots."""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ENC, PRIOR, V
from ..models.prior import PriorNet
from ..paths import P, log
from .pipeline import impl


def pretrain_ae(model, ds, tr, dev):
    """Step 1 of the paper: train the CIR autoencoder alone with the reconstruction loss (before the prior is trained).
    Returns the reconstruction MSE of every step."""
    if ENC["ae_pre_steps"] <= 0:
        return []
    opt = torch.optim.Adam(model.ae.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    model.train()
    losses = []
    for step in range(ENC["ae_pre_steps"]):
        pkt = torch.from_numpy(rng.choice(tr.gidx, ENC["ae_pre_batch"])).to(dev)
        var = torch.zeros_like(pkt)
        cir = ds["cir"][pkt].float() * ds["avail_var"][var, pkt].unsqueeze(-1)
        m = cir.abs().sum(-1) > 0
        loss = F.mse_loss(model.ae.decode(model.ae.encode(cir[m])), cir[m])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0 or step == ENC["ae_pre_steps"] - 1:
            log(f"AE pre-train step {step} recon MSE {losses[-1]:.5f}")
    return losses


def train_prior(fold, pool, ds, r2, tr, va, te, anchors, scale, dev, epochs, views, seed=None):
    path = P.out / f"P1_f{fold}"
    if path.with_suffix(".json").exists():
        log(f"skip prior fold {fold} (done)")
        return json.loads(path.with_suffix(".json").read_text())
    seed = fold if seed is None else seed
    pipe = impl()
    sia = V["prior_kind"] == "sia"
    ae_pre = V["cir_encoder"] == "cnn_ae"
    ae_joint = ae_pre and ENC["ae_weight"] > 0
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dt0 = 0.1
    if sia:
        dt0 = float(np.median(np.diff(tr.t)[np.diff(tr.seg) == 0]))
        log(f"prior fold {fold}: median packet gap {dt0 * 1000:.1f} ms -> tau_h init {PRIOR['tau_h_pk'] * dt0:.2f} s, tau_c init {PRIOR['tau_c_pk'] * dt0:.2f} s")
    model = PriorNet(anchors, scale, dt0).to(dev)
    ae_pretrain = pretrain_ae(model, ds, tr, dev) if ae_pre else []
    opt = torch.optim.Adam(model.parameters(), lr=PRIOR["lr"])
    steps = math.ceil((len(tr.gidx) / PRIOR["chunk"] + len(np.unique(tr.seg))) / PRIOR["chunks_per_step"])
    total = epochs * steps
    warm = max(1, int(PRIOR["warmup"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    va_delta = ds["gt_np"][va.gidx] - ds["tdoa_np"][va.gidx]
    alt = ("window" if PRIOR["infer"] == "stream" else "stream") if sia else None
    best, best_epoch, best_state, history, start = float("inf"), -1, None, [], time.time()
    for epoch in range(epochs):
        model.train()
        chunks = pipe.make_chunks(tr.seg, rng)
        rng.shuffle(chunks)
        run_loss, run_rec, run_n, n_steps = 0.0, 0.0, 0, 0
        for s in range(0, len(chunks), PRIOR["chunks_per_step"]):
            cs = chunks[s:s + PRIOR["chunks_per_step"]]
            pred, tgt = pipe.batch(model, ds, tr, cs, rng.integers(0, pool, len(cs)), dev)
            loss = F.mse_loss(pred, tgt)
            mse = float(loss.detach())
            if ae_joint:
                rec = model.pop_recon()                                 # joint fine-tuning: L = L_pos + w * L_recon
                loss = loss + ENC["ae_weight"] * rec
                run_rec += float(rec.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), PRIOR["grad_clip"])
            opt.step()
            sched.step()
            run_loss += mse * len(pred)
            run_n += len(pred)
            n_steps += 1
        val_mse = float(np.mean((pipe.predict_view(model, ds, va, 0, dev) - va_delta) ** 2))
        history.append({"epoch": epoch, "train_loss": run_loss / run_n, "val_mse": val_mse})
        if ae_joint:
            history[-1]["train_recon"] = run_rec / max(1, n_steps)
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 25 == 0 or epoch == epochs - 1:
            if sia:
                alt_mse = float(np.mean((pipe.predict_view(model, ds, va, 0, dev, alt) - va_delta) ** 2))
                history[-1]["val_mse_" + alt] = alt_mse
                log(f"prior fold {fold} epoch {epoch} train {history[-1]['train_loss']:.4f} val[{PRIOR['infer']}] {val_mse:.4f} val[{alt}] {alt_mse:.4f} best {best:.4f}@{best_epoch}")
            else:
                log(f"prior fold {fold} epoch {epoch} train {history[-1]['train_loss']:.4f} val {val_mse:.4f} best {best:.4f}@{best_epoch}")
    model.load_state_dict(best_state)
    out = {"val_gidx": va.gidx}
    for view, v in (("S", 0), ("D", int(views["vD"])), ("O", int(views["vO"]))):
        out[f"val_{view}"] = (views["tdoa"][v][va.gidx] + pipe.predict_view(model, ds, va, v, dev)).astype(np.float32)
    if sia:
        for mode in ("stream", "window"):                                      # both modes on the test set, to compare
            out[f"r2_{mode}"] = (r2["tdoa_np"][te.gidx] + pipe.predict_view(model, r2, te, 0, dev, mode)).astype(np.float32)
        out["r2_pred"] = out[f"r2_{PRIOR['infer']}"]
    else:
        out["r2_pred"] = (r2["tdoa_np"][te.gidx] + pipe.predict_view(model, r2, te, 0, dev)).astype(np.float32)
    np.savez_compressed(path.with_suffix(".npz"), **out)
    torch.save(best_state, path.with_suffix(".pt"))
    res = {"fold": fold, "seed": seed, "variant": V["name"], "train_variants": pool, "n_train": int(len(tr.gidx)), "n_val": int(len(va.gidx)),
           "best_epoch": best_epoch, "best_val_mse": best, "infer": PRIOR["infer"] if sia else None, "seconds": time.time() - start,
           "params": int(sum(p.numel() for p in model.parameters())), "history": history, "ae_pretrain_loss": ae_pretrain}
    path.with_suffix(".json").write_text(json.dumps(res), encoding="utf-8")
    log(f"prior fold {fold}: best epoch {best_epoch}, val MSE {best:.4f}, {res['seconds'] / 60:.1f} min")
    return res
