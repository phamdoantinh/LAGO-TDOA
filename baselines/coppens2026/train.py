"""Training routines for Coppens et al. (2026) Config 9: standalone 30s-block validation and 5-fold / augmented."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from lago_pkg.evaluation.metrics import error_metrics
from .model import BEST, TDoACorrector


def blocked_validation(t, fraction=0.15, seed=0, block_s=30.0):
    """Select contiguous 30 s blocks for validation as in the paper reproduction."""
    blocks = np.floor((t - t.min()) / block_s).astype(int)
    unique = np.unique(blocks)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(unique, max(1, int(round(fraction * len(unique)))), replace=False)
    return np.isin(blocks, chosen)


def _to_device(data, scale, device):
    return {
        "cir": torch.from_numpy(data["cir"]).to(device),
        "tdoa": torch.from_numpy((data["tdoa"] / scale).astype(np.float32)).to(device),
        "avail": torch.from_numpy(data["avail"]).to(device),
        "delta": torch.from_numpy((data["gt"] - data["tdoa"]).astype(np.float32)).to(device),
    }


@torch.no_grad()
def _predict(model, tensors, bs=1024):
    model.eval()
    outs = []
    for s in range(0, len(tensors["cir"]), bs):
        sl = slice(s, s + bs)
        x = tensors["cir"][sl].float() * tensors["avail"][sl].unsqueeze(-1)
        outs.append(model(x, tensors["tdoa"][sl], tensors["avail"][sl]))
    return torch.cat(outs).cpu().numpy()


def practical_metrics(model, tensors, weight_path):
    """Measure disk size, single-packet latency, and peak GPU memory during inference."""
    torch.save(model.state_dict(), weight_path)
    out = {"model_size_mb": weight_path.stat().st_size / 1e6}
    device = tensors["cir"].device
    cir0 = tensors["cir"][:1].float() * tensors["avail"][:1].unsqueeze(-1)
    td0 = tensors["tdoa"][:1]
    av0 = tensors["avail"][:1]
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            model(cir0, td0, av0)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for _ in range(200):
            model(cir0, td0, av0)
        if device.type == "cuda":
            torch.cuda.synchronize()
            out["peak_inference_memory_mb"] = (torch.cuda.max_memory_allocated() - base) / 1e6
    out["inference_ms"] = (time.perf_counter() - start) / 200 * 1e3
    return out


def train_standalone(cache_dir, out_dir, seeds=(0, 1, 2, 3, 4), epochs=350, smoke=False, batch_size=64, lr=1e-3):
    """Train standalone Config 9 on cache/RACKS.npz (30 s blocked validation) and evaluate on RACKS2.npz."""
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_npz = out_dir / "config9_racks2.npz"
    summary_path = out_dir / "summary.json"
    if ref_npz.exists() and summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    with np.load(cache_dir / "RACKS.npz") as f:
        racks = {k: f[k] for k in f.files}
    with np.load(cache_dir / "RACKS2.npz") as f:
        racks2 = {k: f[k] for k in f.files}

    anchors = np.array(meta["anchor_positions"], np.float32)
    scale = np.abs(anchors).max(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if smoke:
        racks = {k: v[:512] for k, v in racks.items()}
        racks2 = {k: v[:256] for k, v in racks2.items()}
        epochs = min(epochs, 2)
        seeds = list(seeds)[:2]

    te = _to_device(racks2, scale, dev)
    corrected_all = []
    per_seed = []

    for seed in seeds:
        res_path = out_dir / f"c9_s{seed}.json"
        pred_path = out_dir / f"c9_s{seed}_pred.npz"
        if res_path.exists() and pred_path.exists():
            per_seed.append(json.loads(res_path.read_text(encoding="utf-8")))
            with np.load(pred_path) as z:
                corrected_all.append(z["corrected"])
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        val_mask = blocked_validation(racks["t"], fraction=0.15, seed=seed)
        tr = _to_device({k: v[~val_mask] for k, v in racks.items()}, scale, dev)
        va = _to_device({k: v[val_mask] for k, v in racks.items()}, scale, dev)
        model = TDoACorrector(BEST, torch.from_numpy(anchors / scale).to(dev), len(anchors), scale).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        n_train = len(tr["cir"])
        spe = math.ceil(n_train / batch_size)
        total = epochs * spe
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
        )
        loss_fn = nn.MSELoss()
        va_delta = va["delta"].cpu().numpy()
        best, best_epoch, best_state, history, start = float("inf"), -1, None, [], time.time()

        for epoch in range(epochs):
            model.train()
            order = torch.randperm(n_train, device=dev)
            running = torch.zeros((), device=dev)
            for s in range(spe):
                idx = order[s * batch_size:(s + 1) * batch_size]
                x = tr["cir"][idx].float() * tr["avail"][idx].unsqueeze(-1)
                loss = loss_fn(model(x, tr["tdoa"][idx], tr["avail"][idx]), tr["delta"][idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                running += loss.detach() * len(idx)
            vl = float(np.mean((_predict(model, va) - va_delta) ** 2))
            history.append({"epoch": epoch, "train_loss": float(running) / n_train, "val_mse": vl})
            if vl < best:
                best, best_epoch = vl, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        corrected = (racks2["tdoa"] + _predict(model, te)).astype(np.float32)
        keep = racks2["gt"][:, 0] > -15.0
        res = {
            "seed": seed, "n_train": n_train, "n_val": int(val_mask.sum()), "n_test": int(len(racks2["t"])),
            "epochs": epochs, "best_epoch": best_epoch, "best_val_mse": best, "train_seconds": time.time() - start,
            "params": int(sum(p.numel() for p in model.parameters())),
            "model": error_metrics(corrected, racks2["gt"]),
            "tdoa": error_metrics(racks2["tdoa"], racks2["gt"]),
            "model_excl_x_lt_-15": error_metrics(corrected[keep], racks2["gt"][keep]),
        }
        res.update(practical_metrics(model, te, out_dir / f"c9_s{seed}.pt"))
        np.savez_compressed(pred_path, corrected=corrected, tdoa=racks2["tdoa"], gt=racks2["gt"], t=racks2["t"])
        res_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        per_seed.append(res)
        corrected_all.append(corrected)
        print(f"[coppens2026] seed {seed}: RACKS2 MAE {res['model']['mae']:.4f} m (best epoch {best_epoch})", flush=True)

    np.savez_compressed(
        ref_npz,
        corrected=np.array(corrected_all, np.float32),
        tdoa=racks2["tdoa"].astype(np.float32),
        gt=racks2["gt"].astype(np.float32),
        t=racks2["t"],
    )
    maes = [r["model"]["mae"] for r in per_seed]
    summary = {
        "seeds": list(seeds),
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
        "per_seed": per_seed,
    }
    summary_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def train_fold(ctx, f, out_dir, pool=1, epochs=350, sched_epochs=None, stop_after=None, save=True):
    """Train Config 9 on fold f of LAGO's 5-fold split, optionally drawing from `pool` data variants (1, 9, 17)."""
    sched_epochs = sched_epochs or epochs
    run_epochs = stop_after or sched_epochs
    out_dir = Path(out_dir) if out_dir is not None else None
    path = out_dir / f"c9_f{f}" if save else None
    if save and path.with_suffix(".json").exists():
        ctx.log(f"skip Config 9 pool {pool} fold {f} (done)")
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    dev, scale = ctx.dev, ctx.scale
    torch.manual_seed(f)
    np.random.seed(f)
    tr_idx, va_idx = ctx.fold_sets[f]
    cir = torch.from_numpy(ctx.racks["cir"]).to(dev)

    def tens(idx, v):
        av = torch.from_numpy(ctx.views["avail"][v][idx]).to(dev)
        td = ctx.views["tdoa"][v][idx].astype(np.float32)
        return {
            "cir": cir[torch.from_numpy(idx).to(dev)],
            "mask": av,
            "tdoa": torch.from_numpy(td / scale).to(dev),
            "delta": torch.from_numpy(ctx.racks["gt"][idx].astype(np.float32) - td).to(dev),
            "tdoa_m": td,
        }

    def predict(model, T, bs=1024):
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(T["cir"]), bs):
                sl = slice(s, s + bs)
                outs.append(model(T["cir"][sl].float() * T["mask"][sl].unsqueeze(-1), T["tdoa"][sl]))
        return torch.cat(outs).cpu().numpy()

    tr, va = tens(tr_idx, 0), tens(va_idx, 0)
    av_all = torch.from_numpy(ctx.views["avail"][:pool][:, tr_idx]).to(dev)
    td_np = ctx.views["tdoa"][:pool][:, tr_idx].astype(np.float32)
    td_all = torch.from_numpy(td_np / scale).to(dev)
    dl_all = torch.from_numpy(ctx.racks["gt"][tr_idx].astype(np.float32)[None] - td_np).to(dev)
    assert torch.equal(av_all[0], tr["mask"]) and torch.equal(td_all[0], tr["tdoa"]) and torch.equal(dl_all[0], tr["delta"])

    gen = torch.Generator(device=dev)
    gen.manual_seed(10_000 + f)
    model = TDoACorrector({}, torch.from_numpy(ctx.anchors / scale).to(dev), ctx.c, scale).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n_train, bs = len(tr_idx), 64
    spe = math.ceil(n_train / bs)
    total = sched_epochs * spe
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
    )
    loss_fn = nn.MSELoss()
    best, best_epoch, best_state, hist, start = float("inf"), -1, None, [], time.time()
    va_delta = va["delta"].cpu().numpy()

    for epoch in range(run_epochs):
        model.train()
        order = torch.randperm(n_train, device=dev)
        vsel = torch.randint(0, pool, (n_train,), device=dev, generator=gen)
        run = torch.zeros((), device=dev)
        for s in range(spe):
            idx = order[s * bs:(s + 1) * bs]
            vi = vsel[idx]
            x = tr["cir"][idx].float() * av_all[vi, idx].unsqueeze(-1)
            loss = loss_fn(model(x, td_all[vi, idx]), dl_all[vi, idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.detach() * len(idx)
        vl = float(np.mean((predict(model, va) - va_delta) ** 2))
        hist.append({"epoch": epoch, "train_loss": float(run) / n_train, "val_mse": vl})
        if vl < best:
            best, best_epoch = vl, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 50 == 0 or epoch == run_epochs - 1:
            ctx.log(f"Config 9 pool {pool} fold {f} epoch {epoch} train {hist[-1]['train_loss']:.4f} val {vl:.4f} best {best:.4f}@{best_epoch}")

    info = {
        "fold": f, "seed": f, "pool": pool, "best_epoch": best_epoch, "best_val_mse": best,
        "seconds": time.time() - start, "params": int(sum(p.numel() for p in model.parameters())), "history": hist,
    }
    if save:
        model.load_state_dict(best_state)
        out = {"val_gidx": va_idx}
        for v, vi in (("S", 0), ("D", int(ctx.views["vD"])), ("O", int(ctx.views["vO"]))):
            T = tens(va_idx, vi)
            out[f"val_{v}"] = (T["tdoa_m"] + predict(model, T)).astype(np.float32)
        av2 = torch.from_numpy(ctx.racks2["avail"]).to(dev)
        td2 = ctx.racks2["tdoa"].astype(np.float32)
        T2 = {"cir": torch.from_numpy(ctx.racks2["cir"]).to(dev), "mask": av2, "tdoa": torch.from_numpy(td2 / scale).to(dev)}
        out["r2_pred"] = (td2 + predict(model, T2)).astype(np.float32)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), **out)
        torch.save(best_state, path.with_suffix(".pt"))
        path.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
        ctx.log(f"Config 9 pool {pool} fold {f}: best epoch {best_epoch}, val MSE {best:.4f}, {info['seconds'] / 60:.1f} min")

    del cir, av_all, td_all, dl_all
    torch.cuda.empty_cache()
    return info


def main():
    ap = argparse.ArgumentParser(description="Standalone Coppens et al. (2026) Config 9 training")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="exp_runs/baselines/coppens2026/standalone")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out + ("_smoke" if args.smoke else ""))
    train_standalone(args.cache, out, seeds=args.seeds, epochs=args.epochs, smoke=args.smoke)


if __name__ == "__main__":
    main()
