"""Prior pipeline of the plain LAGO variant: causal temporal transformer over a window of 16 packets."""
import numpy as np
import torch

from ..config import PRIOR


def run_targets(model, ds, sp, T, v_t, dev):
    """Encode every packet the windows of targets T need (once per packet and data variant) and predict delta p."""
    Wl = sp.W[T]
    valid = Wl >= 0
    Wc = np.where(valid, Wl, 0)
    keys = np.where(valid, sp.gidx[Wc] * ds["Vp"] + v_t[:, None], -1)
    uniq, inv = np.unique(keys[valid], return_inverse=True)
    Wu = np.full(Wl.shape, -1, np.int64)
    Wu[valid] = inv
    pkt = torch.from_numpy(uniq // ds["Vp"]).to(dev)
    var = torch.from_numpy(uniq % ds["Vp"]).to(dev)
    av = ds["avail_var"][var, pkt]
    cir = ds["cir"][pkt].float() * av.unsqueeze(-1)  # a dropped or absent anchor gives an all-zero CIR
    tdm = ds["tdoa_var"][var, pkt]
    age = np.where(valid, sp.t[T][:, None] - sp.t[Wc], 0.0).astype(np.float32)
    return model(model.encode(cir), torch.from_numpy(Wu).to(dev), tdm, torch.from_numpy(age).to(dev))


def make_chunks(seg, rng):
    """Cut every segment into runs of 24 consecutive targets, with a random first cut, so each target appears once per epoch."""
    S = PRIOR["chunk"]
    edges = np.flatnonzero(np.r_[True, np.diff(seg) != 0, True])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        cut = np.r_[a, np.arange(a + rng.integers(1, S + 1), b, S), b]
        out += list(zip(cut[:-1], cut[1:]))
    return out


def batch(model, ds, sp, chunks, v_c, dev):
    """One training step: predicted and true delta p of all targets of the chunks (chunk = (a, b), one data variant each)."""
    T = np.concatenate([np.arange(a, b) for a, b in chunks])
    v_t = np.repeat(v_c, [b - a for a, b in chunks])
    pred = run_targets(model, ds, sp, T, v_t, dev)
    g = torch.from_numpy(sp.gidx[T]).to(dev)
    tgt = ds["gt"][g] - ds["tdoa_var"][torch.from_numpy(v_t).to(dev), g]
    return pred, tgt


@torch.no_grad()
def predict_view(model, ds, sp, v, dev, mode=None):
    """`mode` is ignored (only the SIA variants have two inference modes)."""
    model.eval()
    out = []
    for s in range(0, len(sp.gidx), PRIOR["eval_batch"]):
        T = np.arange(s, min(len(sp.gidx), s + PRIOR["eval_batch"]))
        out.append(run_targets(model, ds, sp, T, np.full(len(T), v, np.int64), dev))
    return torch.cat(out).cpu().numpy()
