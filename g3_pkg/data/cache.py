"""Prepared tensors (doc 2.8) and per-link features (doc 2.6)."""
import json

import numpy as np
import torch

from ..config import SETS
from ..paths import P


def load_cache():
    meta = json.loads((P.cache / "meta.json").read_text(encoding="utf-8"))
    get = lambda p: {k: v for k, v in np.load(p).items()}  # noqa: E731
    return meta, {s: get(P.cache / f"{s}.npz") for s in SETS}, {s: get(P.cache / f"links_{s}.npz") for s in SETS}


def to_gpu(d, avail_var, tdoa_var, dev):
    return {"cir": torch.from_numpy(d["cir"]).to(dev), "avail_var": torch.from_numpy(avail_var).to(dev),
            "tdoa_var": torch.from_numpy(tdoa_var.astype(np.float32)).to(dev),
            "gt": torch.from_numpy(d["gt"].astype(np.float32)).to(dev), "Vp": int(avail_var.shape[0]),
            "t": d["t"], "gt_np": d["gt"], "tdoa_np": d["tdoa"], "avail_np": d["avail"]}


def link_feats(L):
    """doc 2.6: 7 one-hot sync states (M, 1..5 missed sync frames, X) + 3 scaled powers; unreadable powers -> -90 / -95 dBm."""
    oh = np.stack([L["state"] == k for k in range(7)], -1).astype(np.float32)
    rx = np.where(L["avail"] & (L["rxp"] > -200), L["rxp"], -90.0)
    fp = np.where(L["avail"] & (L["fpp"] > -200), L["fpp"], -95.0)
    sc = np.stack([(np.clip(rx, -110, -70) + 90) / 10, (np.clip(fp, -125, -75) + 95) / 10, np.clip(rx - fp, -5, 30) / 10], -1)
    return np.concatenate([oh, sc], -1).astype(np.float32)


def links_gpu(L, dev):
    return {"cir": torch.from_numpy(L["cir"]).to(dev), "sc": torch.from_numpy(link_feats(L)).to(dev), "avail": torch.from_numpy(L["avail"]).to(dev)}


def setup(dev):
    meta, D, Ls = load_cache()
    anchors = np.array(meta["anchor_positions"], np.float32)
    scale = np.abs(anchors).max(0)
    bounds = (np.array(meta["bounds"][0]), np.array(meta["bounds"][1]))
    return meta, D, Ls, anchors, scale, bounds
