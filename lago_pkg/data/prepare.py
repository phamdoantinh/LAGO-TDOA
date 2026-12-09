"""PREPARE: raw rows -> packets (doc 2.1-2.7). Writes cache/ (shared by all variants)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (C, CIR_LEN, MASTERS, MAX_SYNC_LAG, MIN_ANCHORS, MIN_ROWS_ANCHOR, SETS, TICK, TS_WRAP)
from ..paths import P, log
from .raw import decode_cir, group_packets, load_valid, read_anchors
from .tdoa import master_check, solve_many


def prepare_set(name, df, folder, anchors, anchor_set, bounds):
    """doc 2.2-2.7 for one recording: packet tensors on the 15 common anchors (+ classic TDoA, labels) and per-link
    tensors (sync state, powers, the extra anchors). Returns (data, links, master)."""
    master = MASTERS[name]
    check = master_check(df[df.anchor.isin(anchors.index)], anchors, sorted(set(df.anchor) | {master}), bounds)
    best = min(check, key=check.get)
    if best != master:
        log(f"WARNING {name}: master {best} fits better than logged {master}; using {best}")
        master = best
    mpos = anchors.loc[master].values
    # ---- packet tensors on the common anchors
    dc = df[df.anchor.isin(anchor_set)]
    sizes = dc.groupby("packet").size()
    dc = dc[dc.packet.isin(sizes[sizes >= MIN_ANCHORS].index)].sort_values(["packet", "ts"]).reset_index(drop=True)
    idx = {a: k for k, a in enumerate(anchor_set)}
    apos = anchors.loc[anchor_set].values
    packets = dc.groupby("packet", sort=True).indices
    keys = list(packets)
    n, A = len(keys), len(anchor_set)
    cir = decode_cir(dc["cir"].astype(str).tolist(), dc["fp_index"].values, dc["cir_offset"].values)
    out_cir = np.zeros((n, A, CIR_LEN), np.float16)
    avail = np.zeros((n, A), bool)
    dt_m = np.zeros((n, A), np.float32)
    t_packet = np.zeros(n)
    items = []
    a_index, ts = dc["anchor"].map(idx).values, dc["ts"].values
    for row, key in enumerate(keys):
        rows = packets[key]
        k = a_index[rows]
        rel = ((ts[rows] - ts[rows][0] + TS_WRAP // 2) % TS_WRAP - TS_WRAP // 2) * TICK
        r = C * rel + np.linalg.norm(apos[k] - mpos, axis=1)        # doc 2.3: rho_i = c * dts_i + |a_i - a_master|
        out_cir[row, k] = cir[rows]
        avail[row, k] = True
        dt_m[row, k] = r - r.min()
        t_packet[row] = dc["Logtime"].values[rows].min()
        items.append((r, apos[k]))
    log(f"{name}: {n} packets with >= {MIN_ANCHORS} anchors; solving classic TDoA")
    solved = solve_many(items, bounds)
    tdoa = np.array([s[0] for s in solved], np.float32)
    gt = pd.read_csv(folder / "gt.csv").dropna().sort_values("Logtime")
    gt_t = gt["Logtime"].values
    pos = np.searchsorted(gt_t, t_packet)
    gap = np.minimum(np.abs(gt_t[np.clip(pos, 0, len(gt_t) - 1)] - t_packet), np.abs(gt_t[np.clip(pos - 1, 0, len(gt_t) - 1)] - t_packet))
    keep = gap <= 0.05                                                 # doc 2.2: packets with ground truth within 50 ms
    truth = np.stack([np.interp(t_packet, gt_t, gt[c].values) for c in "xyz"], 1).astype(np.float32)
    data = {"cir": out_cir[keep], "avail": avail[keep], "dt_m": dt_m[keep], "tdoa": tdoa[keep], "gt": truth[keep], "t": t_packet[keep]}
    # ---- per-link tensors: the same packets, plus sync state, powers and the anchors outside the common set
    extras = sorted(a for a in set(df["anchor"]) if a not in anchor_set and a in anchors.index)
    ext = list(anchor_set) + extras
    dl = df[df["anchor"].isin(ext)].copy()
    lag = (dl["superframe"] - dl["sync"]) % 256
    dl["state"] = np.where(dl["flag"].str.startswith("M"), 0, np.where(dl["flag"].str.startswith("X"), 6, lag)).astype(np.int8)
    tp = dc.groupby("packet")["Logtime"].min()
    row_of_t = {float(t): i for i, t in enumerate(data["t"])}
    assert len(row_of_t) == len(data["t"]), "packet times are not unique"
    tp = tp[tp.isin(data["t"])]
    dl = dl[dl["packet"].isin(tp.index)].sort_values(["packet", "ts"]).reset_index(drop=True)
    eidx = {a: k for k, a in enumerate(ext)}
    epos = anchors.loc[ext].values.astype(np.float64)
    N, Ae, c = len(data["t"]), len(ext), len(anchor_set)
    lcir = decode_cir(dl["cir"].astype(str).tolist(), dl["fp_index"].values, dl["cir_offset"].values)
    L = {"rho": np.zeros((N, Ae), np.float32), "avail": np.zeros((N, Ae), bool), "cir": np.zeros((N, Ae, CIR_LEN), np.float16),
         "state": np.full((N, Ae), -1, np.int8), "rxp": np.zeros((N, Ae), np.float32), "fpp": np.zeros((N, Ae), np.float32)}
    ai, lts, st = dl["anchor"].map(eidx).values, dl["ts"].values, dl["state"].values
    rxp = np.nan_to_num(pd.to_numeric(dl["rx_power"], errors="coerce").values.astype(np.float64), nan=-1e9)
    fpp = np.nan_to_num(pd.to_numeric(dl["fp_power"], errors="coerce").values.astype(np.float64), nan=-1e9)
    tpv = tp.to_dict()
    for key, rows in dl.groupby("packet", sort=True).indices.items():
        i, k = row_of_t[float(tpv[key])], ai[rows]
        rel = ((lts[rows] - lts[rows][0] + TS_WRAP // 2) % TS_WRAP - TS_WRAP // 2) * TICK
        r = C * rel + np.linalg.norm(epos[k] - mpos, axis=1)
        L["rho"][i, k] = r - r[k < c].min()
        L["avail"][i, k] = True
        L["cir"][i, k] = lcir[rows]
        L["state"][i, k] = st[rows]
        L["rxp"][i, k] = np.clip(rxp[rows], -1e4, 1e4)
        L["fpp"][i, k] = np.clip(fpp[rows], -1e4, 1e4)
    assert (L["avail"][:, :c] == data["avail"]).all(), "per-link availability differs from the packet tensors"
    assert np.abs(np.where(data["avail"], L["rho"][:, :c] - data["dt_m"], 0)).max() < 2e-3
    L["anchors"], L["apos"] = np.array(ext), epos
    log(f"{name}: {N} packets kept (ground truth within 50 ms), {int(data['avail'].sum(1).mean() * 100) / 100} anchors/packet, "
        f"{len(extras)} extra anchors {extras}, master {master}, classic TDoA MAE {np.linalg.norm(data['tdoa'] - data['gt'], axis=1).mean():.3f} m")
    return data, L, master


def cmd_prepare(args):
    root = Path(args.raw)
    P.cache.mkdir(parents=True, exist_ok=True)
    anchors = read_anchors(root / "RACKS")
    lo, hi = anchors.min().values - 1.0, anchors.max().values + 1.0
    lo[2] = -0.5
    bounds = (lo, hi)                                                   # all surveyed anchors +- 1 m, z >= -0.5 m
    log(f"reading {SETS}")
    raw = {s: load_valid(root / s) for s in SETS}
    counts = {s: raw[s]["anchor"].value_counts().to_dict() for s in SETS}
    anchor_set = sorted(a for a, n in counts["RACKS"].items() if n >= MIN_ROWS_ANCHOR and a in anchors.index)
    anchor_set = [a for a in anchor_set if counts["RACKS2"].get(a, 0) > 0]  # anchors present in both recordings
    meta = {"data_root": str(root), "anchor_set": anchor_set, "anchor_positions": anchors.loc[anchor_set].values.tolist(),
            "bounds": [lo.tolist(), hi.tolist()], "settings": {"max_sync_lag": MAX_SYNC_LAG, "min_anchors": MIN_ANCHORS}, "datasets": {}}
    for s in SETS:
        data, links, master = prepare_set(s, group_packets(raw.pop(s)), root / s, anchors, anchor_set, bounds)
        order = np.argsort(data["t"], kind="stable")                   # time order (a few RACKS packets are < 1 ms out of order)
        np.savez_compressed(P.cache / f"{s}.npz", **{k: v[order] for k, v in data.items()})
        np.savez_compressed(P.cache / f"links_{s}.npz", **{k: (v[order] if k not in ("anchors", "apos") else v) for k, v in links.items()})
        meta["datasets"][s] = {"packets": int(len(order)), "master_used": master}
    (P.cache / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (P.cache / "views.npz").unlink(missing_ok=True)                    # augmentation views depend on the data: rebuild
    log(f"anchor set ({len(anchor_set)}): {anchor_set}; wrote {P.cache}")
