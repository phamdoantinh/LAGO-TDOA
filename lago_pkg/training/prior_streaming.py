"""Prior pipeline of the SIA variants: recurrence over the packet stream, truncated BPTT with random burn-in.
Inference: PRIOR["infer"] = "stream" (whole segment, state carried) or "window" (last win_infer packets)."""
import numpy as np
import torch

from ..config import PRIOR


def encode_keys(model, ds, pkt, var, bs=1024):
    """CLS of (packet, data variant) pairs. A dropped or absent anchor gives an all-zero CIR."""
    out = []
    for s in range(0, len(pkt), bs):
        p, v = pkt[s:s + bs], var[s:s + bs]
        cir = ds["cir"][p].float() * ds["avail_var"][v, p].unsqueeze(-1)
        out.append(model.encode(cir))
    return torch.cat(out)


def seq_gaps(t_pos):
    """(B,L) times -> (B,L) gaps to the previous step (>= 0; the first step has gap 0)."""
    dt = np.zeros_like(t_pos)
    dt[:, 1:] = np.diff(t_pos, axis=1)
    return np.clip(dt, 0, None).astype(np.float32)


def batch(model, ds, sp, chunks, v_c, dev):
    """Training step input. chunk (s, a, b): positions s..b-1 of one segment; s..a-1 is burn-in (builds the state, then
    the state is detached = truncated BPTT), a..b-1 carries the loss. Returns predicted and true delta p of the loss steps."""
    B, L = len(chunks), max(b - s for s, a, b in chunks)
    pos = np.full((B, L), -1, np.int64)
    for i, (s, a, b) in enumerate(chunks):
        pos[i, :b - s] = np.arange(s, b)
    valid = pos >= 0
    pc = np.where(valid, pos, 0)
    g = sp.gidx[pc]
    keys = np.where(valid, g * ds["Vp"] + v_c[:, None], -1)
    uniq, inv = np.unique(keys[valid], return_inverse=True)
    U = np.zeros(pos.shape, np.int64)
    U[valid] = inv
    pkt = torch.from_numpy(uniq // ds["Vp"]).to(dev)
    var = torch.from_numpy(uniq % ds["Vp"]).to(dev)
    cls_u = encode_keys(model, ds, pkt, var)
    tdm_u = ds["tdoa_var"][var, pkt]
    Ut = torch.from_numpy(U).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    dt = torch.from_numpy(seq_gaps(sp.t[pc])).to(dev)
    a_off = torch.tensor([a - s for s, a, b in chunks], device=dev)
    pred = model(cls_u[Ut], tdm_u[Ut], dt, valid_t, torch.zeros_like(valid_t), detach_at=a_off)
    m = valid_t & (torch.arange(L, device=dev)[None] >= a_off[:, None])
    gt = ds["gt"][torch.from_numpy(g).to(dev)] - tdm_u[Ut]
    return pred[m], gt[m]


def make_chunks(seg, rng):
    """Runs of 24 consecutive targets (random first cut), each with a random burn-in of 0..burn_max earlier packets of
    the same segment. Every target appears once per epoch; the burn-in teaches the net to work from a long history."""
    S = PRIOR["chunk"]
    edges = np.flatnonzero(np.r_[True, np.diff(seg) != 0, True])
    out = []
    for a0, b0 in zip(edges[:-1], edges[1:]):
        cut = np.r_[a0, np.arange(a0 + rng.integers(1, S + 1), b0, S), b0]
        for a, b in zip(cut[:-1], cut[1:]):
            out.append((max(a0, a - int(rng.integers(0, PRIOR["burn_max"] + 1))), a, b))
    return out


def window_index(seg, K):
    """(N,K) positions of the last K packets of the same segment (-1 = none); the last column is the packet itself."""
    pos = np.arange(len(seg))
    W = pos[:, None] - np.arange(K - 1, -1, -1)[None]
    ok = (W >= 0) & (seg[np.clip(W, 0, None)] == seg[:, None])
    return np.where(ok, W, -1)


def stream_inputs(model, ds, sp, v, dev):
    pkt = torch.from_numpy(sp.gidx).to(dev)
    var = torch.full((len(pkt),), v, dtype=torch.long, device=dev)
    return encode_keys(model, ds, pkt, var, PRIOR["eval_batch"]), ds["tdoa_var"][var, pkt]


@torch.no_grad()
def predict_stream(model, ds, sp, v, dev):
    """Full-sequence streaming: one pass over every segment from its first packet, state carried packet to packet."""
    model.eval()
    cls, tdm = stream_inputs(model, ds, sp, v, dev)
    edges = np.flatnonzero(np.r_[True, np.diff(sp.seg) != 0, True])
    segs = sorted(zip(edges[:-1], edges[1:]), key=lambda s: s[1] - s[0])
    out = np.zeros((len(sp.gidx), 3), np.float32)
    i = 0
    while i < len(segs):
        j = i + 1
        while j < len(segs) and (j - i + 1) * (segs[j][1] - segs[j][0]) <= PRIOR["stream_budget"]:
            j += 1
        grp = segs[i:j]
        i = j
        L = max(b - a for a, b in grp)
        pos = np.full((len(grp), L), -1, np.int64)
        for r, (a, b) in enumerate(grp):
            pos[r, :b - a] = np.arange(a, b)
        valid = pos >= 0
        pc = torch.from_numpy(np.where(valid, pos, 0)).to(dev)
        vt = torch.from_numpy(valid).to(dev)
        dt = torch.from_numpy(seq_gaps(sp.t[np.where(valid, pos, 0)])).to(dev)
        pred = model(cls[pc], tdm[pc], dt, vt, torch.zeros_like(vt))
        out[pos[valid]] = pred[vt].cpu().numpy()
    return out


@torch.no_grad()
def predict_window(model, ds, sp, v, dev):
    """Fallback: every packet sees only its last win_infer packets (same segment), state starts at zero."""
    model.eval()
    cls, tdm = stream_inputs(model, ds, sp, v, dev)
    W = window_index(sp.seg, PRIOR["win_infer"])
    out = []
    for s in range(0, len(W), PRIOR["eval_batch"]):
        w = W[s:s + PRIOR["eval_batch"]]
        valid = w >= 0
        wc = np.where(valid, w, 0)
        wt = torch.from_numpy(wc).to(dev)
        vt = torch.from_numpy(valid).to(dev)
        dt = torch.from_numpy(seq_gaps(sp.t[wc])).to(dev)
        out.append(model(cls[wt], tdm[wt], dt, vt, torch.zeros_like(vt))[:, -1])
    return torch.cat(out).cpu().numpy()


def predict_view(model, ds, sp, v, dev, mode=None):
    return (predict_stream if (mode or PRIOR["infer"]) == "stream" else predict_window)(model, ds, sp, v, dev)
