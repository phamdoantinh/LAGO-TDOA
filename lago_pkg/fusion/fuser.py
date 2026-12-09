"""Blocks 3 + 4 on one stream of packets; block 4 = online label-free per-anchor offset calibration (doc 4.4)."""
import numpy as np
import torch

from ..config import LAGO, Q
from ..data.splits import Split
from .solver import gn


class Fuser:
    """Blocks 3 + 4 on one stream of packets (a validation fold or RACKS2), in time order."""

    def __init__(self, t_all, gidx, rho, avail, bhat, sig, mu, apos, zbar, lo, hi, dev):
        f = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=dev)  # noqa: E731
        self.t_all, self.gidx, self.dev = t_all, np.asarray(gidx), dev
        self.rho, self.bhat, self.mu, self.apos = f(rho), f(bhat), f(mu[:, :2]), f(apos)
        self.w0 = (Q["sigma0"] / f(sig)) ** 2                    # doc 4.3 c): w = (0.1 / sigma)^2
        self.avail = torch.as_tensor(np.asarray(avail), device=dev)
        self.t = f(t_all[self.gidx] - t_all[self.gidx][0])
        self.z, self.lo, self.hi = float(zbar), lo, hi
        self.muz = np.asarray(mu[:, 2:3], np.float64)

    @torch.no_grad()
    def run(self, K=LAGO["K"], kappa=LAGO["kappa"], calibrate=True, probe=None, hook=None):
        """Returns the 3D prediction (x, y fused; z of the prior), the final offsets, the per-anchor sample counts, and,
        if `probe` is a position in the stream, every intermediate quantity of that packet."""
        W = torch.as_tensor(Split(self.t_all, self.gidx, K).W, device=self.dev)
        n, A = len(self.gidx), self.rho.shape[1]
        out = torch.zeros(n, 2, dtype=torch.float64, device=self.dev)
        off = torch.zeros(A, dtype=torch.float64, device=self.dev)
        cnt = torch.zeros(A, dtype=torch.float64, device=self.dev)
        info = None
        step = Q["cal_chunk"] if calibrate else 4096
        for a in range(0, n, step):
            idx = torch.arange(a, min(n, a + step), device=self.dev)
            Wi = W[idx]
            ok = Wi >= 0
            Wc = Wi.clamp(min=0)
            tau = (self.t[idx][:, None] - self.t[Wc]) * ok
            Rw = self.rho[Wc] - self.bhat[Wc] - off                                       # doc 4.3 c): rho~ = rho - b - o
            M = self.avail[Wc] & ok[..., None]
            p, r = gn(Rw, M, tau, self.w0[Wc], self.mu[idx], kappa, self.z, self.apos, self.lo, self.hi, hook=hook)
            out[idx] = p
            if probe is not None and a <= probe < a + step:
                j = probe - a
                trace = []
                gn(Rw[j:j + 1], M[j:j + 1], tau[j:j + 1], self.w0[Wc][j:j + 1], self.mu[idx][j:j + 1], kappa, self.z, self.apos, self.lo, self.hi, trace)
                info = {"offsets_used": off.cpu().numpy().copy(), "window": Wi[j].cpu().numpy(), "tau": tau[j].cpu().numpy(),
                        "rho_corrected": Rw[j].cpu().numpy(), "mask": M[j].cpu().numpy(), "w0": (self.w0[Wc][j] * M[j]).cpu().numpy(),
                        "residual_current": r[j].cpu().numpy(), "trace": trace}
            if calibrate:  # doc 4.4 c): offsets used for a packet come from earlier chunks only
                m = self.avail[idx]
                mm = (m & (m.sum(1) >= Q["cal_min_anchors"])[:, None]).double()
                mi = mm.sum(0)
                rbar = (r.clamp(-Q["cal_clip"], Q["cal_clip"]) * mm).sum(0) / mi.clamp(min=1)
                cnt += mi
                off += torch.maximum(mi / cnt.clamp(min=1), mi / Q["cal_tau"]).clamp(max=1.0) * rbar
                seen = cnt > 0
                if seen.any():
                    off[seen] -= off[seen].mean()
        return np.concatenate([out.cpu().numpy(), self.muz], 1), off.cpu().numpy(), cnt.cpu().numpy(), info
