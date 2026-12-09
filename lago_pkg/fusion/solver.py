"""Block 3: sliding-window solver (doc 4.3). No ground truth here."""
import torch

from ..config import Q


def gn(Rw, M, tau, w0, mu, kappa, z, apos, lo, hi, trace=None, hook=None):
    """Rw, M, w0: (B, K, A) corrected pseudo-ranges, mask, link weights; tau: (B, K) age in s; mu: (B, 2) prior mean.
    State (p, v) with p_k = p - v * tau_k; the clock offset of every packet is removed in closed form.
    Minimises 1/2 sum w r^2 (Huber via IRLS) + 1/2 kappa |p - mu|^2 + 1/2 0.2 |v|^2 with 20 damped Gauss-Newton steps.
    Returns p (B, 2) and the residuals of the current packet (B, A). `trace` (a list) receives every iterate."""
    B, dt = Rw.shape[0], Rw.dtype
    x = torch.zeros(B, 4, dtype=dt, device=Rw.device)
    x[:, :2] = mu                                             # start at the prior, v = 0
    Mf = M.to(dt)
    w0 = w0 * Mf
    eye = torch.eye(4, dtype=dt, device=Rw.device)
    hub, pv = Q["huber"], Q["vel_prior"]

    def lin(x):
        pk = x[:, None, :2] - x[:, None, 2:] * tau[:, :, None]                        # p_k = p - v tau_k
        diff = torch.cat([pk, torch.full_like(pk[..., :1], z)], -1)[:, :, None, :] - apos
        dd = diff.norm(dim=-1)
        mm, w = Rw - dd, w0
        for _ in range(2):  # Huber weights by iterative reweighting
            c = (w * mm).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp(min=1e-12)   # packet constant c_k
            r = (mm - c) * Mf
            w = w0 * torch.clamp(hub / r.abs().clamp(min=1e-9), max=1.0)
        return r, diff[..., :2] / dd[..., None], w

    def objective(x, r):
        a = r.abs()
        hub_cost = (w0 * torch.where(a <= hub, 0.5 * a * a, hub * (a - 0.5 * hub))).sum((1, 2))
        return hub_cost + 0.5 * kappa * ((x[:, :2] - mu) ** 2).sum(1) + 0.5 * pv * (x[:, 2:] ** 2).sum(1)

    for it in range(Q["gn_iters"]):
        r, u, w = lin(x)
        if trace is not None:
            trace.append({"iter": it, "p": x[0, :2].tolist(), "v": x[0, 2:].tolist(), "objective": float(objective(x, r)[0])})
        ubar = (w[..., None] * u).sum(-2, keepdim=True) / w.sum(-1, keepdim=True).clamp(min=1e-12)[..., None]
        Jp = -(u - ubar) * Mf[..., None]
        J = torch.cat([Jp, -Jp * tau[:, :, None, None]], -1).reshape(B, -1, 4)
        wf = w.reshape(B, -1)
        H = torch.einsum("bni,bn,bnj->bij", J, wf, J)
        g = torch.einsum("bni,bn,bn->bi", J, wf, r.reshape(B, -1))
        H[:, 0, 0] += kappa
        H[:, 1, 1] += kappa
        g[:, :2] += kappa * (x[:, :2] - mu)
        H[:, 2, 2] += pv
        H[:, 3, 3] += pv
        g[:, 2:] += pv * x[:, 2:]
        x = x - torch.linalg.solve(H + Q["lm"] * torch.diag_embed(torch.diagonal(H, dim1=1, dim2=2)) + 1e-9 * eye, g)
        x[:, 0].clamp_(lo[0], hi[0])
        x[:, 1].clamp_(lo[1], hi[1])
    r_final, u_final, w_final = lin(x)
    if hook is not None:
        ubar = (w_final[..., None] * u_final).sum(-2, keepdim=True) / w_final.sum(-1, keepdim=True).clamp(min=1e-12)[..., None]
        Jp = -(u_final - ubar) * Mf[..., None]
        J = torch.cat([Jp, -Jp * tau[:, :, None, None]], -1).reshape(B, -1, 4)
        Hd = torch.einsum("bni,bn,bnj->bij", J, w_final.reshape(B, -1), J)
        hook(x, Hd, Mf)
    if trace is not None:
        trace.append({"iter": Q["gn_iters"], "p": x[0, :2].tolist(), "v": x[0, 2:].tolist(), "objective": float(objective(x, r_final)[0])})
    return x[:, :2], r_final[:, -1]
