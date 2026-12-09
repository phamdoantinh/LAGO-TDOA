"""Causal constant-velocity Kalman filter bank and validation-J grid selector."""
import numpy as np

from lago_pkg.config import PRIOR, VIEWS


def kf_bank(Z, t, qs, rs, gap_s=PRIOR["gap_s"]):
    """Causal constant-velocity KF per axis for every (q, r) pair; restarts after gaps > gap_s."""
    G, n = len(qs), len(Z)
    qs, rs = np.asarray(qs, float), np.asarray(rs, float)
    out = np.empty((G, n, 3))
    x = np.zeros((G, 3))
    v = np.zeros((G, 3))
    P11, P12, P22 = np.zeros(G), np.zeros(G), np.zeros(G)
    for k in range(n):
        if k == 0 or t[k] - t[k - 1] > gap_s:
            x = np.repeat(Z[k][None], G, 0).astype(float)
            v = np.zeros((G, 3))
            P11, P12, P22 = rs ** 2, np.zeros(G), np.ones(G)
        else:
            dt = t[k] - t[k - 1]
            x = x + v * dt
            p11 = P11 + 2 * dt * P12 + dt * dt * P22 + qs * dt ** 3 / 3
            p12 = P12 + dt * P22 + qs * dt ** 2 / 2
            p22 = P22 + qs * dt
            S = p11 + rs ** 2
            k1, k2 = p11 / S, p12 / S
            innov = Z[k][None] - x
            x = x + k1[:, None] * innov
            v = v + k2[:, None] * innov
            P11, P12, P22 = (1 - k1) * p11, (1 - k1) * p12, p22 - k2 * p12
        out[:, k] = x
    return out


def kf_select(ctx, streams_val, qs_grid, rs_grid):
    """Grid search (q, r) on validation J with one-step edge extension if optimum hits a boundary."""
    def evaluate(qs_g, rs_g):
        pairs = [(q, r) for q in qs_g for r in rs_g]
        qs, rs = [p[0] for p in pairs], [p[1] for p in pairs]
        J = np.zeros((len(pairs), len(ctx.folds)))
        for fi, f in enumerate(ctx.folds):
            g = ctx.fold_sets[f][1]
            t, gt = ctx.racks["t"][g], ctx.racks["gt"][g]
            for v in VIEWS:
                F = kf_bank(streams_val[f][v], t, qs, rs)
                J[:, fi] += np.linalg.norm(F - gt[None], axis=2).mean(1) / len(VIEWS)
        return pairs, J

    qs_g, rs_g = list(qs_grid), list(rs_grid)
    pairs, J = evaluate(qs_g, rs_g)
    k = int(np.argmin(J.mean(1)))
    extended = []
    q_best, r_best = pairs[k]
    if q_best in (qs_g[0], qs_g[-1]) or r_best in (rs_g[0], rs_g[-1]):
        if q_best == qs_g[0]:
            qs_g = [qs_g[0] / 3] + qs_g
        if q_best == qs_g[-1]:
            qs_g = qs_g + [qs_g[-1] * 3]
        if r_best == rs_g[0]:
            rs_g = [rs_g[0] / 2] + rs_g
        if r_best == rs_g[-1]:
            rs_g = rs_g + [rs_g[-1] * 1.5]
        extended = [qs_g, rs_g]
        pairs, J = evaluate(qs_g, rs_g)
        k = int(np.argmin(J.mean(1)))
    q, r = pairs[k]
    return {
        "q": q, "r": r, "J_folds": J[k].tolist(), "J": float(J[k].mean()),
        "grid_q": qs_g, "grid_r": rs_g,
        "extended_once": bool(extended),
        "on_edge_after_extension": bool(q in (qs_g[0], qs_g[-1]) or r in (rs_g[0], rs_g[-1])),
        "grid_J": {f"q={a},r={b}": float(J[i].mean()) for i, (a, b) in enumerate(pairs)},
    }
