"""Classic TDoA least-squares solver (doc 2.5) and the GT-free master-anchor check.
_solve_chunk must stay a top-level function: ProcessPoolExecutor pickles it."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from ..config import C, TICK, TS_WRAP


def tdoa_solve(ranges, positions, bounds):
    """doc 2.5: argmin_p sum_{i<j} ((|p - a_i| - |p - a_j|) - (rho_i - rho_j))^2; the packet constant cancels."""
    i, j = np.triu_indices(len(ranges), 1)
    target = ranges[i] - ranges[j]

    def residual(p):
        d = np.linalg.norm(positions - p, axis=1)
        return d[i] - d[j] - target

    def jacobian(p):
        diff = p - positions
        u = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-9)
        return u[i] - u[j]

    lo, hi = bounds
    starts = [np.r_[positions[:, :2].mean(0), positions[:, 2].mean()], np.r_[positions[np.argmin(ranges), :2], positions[:, 2].mean()]]
    best = None
    for start in starts:
        start = np.clip(start, lo + 1e-3, hi - 1e-3)
        sol = least_squares(residual, start, jac=jacobian, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=200)
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x, float(np.sqrt(2 * best.cost / len(target)))


def _solve_chunk(args):
    items, bounds = args
    return [tdoa_solve(r, p, bounds) for r, p in items]


def solve_many(jobs, bounds, workers=None):
    workers = workers or min(8, os.cpu_count() or 1)
    chunks = [(jobs[s:s + 500], bounds) for s in range(0, len(jobs), 500)]
    with ProcessPoolExecutor(workers) as pool:
        return [x for part in pool.map(_solve_chunk, chunks) for x in part]


def master_check(df, anchors, candidates, bounds, sample=300):
    """GT-free check of the master anchor: median TDoA fit residual for each candidate, packets with >= 6 anchors."""
    sizes = df.groupby("packet").size()
    pick = sizes[sizes >= 6].index[:: max(1, (sizes >= 6).sum() // sample)][:sample]
    sub = df[df.packet.isin(pick)]
    scores = {}
    for master in candidates:
        if master not in anchors.index:
            continue
        res = []
        for _, g in sub.groupby("packet"):
            pos = anchors.loc[g.anchor].values
            t = ((g.ts.values - g.ts.values[0] + TS_WRAP // 2) % TS_WRAP - TS_WRAP // 2) * TICK
            r = C * t + np.linalg.norm(pos - anchors.loc[master].values, axis=1)
            res.append(tdoa_solve(r, pos, bounds)[1])
        scores[master] = float(np.median(res))
    return scores
