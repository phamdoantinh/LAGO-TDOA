import numpy as np


def error_metrics(pred, gt):
    e3 = np.linalg.norm(pred - gt, axis=1)
    e2 = np.linalg.norm(pred[:, :2] - gt[:, :2], axis=1)
    m = {"n": int(len(e3)), "mae": float(e3.mean()), "mae_2d": float(e2.mean()), "median": float(np.median(e3))}
    m.update({f"cep{q}": float(np.percentile(e3, q)) for q in (50, 75, 90, 95, 99)})
    return m
