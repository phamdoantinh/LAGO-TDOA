"""Spatial breakdown on RACKS2 (former E9): 3D, XY, Z MAE and Z bias across zones."""
import argparse

import numpy as np

from .baseline_comparison import ensure_coppens_standalone
from .common.context import load_context
from .common.report import f3
from .component_ladder import run as run_ladder
from .single_packet_bench import run as run_single_packet


def _eval_set(ps, gt, zones):
    exy = [np.linalg.norm(p[:, :2] - gt[:, :2], axis=1) for p in ps]
    ez = [np.abs(p[:, 2] - gt[:, 2]) for p in ps]
    e3 = [np.linalg.norm(p - gt, axis=1) for p in ps]
    ens = np.mean(ps, 0)
    return {
        "n_models": len(ps),
        "mae3d": float(np.mean([e.mean() for e in e3])),
        "xy_mae": float(np.mean([e.mean() for e in exy])),
        "z_mae": float(np.mean([e.mean() for e in ez])),
        "z_bias": float(np.mean([(p[:, 2] - gt[:, 2]).mean() for p in ps])),
        "ens_xy_mae": float(np.linalg.norm(ens[:, :2] - gt[:, :2], axis=1).mean()),
        "ens_z_mae": float(np.abs(ens[:, 2] - gt[:, 2]).mean()),
        "by_zone": {
            z: {
                "n": int(m.sum()),
                "mae3d": float(np.mean([e[m].mean() for e in e3])) if m.any() else 0.0,
                "xy": float(np.mean([e[m].mean() for e in exy])) if m.any() else 0.0,
                "z": float(np.mean([e[m].mean() for e in ez])) if m.any() else 0.0,
            }
            for z, m in zones.items()
        },
    }


def run(ctx):
    d_std = ensure_coppens_standalone(ctx)
    p1_npz = ctx.out_dir / "single_packet" / "predictions_1pkt.npz"
    if not p1_npz.exists():
        run_single_packet(ctx)
    lad_npz = ctx.out_dir / "ladder_predictions.npz"
    if not lad_npz.exists():
        run_ladder(ctx)

    gt = ctx.gt2
    zones = {k: ctx.groups2[k] for k in ("west", "middle", "east")}
    lp = dict(np.load(lad_npz))
    tb = dict(np.load(p1_npz))
    c9z = dict(np.load(d_std / "config9_racks2.npz"))

    out = {"classic TDoA": _eval_set([ctx.racks2["tdoa"].astype(np.float64)], gt, zones)}
    gt_c9 = c9z["gt"].astype(np.float64)
    zones_c9 = {"west": gt_c9[:, 0] < -15.0, "middle": (gt_c9[:, 0] >= -15.0) & (gt_c9[:, 0] < -8.0), "east": gt_c9[:, 0] >= -8.0}
    out["Coppens2026 standalone"] = _eval_set(list(c9z["corrected"]), gt_c9, zones_c9)

    for label, arr in (
        ("Prior-1pkt", tb["prior_1pkt"]),
        ("LAGO-1pkt", tb["lago_1pkt"]),
        ("LAGO-1pkt + KF", tb["lago_1pkt_kf"]),
        ("P0 (Prior-Dropout)", lp["P0"]),
        ("P1 (Prior-Aug)", lp["P1"]),
        ("L1 (+WindowSolver)", lp["L1"]),
        ("L2 (+LinkNet)", lp["L2"]),
        ("LAGO (Blocks 1-4)", lp["LAGO"]),
        ("LAGO+Aux", lp["LAGO_Aux"]),
    ):
        out[label] = _eval_set(list(arr), gt, zones)

    out["gt_z"] = {"mean": float(gt[:, 2].mean()), "sd": float(gt[:, 2].std())}
    return out


def format_report(r):
    L = [
        "## Spatial breakdown XY / Z on RACKS2 (`spatial_breakdown`)",
        "",
        "| Phương pháp | 3-D | XY | Z | West XY | West Z |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in r.items():
        if k == "gt_z":
            continue
        L.append(f"| {k} | {f3(v['mae3d'])} | {f3(v['xy_mae'])} | {f3(v['z_mae'])} | {f3(v['by_zone']['west']['xy'])} | {f3(v['by_zone']['west']['z'])} |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="lago")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ctx = load_context(variant=args.variant, smoke=args.smoke)
    print("\n".join(format_report(run(ctx))))


if __name__ == "__main__":
    main()
