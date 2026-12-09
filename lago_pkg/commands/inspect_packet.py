"""INSPECT: one packet through blocks 1-4, with the saved weights."""
import numpy as np
import torch

from ..config import LAGO, PRIOR
from ..data.cache import links_gpu, setup, to_gpu
from ..data.splits import Split, fold_ids, make_folds
from ..fusion.fuser import Fuser
from ..models.link import LinkNet, predict_links
from ..models.prior import PriorNet
from ..paths import P
from ..training.pipeline import predict_view


def cmd_inspect(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta, D, Ls, anchors, scale, bounds = setup(dev)
    racks, c = D["RACKS"], len(anchors)
    lo, hi = [float(x) for x in bounds[0][:2]], [float(x) for x in bounds[1][:2]]
    names = meta["anchor_set"]
    fold_sets = make_folds(racks["t"])
    if args.set == "RACKS":
        fold = int(fold_ids(len(racks["t"]))[args.packet])       # the model that never saw this packet
        g = fold_sets[fold][1]
    else:
        fold = args.fold
        g = np.arange(len(D["RACKS2"]["t"]))
    d, L = D[args.set], Ls[args.set]
    pos = int(np.flatnonzero(g == args.packet)[0])
    # block 1: prior of the stream (needs the windows / the stream of the whole fold)
    prior = PriorNet(anchors, scale).to(dev)
    prior.load_state_dict(torch.load(P.out / f"P1_f{fold}.pt", map_location=dev))
    ds = to_gpu(d, d["avail"][None], d["tdoa"][None], dev)
    sp = Split(d["t"], g, PRIOR["window"])
    mu = d["tdoa"][g] + predict_view(prior, ds, sp, 0, dev)
    # block 2
    net = LinkNet().to(dev)
    net.load_state_dict(torch.load(P.out / f"link_f{fold}.pt", map_location=dev))
    bh, sg = predict_links(net, links_gpu(L, dev), g)
    # blocks 3-4 on the whole stream up to and including the packet
    zbar = float(racks["gt"][fold_sets[fold][0], 2].mean())
    fu = Fuser(d["t"], g, L["rho"][g][:, :c].astype(np.float64), L["avail"][g][:, :c], bh[:, :c], sg[:, :c], mu, L["apos"][:c], zbar, lo, hi, dev)
    p, _, _, info = fu.run(probe=pos)
    i = args.packet
    gt = d["gt"][i].astype(float)
    av = np.flatnonzero(d["avail"][i])
    states = {0: "M", 6: "X"}
    print(f"\n=== {args.set} packet {i} (model of fold {fold}; this packet was never used to train it) ===")
    print(f"ground truth (only for comparison, never an input): {np.round(gt, 3)}")
    print("\n[raw inputs, doc 2.9]  anchor   state  rx_power  rho (m)   | eps = rho - |p_gt - a| - median (comparison only)")
    e = d["dt_m"][i, av] - np.linalg.norm(gt - anchors[av], axis=1)
    for a, ep in zip(av, e - np.median(e)):
        s = int(L["state"][i, a])
        print(f"                       {names[a]}   {states.get(s, f'lag{s}'):>5}  {L['rxp'][i, a]:8.1f}  {d['dt_m'][i, a]:8.3f}   | {ep:+.3f}")
    print(f"\n[classic TDoA, doc 2.5]  p_TDoA = {np.round(d['tdoa'][i], 3)}   error {np.linalg.norm(d['tdoa'][i] - gt):.3f} m")
    print(f"[block 1, prior]        mu     = {np.round(mu[pos], 3)}   error {np.linalg.norm(mu[pos] - gt):.3f} m")
    print("\n[block 2, link network] anchor    b_hat (m)  sigma (m)  weight (0.1/sigma)^2")
    for a in av:
        print(f"                        {names[a]}   {bh[pos, a]:+8.3f}  {sg[pos, a]:8.3f}  {(0.1 / sg[pos, a]) ** 2:8.2f}")
    print("\n[block 4, calibration]  offsets o_i in use for this packet (from earlier packets only)")
    print("                        " + ", ".join(f"{names[a]} {info['offsets_used'][a]:+.3f}" for a in av))
    nw = int((info["window"] >= 0).sum())
    print(f"\n[block 3, window solver] K = {LAGO['K']}: {nw} packets in the window ({info['tau'].max():.2f} s), {int(info['mask'].sum())} links; kappa = {LAGO['kappa']}")
    print("   iter   x (m)     y (m)     vx (m/s)  vy (m/s)  objective")
    for t in info["trace"]:
        print(f"   {t['iter']:4d}  {t['p'][0]:8.3f}  {t['p'][1]:8.3f}  {t['v'][0]:8.3f}  {t['v'][1]:8.3f}  {t['objective']:10.4f}")
    print("   residual of the current packet after the last iteration: " + ", ".join(f"{names[a]} {info['residual_current'][a]:+.3f}" for a in av))
    print(f"\n[output]                p_hat  = {np.round(p[pos], 3)} (x, y from the solver, z from mu)   error {np.linalg.norm(p[pos] - gt):.3f} m\n")
