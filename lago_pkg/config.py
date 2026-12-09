"""Constants shared by all variants, and the three variants (lago, sia, sia_cnnae).

The dicts ENC / PRIOR are mutated in place by apply_variant(), so every module can import them once.
"""
from pathlib import Path

from .paths import P, ROOT

# ---- data constants (doc 1.3, 2.1-2.4)
C = 299792458.0
TICK = 1.0 / (128 * 499.2e6)            # DW1000 timestamp unit, 15.65 ps
TS_WRAP = 2 ** 40
SETS = ("RACKS", "RACKS2")              # training + validation, test
MASTERS = {"RACKS": "0x9CD3", "RACKS2": "0x1578"}  # from the boot logs; confirmed without ground truth in prepare
MAX_SYNC_LAG, MIN_ANCHORS, MIN_ROWS_ANCHOR = 5, 3, 100
CIR_BEFORE, CIR_AFTER = 50, 100
CIR_LEN = CIR_BEFORE + CIR_AFTER

# ---- block 1, prior network (doc 4.1). Values of the plain LAGO variant; variants override a few of them.
ENC = dict(dmodel=64, heads=8, dff=256, dropout=0.15, layers=4, w_min=1.0, w_max=100.0,
           ae_ch=(8, 16), ae_weight=0.1, ae_pre_steps=300, ae_pre_batch=256)           # ae_*: only used by cir_encoder="cnn_ae"
PRIOR = dict(folds=5, buffer_s=5.0, gap_s=2.0, window=16, epochs=350, lr=1e-3, warmup=0.05, chunk=24, chunks_per_step=16,
             grad_clip=1.0, drop_p=0.3, drop_variants=8, drop_block_packets=64, min_anchors=3, drop_seed=1234,
             eval_batch=1024,
             temporal_layers=2, temporal_heads=4,                                      # prior_kind="transformer" (lago)
             infer="stream", win_infer=24, burn_max=96, tau_h_pk=16, tau_c_pk=100, stream_budget=300000)  # prior_kind="sia"
# ---- P1 augmentation, validation views, blocks 2-4 (doc 2.12, 4.2-4.4, 5.3)
Q = dict(sigma_off=0.15, off_block=64, off_seed=4321, off_variants=8, view_seed_D=777, view_seed_O=778,
         link_epochs=25, link_batch=512, link_lr=1e-3, link_max_lr=2e-3, link_wd=1e-2, link_min_anchors=5, link_clip=1.0,
         link_min_count=20, sig_floor=0.03, sig_ceil=1.0, sigma0=0.1, huber=0.25, gn_iters=20, lm=1e-3, vel_prior=0.2,
         cal_chunk=32, cal_min_anchors=5, cal_clip=0.3, cal_tau=300)
LAGO = dict(K=32, kappa=0.1)              # selected on RACKS validation in the PA1 study
VIEWS = ("S", "D", "O")

# ---- variants
VARIANTS = {
    "lago":        dict(prior_kind="transformer", cir_encoder="linear", enc=dict(layers=4), out="runs"),
    "sia":       dict(prior_kind="sia",         cir_encoder="linear", enc=dict(layers=4), out="runs_sia"),
    "sia_cnnae": dict(prior_kind="sia",         cir_encoder="cnn_ae", enc=dict(layers=1), out="runs_sia_cnnae"),
}
V = {"name": "lago", "prior_kind": "transformer", "cir_encoder": "linear"}     # the active variant


def out_dir_for(name, tag=None):
    return ROOT / (VARIANTS[name]["out"] + (f"_{tag}" if tag else ""))


def apply_variant(name, infer=None, out=None, cache=None, tag=None):
    v = VARIANTS[name]
    V.update(name=name, prior_kind=v["prior_kind"], cir_encoder=v["cir_encoder"])
    ENC.update(v["enc"])
    if infer:
        PRIOR["infer"] = infer
    P.out = Path(out) if out else out_dir_for(name, tag)
    P.cache = Path(cache) if cache else ROOT / "cache"      # one cache shared by all variants
