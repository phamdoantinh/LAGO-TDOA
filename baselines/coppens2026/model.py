"""Config 9 model from Coppens et al. (IEEE TWC 2026): per-CIR patching, fixed anchor order, spatial PE."""
import torch
import torch.nn as nn

from lago_pkg.config import CIR_LEN
from lago_pkg.models.common import sinusoid_bands

BEST = {
    "patching": "per",
    "order": "fixed",
    "pe": "spatial",
    "lpatch": 150,
    "dmodel": 64,
    "heads": 8,
    "dff": 256,
    "dropout": 0.15,
    "layers": 4,
    "w_min": 1.0,
    "w_max": 100.0,
    "target": "delta",
    "norm_first": False,
    "activation": "relu",
    "mask_missing": False,
    "select": "best",
}


class TDoACorrector(nn.Module):
    """One token per anchor slot (150-sample CIR) + spatial PE + [CLS] + TransformerEncoder + MLP on [CLS, p_TDoA]."""

    def __init__(self, cfg, anchor_norm, n_anchors, scale):
        super().__init__()
        cfg = {**BEST, **cfg}
        self.cfg = cfg
        self.A = n_anchors
        d = cfg["dmodel"]
        self.embed = nn.Linear(CIR_LEN, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.register_buffer("spatial", sinusoid_bands(anchor_norm, d, d // 6, cfg["w_min"], cfg["w_max"]))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d, cfg["heads"], cfg["dff"], cfg["dropout"],
            activation=cfg["activation"], batch_first=True, norm_first=cfg["norm_first"],
        )
        self.encoder = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(d + 3, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, cir, tdoa_norm, avail=None):
        """Return 3D position correction delta_p in metres."""
        h = self.embed(cir) + self.spatial
        h = torch.cat([self.cls.expand(cir.shape[0], -1, -1), h], 1)
        mask = None
        if self.cfg["mask_missing"]:
            mask = torch.cat([torch.zeros_like(avail[:, :1]), ~avail], 1)
        h = self.encoder(h, src_key_padding_mask=mask)
        out = self.head(torch.cat([h[:, 0], tdoa_norm], 1))
        if self.cfg["target"] == "absolute":
            return (out - tdoa_norm) * self.scale
        return out
