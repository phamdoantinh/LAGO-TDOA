"""Block 1: prior network (doc 4.1). One class for the three variants.

  cir_encoder  "linear"  : Linear 150 -> 64 per CIR                     (lago, sia)
               "cnn_ae"  : 1D-CNN autoencoder, code 64 (+ recon loss)   (sia_cnnae)
  prior_kind   "transformer": causal-window temporal transformer, 16 packets   (lago)
               "sia"        : SIA-LSTM recurrence over the packet stream       (sia, sia_cnnae)

Sub-modules are created in the same order as in the original single-file versions, so a given seed
gives the same initial weights."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import CIR_LEN, ENC, PRIOR, V
from .cir_encoder import CIRAutoencoder
from .common import sinusoid_bands
from .sia_lstm import SIALSTM


class PriorNet(nn.Module):
    def __init__(self, anchors, scale, dt0=0.1):
        super().__init__()
        d = ENC["dmodel"]
        self.kind, self.cir_encoder = V["prior_kind"], V["cir_encoder"]
        if self.cir_encoder == "cnn_ae":
            self.ae = CIRAutoencoder(d)                                       # CIR (150) -> code (64), replaces Linear 150 -> 64
            self._rl = []                                                     # reconstruction losses collected in encode() while training
        else:
            self.embed = nn.Linear(CIR_LEN, d)                                # Linear 150 -> 64
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)                  # [CLS] token
        self.register_buffer("spatial", sinusoid_bands(torch.from_numpy(anchors / scale), d, d // 6, ENC["w_min"], ENC["w_max"]))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        if self.kind == "sia":
            self.register_buffer("dt0", torch.tensor(float(dt0)))             # median packet gap (s), sets the scale of dt
        layer = nn.TransformerEncoderLayer(d, ENC["heads"], ENC["dff"], ENC["dropout"], activation="relu", batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, ENC["layers"], enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d + 3, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3))
        if self.kind == "transformer":
            self.register_buffer("freqs", torch.logspace(math.log10(0.5), math.log10(50.0), 16))
            self.age = nn.Linear(32, d)                                       # packet age (16 sin + 16 cos)
            self.rel = nn.Linear(3, d)                                        # p_TDoA relative to the current packet
            layer = nn.TransformerEncoderLayer(d, PRIOR["temporal_heads"], ENC["dff"], ENC["dropout"], activation="relu", batch_first=True, norm_first=False)
            self.temporal = nn.TransformerEncoder(layer, PRIOR["temporal_layers"], enable_nested_tensor=False)
        else:
            self.pos = nn.Linear(6, d)                                        # p_TDoA (normalised) and its step from the previous packet
            self.dt_in = nn.Linear(1, d)                                      # gap to the previous packet as an input too
            self.drop = nn.Dropout(ENC["dropout"])
            self.sia = SIALSTM(d, d, PRIOR["tau_h_pk"] * dt0, PRIOR["tau_c_pk"] * dt0)

    # ---- per-packet encoder
    def encode(self, cir):
        """(P, 15, 150) CIRs of P packets -> (P, 64) CLS summaries."""
        if self.cir_encoder == "cnn_ae":
            z = self.ae.encode(cir)                                           # (P, 15, 64)
            if self.training and ENC["ae_weight"] > 0:                        # reconstruction loss on the anchors that really have a CIR
                m = cir.abs().sum(-1) > 0
                if m.any():
                    self._rl.append(F.mse_loss(self.ae.decode(z[m]), cir[m]))
            h = z + self.spatial
        else:
            h = self.embed(cir) + self.spatial
        h = torch.cat([self.cls.expand(len(cir), -1, -1), h], 1)
        return self.encoder(h)[:, 0]

    def pop_recon(self):
        """mean reconstruction loss of the encode() calls since the last pop (0 if none)."""
        loss = torch.stack(self._rl).mean() if self._rl else torch.zeros((), device=self.cls.device)
        self._rl = []
        return loss

    # ---- temporal part
    def _fwd_transformer(self, cls, Wu, tdm, age):
        """cls: (P, 64); Wu: (T, 16) rows of cls per window (-1 = none), last column = current packet;
        tdm: (P, 3) p_TDoA in metres; age: (T, 16) seconds before the current packet. Returns delta p (T, 3) in metres."""
        cur = Wu[:, -1]
        tn = tdm / self.scale
        valid = Wu >= 0
        idx = Wu.clamp(min=0)
        rel = (tdm[idx] - tdm[cur][:, None]).clamp(-5, 5) / 5
        ang = age.unsqueeze(-1) * self.freqs
        tok = cls[idx] + self.rel(rel) + self.age(torch.cat([ang.sin(), ang.cos()], -1))
        h = self.temporal(tok, src_key_padding_mask=~valid)[:, -1]
        return self.head(torch.cat([h, tn[cur]], 1))

    def _fwd_sia(self, cls, tdm, dt, valid, reset, detach_at=None):
        """cls (B,L,64), tdm (B,L,3) p_TDoA in m, dt (B,L) s, valid/reset (B,L) bool -> delta p (B,L,3) in m."""
        prev = nn.functional.pad(valid[:, :-1], (1, 0), value=False)
        link = (valid & prev & ~reset).to(cls.dtype)                          # the first step of a stream has no predecessor
        dp = torch.zeros_like(tdm)
        dp[:, 1:] = tdm[:, 1:] - tdm[:, :-1]
        dp = (dp / 0.5).clamp(-1, 1) * link.unsqueeze(-1)
        dt = dt * link
        tn = tdm / self.scale
        x = self.drop(cls + self.pos(torch.cat([tn, dp], -1)) + self.dt_in(torch.log1p(dt / self.dt0).unsqueeze(-1)))
        h = self.sia(x, dt, valid, reset, detach_at)
        return self.head(torch.cat([h, tn], -1))

    def forward(self, *args, **kw):
        return (self._fwd_transformer if self.kind == "transformer" else self._fwd_sia)(*args, **kw)
