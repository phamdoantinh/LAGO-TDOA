import math

import torch
import torch.nn as nn


class SIALSTM(nn.Module):
    """Sampling-interval-aware LSTM (Yuan et al., IEEE Sensors J. 21(9), 2021), one layer.
    Before every step the previous state is multiplied by a non-increasing weight of the time gap dt:
        h~ = g(dt) * h        (paper, eq. 10)     g(dt) = exp(-dt / tau_h), tau learned per channel (g(0) = 1)
        c~ = g_c(dt) * c      (extension: the paper only decays h, but c is the long memory)
    then h~, c~ and the new input go through ordinary LSTM gates (paper, eq. 11-14)."""

    def __init__(self, d, hid, tau_h, tau_c):
        super().__init__()
        self.hid = hid
        self.cell = nn.LSTMCell(d, hid)
        self.log_tau_h = nn.Parameter(torch.full((hid,), math.log(tau_h)))
        self.log_tau_c = nn.Parameter(torch.full((hid,), math.log(tau_c)))

    def forward(self, x, dt, valid, reset, detach_at=None):
        """x (B,L,d); dt (B,L) seconds since the previous packet; valid (B,L) bool (False = padding: state untouched);
        reset (B,L) bool (True = new segment: state zeroed first); detach_at (B,) long: at that step the state is
        detached (truncated BPTT: everything before is burn-in that only builds the state). Returns h (B,L,hid)."""
        B, L, _ = x.shape
        h = x.new_zeros(B, self.hid)
        c = torch.zeros_like(h)
        th, tc = self.log_tau_h.exp(), self.log_tau_c.exp()
        out = []
        for k in range(L):
            if detach_at is not None:
                cut = (detach_at == k).unsqueeze(1)
                h, c = torch.where(cut, h.detach(), h), torch.where(cut, c.detach(), c)
            keep = (~reset[:, k]).to(x.dtype).unsqueeze(1)
            d = dt[:, k].unsqueeze(1)
            h2, c2 = self.cell(x[:, k], (h * keep * torch.exp(-d / th), c * keep * torch.exp(-d / tc)))
            v = valid[:, k].unsqueeze(1)
            h, c = torch.where(v, h2, h), torch.where(v, c2, c)
            out.append(h)
        return torch.stack(out, 1)
