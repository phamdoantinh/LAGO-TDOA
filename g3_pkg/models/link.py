"""Block 2: link network (doc 4.2)."""
import numpy as np
import torch
import torch.nn as nn

from ..config import Q


class LinkNet(nn.Module):
    """CIR (150) -> 3 x [Conv1d, GELU] -> mean + max (128); 10 side numbers -> Linear -> GELU (32); concat (160) -> MLP -> (b, log sigma^2).
    No anchor identity and no anchor position as input."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, 7, 2, 3), nn.GELU(), nn.Conv1d(32, 64, 5, 2, 2), nn.GELU(), nn.Conv1d(64, 64, 3, 2, 1), nn.GELU())
        self.sc = nn.Sequential(nn.Linear(10, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(160, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 2))

    def forward(self, cir, sc):
        h = self.conv(cir[:, None])
        return self.head(torch.cat([h.mean(-1), h.amax(-1), self.sc(sc)], 1))


@torch.no_grad()
def predict_links(net, Lg, rows):
    """Bias (m) and sigma (m) for every available link of the given packets; 0 and 1 where there is no link."""
    net.eval()
    dev = Lg["cir"].device
    rows = torch.as_tensor(rows, device=dev)
    bh = torch.zeros(len(rows), Lg["avail"].shape[1], device=dev)
    sg = torch.ones_like(bh)
    for s in range(0, len(rows), 512):
        r = rows[s:s + 512]
        m = Lg["avail"][r]
        o = net(Lg["cir"][r][m].float(), Lg["sc"][r][m])
        b, g = bh[s:s + 512], sg[s:s + 512]
        b[m] = o[:, 0]
        g[m] = torch.exp(0.5 * o[:, 1].clamp(-6, 2)).clamp(Q["sig_floor"], Q["sig_ceil"])
    return bh.cpu().numpy(), sg.cpu().numpy()
