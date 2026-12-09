import torch.nn as nn

from ..config import CIR_LEN, ENC


class CIRAutoencoder(nn.Module):
    """1D-CNN autoencoder of one CIR (150 samples in [0,1]), following Table II of Duong et al., IEEE Sensors J. 25(1), 2025.
    encoder: Conv(8)+ReLU -> MaxPool(2) -> Conv(16)+ReLU -> Conv(16)+ReLU -> Conv(1) -> flatten (75) -> Linear -> d (code)
    decoder: Linear -> (1,75) -> UpSample(2) -> Conv(16)+ReLU -> Conv(8)+ReLU -> Conv(1, 1x1) -> Sigmoid
    The code (d = 64) is the token of that anchor for the transformer. Weights are shared by all anchors."""

    def __init__(self, d, length=CIR_LEN):
        super().__init__()
        c1, c2 = ENC["ae_ch"]
        self.half = length // 2
        self.enc = nn.Sequential(nn.Conv1d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Conv1d(c1, c2, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(c2, c2, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(c2, 1, 3, padding=1))
        self.to_code = nn.Linear(self.half, d)
        self.from_code = nn.Linear(d, self.half)
        self.dec = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv1d(1, c2, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(c2, c1, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(c1, 1, 1), nn.Sigmoid())

    def encode(self, x):
        """(..., 150) -> (..., d)"""
        lead = x.shape[:-1]
        z = self.to_code(self.enc(x.reshape(-1, 1, x.shape[-1])).squeeze(1))
        return z.reshape(*lead, -1)

    def decode(self, z):
        lead = z.shape[:-1]
        return self.dec(self.from_code(z.reshape(-1, z.shape[-1])).unsqueeze(1)).squeeze(1).reshape(*lead, -1)
