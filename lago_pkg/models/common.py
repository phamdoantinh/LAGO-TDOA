import torch
import torch.nn as nn


def sinusoid_bands(values, d_model, n_bands, w_min, w_max):
    """doc 4.1 a) step 2: sin/cos of each coordinate at log-spaced frequencies, right-padded with zeros to d_model."""
    w = w_min * (w_max / w_min) ** (torch.arange(n_bands, dtype=values.dtype, device=values.device) / (n_bands - 1))
    angles = values.unsqueeze(-1) * w
    enc = torch.stack([angles.sin(), angles.cos()], -1).flatten(-3)
    return nn.functional.pad(enc, (0, d_model - enc.shape[-1]))
