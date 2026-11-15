"""Picks the prior pipeline of the active variant."""
from ..config import V
from . import prior_streaming, prior_windowed


def impl():
    return prior_windowed if V["prior_kind"] == "transformer" else prior_streaming


def predict_view(model, ds, sp, v, dev, mode=None):
    return impl().predict_view(model, ds, sp, v, dev, mode)
