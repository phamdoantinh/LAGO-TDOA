"""Markdown reporting helpers for individual experiments and the consolidated summary."""


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def pfmt(p):
    s = f"{p['mean']:+.4f} ± {p['sd']:.4f}, tốt hơn {p['a_better_folds']}/{p['n']} fold"
    if "p" in p:
        s += f", p = {p['p']:.3f}"
    return s + (", **nhất quán**" if p["consistent_ignoring_seed"] else "")
