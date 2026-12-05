"""Pure-Python scalar reference implementation.

Deliberately simple and independent of NumPy. It is the oracle the vectorised
production kernels (``batch.py``) are parity-tested against, and the baseline
used in the benchmark.

Yield convention: periodic compounding at the coupon frequency,
    DF(t) = (1 + y/f) ** (-f * t),  t in bond-day-count years.
"""
from __future__ import annotations

import math

from .schedule import CompiledBond


def discount(y: float, f: int, t: float) -> float:
    return math.exp(-f * t * math.log1p(y / f))


def dirty_price(cb: CompiledBond, y: float) -> float:
    f = cb.bond.frequency
    if y <= -f:
        raise ValueError("yield must exceed -frequency")
    g = math.log1p(y / f)
    acc = 0.0
    for a, t in zip(cb.amounts, cb.times):
        acc += a * math.exp(-(t * (f * g)))
    return acc


def risk(cb: CompiledBond, y: float) -> dict[str, float]:
    f = cb.bond.frequency
    g = math.log1p(y / f)
    s0 = s1 = s2 = 0.0
    for a, t in zip(cb.amounts, cb.times):
        v = a * math.exp(-(t * (f * g)))
        s0 += v
        s1 += t * v
        s2 += t * (t + 1.0 / f) * v
    base = 1.0 + y / f
    mac = s1 / s0
    mod = mac / base
    return {
        "dirty": s0,
        "macaulay_duration": mac,
        "modified_duration": mod,
        "convexity": s2 / (base * base * s0),
        "dv01": mod * s0 * 1e-4,
    }


def yield_from_dirty(cb: CompiledBond, target: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    """Safeguarded Newton (falls back to bisection) on the monotone price-yield curve."""
    if not (target > 0.0) or math.isinf(target):
        raise ValueError("target price must be positive and finite")
    f = cb.bond.frequency
    lo = -f * (1.0 - 1e-9)
    hi = 1.0
    while dirty_price(cb, hi) > target:
        hi *= 2.0
        if hi > 1e4:
            raise ValueError("price implies yield above 1,000,000%")
    y = min(max(cb.bond.coupon_rate, lo + 1e-6), hi - 1e-6)
    for _ in range(max_iter):
        p = dirty_price(cb, y)
        diff = p - target
        if diff > 0:
            lo = y
        else:
            hi = y
        r = risk(cb, y)
        dpdy = -r["modified_duration"] * p
        nxt = y - diff / dpdy if dpdy != 0 else float("nan")
        if not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)
        if abs(nxt - y) <= tol * (1.0 + abs(y)):
            return nxt
        y = nxt
    raise RuntimeError("yield solver did not converge")
