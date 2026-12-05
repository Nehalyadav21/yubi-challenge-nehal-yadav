"""Vectorised production kernels.

A batch of compiled bonds is packed into padded, column-major (N x K) matrices:
``A`` cash-flow amounts, ``T`` bond-day-count times, ``TAU`` ACT/365F times.
Padding cells hold A=0, so they contribute exactly 0.0 to every sum.

Determinism: row sums are accumulated column by column (k = 0..K-1), i.e. in
the same left-to-right order as the scalar reference. Adding trailing 0.0
padding never changes a float, so a bond's result is bit-identical whatever
batch, chunk size or row position it is evaluated in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .curve import ZeroCurve
from .schedule import CompiledBond


def _rowsum(m: np.ndarray) -> np.ndarray:
    acc = m[:, 0].copy()
    for k in range(1, m.shape[1]):
        acc += m[:, k]
    return acc


def length_chunks(items: list, size: int, key: Callable = lambda cb: len(cb.amounts)):
    """Split a list (already sorted by cash-flow count) into chunks of at most
    ``size`` items whose longest member is <= 1.25x the shortest + 4, so the
    padded matrices waste little work on zero cells."""
    start = 0
    while start < len(items):
        base = key(items[start])
        end = start
        while end < len(items) and end - start < size and key(items[end]) <= 1.25 * base + 4:
            end += 1
        yield items[start:end]
        start = end


class BondBatch:
    def __init__(self, compiled: Sequence[CompiledBond]):
        if not compiled:
            raise ValueError("empty batch")
        n = len(compiled)
        k = max(len(cb.amounts) for cb in compiled)
        self.A = np.zeros((n, k), order="F")
        self.T = np.zeros((n, k), order="F")
        self.TAU = np.zeros((n, k), order="F")
        self.F = np.empty(n)
        self.accrued = np.empty(n)
        self.coupon_rate = np.empty(n)
        for i, cb in enumerate(compiled):
            m = len(cb.amounts)
            self.A[i, :m] = cb.amounts
            self.T[i, :m] = cb.times
            self.TAU[i, :m] = cb.taus
            self.F[i] = cb.bond.frequency
            self.accrued[i] = cb.accrued
            self.coupon_rate[i] = cb.bond.coupon_rate
        self.n = n
        # 0 when every cash flow is at t=0 (e.g. 30E/360 from the 30th to the
        # 31st): price no longer depends on yield, so a yield is undefined.
        self.t_max = self.T.max(axis=1)
        self._z_curve: ZeroCurve | None = None
        self._z = np.empty((0, 0))

    # ---------------------------------------------------------------- yield
    def _av(self, y: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        if rows is None:
            A, T, F = self.A, self.T, self.F
        else:
            A, T, F = self.A[rows], self.T[rows], self.F[rows]
        g = F * np.log1p(y / F)
        return A * np.exp(-(T * g[:, None]))

    def dirty_from_yield(self, y: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return _rowsum(self._av(np.asarray(y, dtype=float)))

    def _price_and_slope(self, y: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        av = self._av(y, rows)
        s0 = _rowsum(av)
        s1 = _rowsum(self.T[rows] * av)
        return s0, -s1 / (1.0 + y / self.F[rows])

    def risk(self, y: np.ndarray) -> dict[str, np.ndarray]:
        y = np.asarray(y, dtype=float)
        av = self._av(y)
        s0 = _rowsum(av)
        s1 = _rowsum(self.T * av)
        s2 = _rowsum(self.T * (self.T + 1.0 / self.F[:, None]) * av)
        base = 1.0 + y / self.F
        mac = s1 / s0
        mod = mac / base
        return {
            "dirty": s0,
            "macaulay_duration": mac,
            "modified_duration": mod,
            "convexity": s2 / (base * base * s0),
            "dv01": mod * s0 * 1e-4,
            # price elasticity w.r.t. yield: (dP/P) / (dy/y)
            "yield_elasticity": -mod * y,
        }

    def yield_from_dirty(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (yield, ok-mask)."""
        target = np.asarray(target, dtype=float)
        lo = -self.F * (1.0 - 1e-9)
        hi = np.ones(self.n)
        x0 = self.coupon_rate.copy()
        return solve_decreasing(self._price_and_slope, target, lo, hi, x0, expand_lo=False)

    # ---------------------------------------------------------------- curve
    def _zero(self, curve: ZeroCurve) -> np.ndarray:
        if self._z_curve is not curve:  # interpolate once per (batch, curve)
            self._z = np.asfortranarray(curve.zero(self.TAU))
            self._z_curve = curve
        return self._z

    def _curve_av(self, curve: ZeroCurve, s: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        z, A, TAU = self._zero(curve), self.A, self.TAU
        if rows is not None:
            z, A, TAU = z[rows], A[rows], TAU[rows]
        return A * np.exp(-((z + s[:, None]) * TAU))

    def dirty_from_curve(self, curve: ZeroCurve, spread: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            return _rowsum(self._curve_av(curve, np.asarray(spread, dtype=float)))

    def z_spread(self, curve: ZeroCurve, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        def fn(s: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            av = self._curve_av(curve, s, rows)
            return _rowsum(av), -_rowsum(self.TAU[rows] * av)

        lo = -np.ones(self.n)
        hi = np.ones(self.n)
        return solve_decreasing(fn, np.asarray(target, dtype=float), lo, hi, np.zeros(self.n), expand_lo=True)


def solve_decreasing(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    target: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    x0: np.ndarray,
    expand_lo: bool,
    tol: float = 1e-13,
    max_iter: int = 200,
    cap: float = 1e4,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised safeguarded Newton for g(x) = target, g strictly decreasing.

    ``fn(x, rows)`` returns (g, g') for the batch rows ``rows`` only, so each
    iteration costs O(active rows), not O(batch). A per-element bracket
    [lo, hi] with g(lo) >= target >= g(hi) is maintained; any Newton step that
    leaves the bracket (or is non-finite) becomes a bisection step, so every
    element converges.
    """
    n = target.shape[0]
    every = np.arange(n)
    lo = lo.astype(float).copy()
    hi = hi.astype(float).copy()
    with np.errstate(all="ignore"):
        for _ in range(64):  # widen hi until g(hi) <= target
            need = fn(hi, every)[0] > target
            if not need.any():
                break
            hi = np.where(need & (hi < cap), hi * 2.0, hi)
        if expand_lo:
            for _ in range(64):
                need = fn(lo, every)[0] < target
                if not need.any():
                    break
                lo = np.where(need & (lo > -cap), lo * 2.0, lo)
        bad = ~np.isfinite(target) | ~(target > 0) | (fn(hi, every)[0] > target)
        if expand_lo:
            bad |= fn(lo, every)[0] < target

        x = np.where((x0 > lo) & (x0 < hi), x0, 0.5 * (lo + hi))
        active = np.flatnonzero(~bad)
        for _ in range(max_iter):
            if active.size == 0:
                break
            xa, la, ha, ta = x[active], lo[active], hi[active], target[active]
            p, dp = fn(xa, active)
            diff = p - ta
            la = np.where(diff > 0, xa, la)
            ha = np.where(diff <= 0, xa, ha)
            newton = xa - diff / dp
            conv = (diff == 0) | (np.abs(newton - xa) <= tol * (1.0 + np.abs(xa)))
            inside = np.isfinite(newton) & (newton > la) & (newton < ha)
            nxt = np.where(conv, np.where(np.isfinite(newton), newton, xa),
                           np.where(inside, newton, 0.5 * (la + ha)))
            conv |= (ha - la) <= tol * (1.0 + np.abs(xa))  # bracket collapsed
            x[active], lo[active], hi[active] = nxt, la, ha
            active = active[~conv]
        ok = ~bad
        ok[active] = False  # hit max_iter
        # independent residual check: the solution must reproduce the target price
        p, _ = fn(x, every)
        ok &= np.abs(p - target) <= 1e-9 * np.maximum(1.0, np.abs(target))
    return x, ok
