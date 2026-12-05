"""Market data: zero-coupon discount curve.

Pillars are (tenor in ACT/365F years, continuously-compounded zero rate).
Interpolation is linear in zero rate with flat extrapolation at both ends.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class ZeroCurve:
    def __init__(self, tenors, rates):
        t = np.asarray(tenors, dtype=float)
        r = np.asarray(rates, dtype=float)
        if t.ndim != 1 or t.shape != r.shape or t.size < 1:
            raise ValueError("curve needs matching 1-D tenor and rate arrays")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(r)):
            raise ValueError("curve contains non-finite values")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("curve tenors must be positive and strictly increasing")
        self.tenors = t
        self.rates = r

    def zero(self, tau: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(tau, dtype=float), self.tenors, self.rates)

    def discount(self, tau):
        tau = np.asarray(tau, dtype=float)
        return np.exp(-self.zero(tau) * tau)

    @classmethod
    def from_csv(cls, path: str | Path) -> "ZeroCurve":
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows.sort(key=lambda r: float(r["tenor_years"]))
        return cls([float(r["tenor_years"]) for r in rows], [float(r["zero_rate"]) for r in rows])
