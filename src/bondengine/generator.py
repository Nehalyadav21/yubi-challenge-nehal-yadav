"""Deterministic synthetic term-sheet generator (seeded) for samples and stress runs."""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import numpy as np

from .dates import add_months
from .engine import INPUT_COLUMNS

DAY_COUNTS = ["30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT-ICMA"]


def generate(n: int, seed: int = 7) -> list[dict]:
    rng = np.random.Generator(np.random.PCG64(seed))
    base = date(2005, 1, 1).toordinal()
    rows = []
    for i in range(n):
        issue = date.fromordinal(base + int(rng.integers(0, 7600)))
        years = int(rng.choice([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50], p=[.08, .1, .12, .18, .12, .16, .06, .06, .08, .02, .02]))
        stub_months = int(rng.choice([0, 0, 0, 1, 2, 4]))
        maturity = add_months(issue, 12 * years + stub_months, False)
        if rng.random() < 0.1:  # some month-end bonds
            maturity = add_months(maturity, 0, True)
            maturity = date(maturity.year, maturity.month, 28) if maturity.month == 2 else maturity
        freq = int(rng.choice([1, 2, 4, 12], p=[.2, .55, .2, .05]))
        coupon = 0.0 if rng.random() < 0.05 else round(float(rng.uniform(0.0, 0.14)), 4)
        settle = date.fromordinal(int(rng.integers(issue.toordinal(), maturity.toordinal())))
        qt = str(rng.choice(["YIELD", "CLEAN_PRICE", "DIRTY_PRICE", "CURVE_SPREAD"], p=[.4, .35, .1, .15]))
        if qt == "YIELD":
            qv = round(float(rng.uniform(-0.01, 0.16)), 6)
        elif qt == "CURVE_SPREAD":
            qv = round(float(rng.uniform(-50, 600)), 2)
        else:
            qv = round(float(rng.uniform(60.0, 135.0)), 4)
        rows.append({
            "bond_id": f"SYN{i:07d}",
            "face_value": float(rng.choice([100.0, 1000.0, 100000.0, 1e7])),
            "coupon_rate": coupon,
            "issue_date": issue.isoformat(),
            "maturity_date": maturity.isoformat(),
            "frequency": freq,
            "day_count": str(rng.choice(DAY_COUNTS)),
            "settlement_date": settle.isoformat(),
            "quote_type": qt,
            "quote_value": qv,
            "end_of_month": "true" if rng.random() < 0.5 else "false",
        })
    return rows


def write_csv(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = INPUT_COLUMNS + ["end_of_month"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
