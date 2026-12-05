"""Batch pricing pipeline: parse -> compile -> vectorised solve -> analytics.

Bad rows never crash the batch: each is isolated and reported with
status=ERROR and a reason, while every valid row is still priced.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .batch import BondBatch, length_chunks
from .curve import ZeroCurve
from .dates import parse_date
from .daycount import DayCount
from .schedule import CompiledBond, compile_bond
from .termsheet import Bond, TermSheetError

CHUNK = 8192

INPUT_COLUMNS = [
    "bond_id", "face_value", "coupon_rate", "issue_date", "maturity_date",
    "frequency", "day_count", "settlement_date", "quote_type", "quote_value",
]

OUTPUT_COLUMNS = [
    "bond_id", "status", "error", "quote_type", "settlement_date", "prev_coupon_date",
    "next_coupon_date", "n_cashflows", "ytm", "clean_price", "dirty_price",
    "accrued_interest", "dirty_amount", "accrued_amount", "macaulay_duration",
    "modified_duration", "convexity", "dv01", "yield_elasticity", "z_spread_bps",
]


class QuoteType(str, Enum):
    YIELD = "YIELD"                # decimal yield, e.g. 0.0712
    CLEAN_PRICE = "CLEAN_PRICE"    # per 100 face
    DIRTY_PRICE = "DIRTY_PRICE"    # per 100 face
    CURVE_SPREAD = "CURVE_SPREAD"  # bp spread over the zero curve


@dataclass
class Request:
    row: int
    bond: Bond
    settlement: date
    quote_type: QuoteType
    quote_value: float


@dataclass
class Result:
    bond_id: str
    status: str = "OK"
    error: str = ""
    values: dict = field(default_factory=dict)


def _finite(name: str, raw: str) -> float:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        raise TermSheetError(f"{name} is not a number: {raw!r}") from None
    if not math.isfinite(v):
        raise TermSheetError(f"{name} must be finite")
    return v


def parse_request(row_no: int, row: dict) -> Request:
    # NB: test against None/"" explicitly -- `value or ""` would treat a
    # numeric 0 (a zero-coupon bond) as missing.
    missing = [c for c in INPUT_COLUMNS if row.get(c) is None or str(row.get(c)).strip() == ""]
    if missing:
        raise TermSheetError(f"missing fields: {', '.join(missing)}")
    freq_f = _finite("frequency", row["frequency"])
    if freq_f != int(freq_f):
        raise TermSheetError("frequency must be an integer")
    try:
        qt = QuoteType(str(row["quote_type"]).strip().upper())
    except ValueError:
        raise TermSheetError(f"unknown quote_type {row['quote_type']!r}") from None
    eom_raw = str(row.get("end_of_month", "") or "true").strip().lower()
    try:
        issue = parse_date(row["issue_date"])
        maturity = parse_date(row["maturity_date"])
        settle = parse_date(row["settlement_date"])
    except ValueError as exc:
        raise TermSheetError(f"bad date: {exc}") from None
    bond = Bond(
        bond_id=str(row["bond_id"]).strip(),
        coupon_rate=_finite("coupon_rate", row["coupon_rate"]),
        issue_date=issue,
        maturity_date=maturity,
        frequency=int(freq_f),
        day_count=DayCount.parse(row["day_count"]),
        face_value=_finite("face_value", row["face_value"]),
        end_of_month=eom_raw in ("1", "true", "yes", "y"),
    )
    return Request(row_no, bond, settle, qt, _finite("quote_value", row["quote_value"]))


def price_rows(rows: Sequence[dict], curve: ZeroCurve | None = None, chunk: int = CHUNK) -> list[Result]:
    results: list[Result | None] = [None] * len(rows)
    compiled: list[tuple[Request, CompiledBond]] = []
    for i, row in enumerate(rows):
        bid = str(row.get("bond_id", "") or f"row{i + 1}")
        try:
            req = parse_request(i, row)
            if req.quote_type is QuoteType.CURVE_SPREAD and curve is None:
                raise TermSheetError("CURVE_SPREAD quote needs a curve (--curve)")
            compiled.append((req, compile_bond(req.bond, req.settlement)))
        except (TermSheetError, ValueError) as exc:
            results[i] = Result(bid, "ERROR", str(exc))

    # group similar-length bonds together to minimise padding; results are
    # bit-identical regardless of grouping (see batch.py).
    compiled.sort(key=lambda rc: len(rc[1].amounts))
    for part in length_chunks(compiled, chunk, key=lambda rc: len(rc[1].amounts)):
        for (req, _), res in zip(part, _price_chunk(part, curve)):
            results[req.row] = res
    return results  # type: ignore[return-value]


def _price_chunk(part: list[tuple[Request, CompiledBond]], curve: ZeroCurve | None) -> list[Result]:
    reqs = [r for r, _ in part]
    batch = BondBatch([cb for _, cb in part])
    n = batch.n
    qt = np.array([r.quote_type.value for r in reqs])
    qv = np.array([r.quote_value for r in reqs], dtype=float)
    errors = np.full(n, "", dtype=object)

    is_y = qt == QuoteType.YIELD.value
    y = np.full(n, np.nan)
    target = np.full(n, np.nan)

    y_ok = is_y & (qv > -batch.F)
    errors[is_y & ~y_ok] = "yield must exceed -frequency (discount base 1+y/f must be > 0)"
    y[y_ok] = qv[y_ok]

    m = qt == QuoteType.CLEAN_PRICE.value
    target[m] = qv[m] + batch.accrued[m]
    m = qt == QuoteType.DIRTY_PRICE.value
    target[m] = qv[m]
    m = qt == QuoteType.CURVE_SPREAD.value
    if m.any():
        target[m] = batch.dirty_from_curve(curve, qv / 1e4)[m]

    need = ~is_y
    is_px = (qt == QuoteType.CLEAN_PRICE.value) | (qt == QuoteType.DIRTY_PRICE.value)
    bad_price = need & (~(target > 0) | (is_px & ~(qv > 0)))
    errors[bad_price] = "quoted price must be positive (clean and dirty)"
    flat = need & ~bad_price & (batch.t_max == 0)
    errors[flat] = "yield undefined: zero accrual time to final cash flow under this day count"
    solve = need & ~bad_price & ~flat
    if solve.any():
        ys, ok = batch.yield_from_dirty(np.where(solve, target, 1.0))
        y[solve & ok] = ys[solve & ok]
        errors[solve & ~ok] = "yield solver failed: price outside achievable range"

    good = np.isfinite(y)
    with np.errstate(all="ignore"):
        r = batch.risk(np.where(good, y, 0.0))
    dirty = np.where(need, target, r["dirty"])
    good &= np.isfinite(dirty) & (dirty > 0)

    z = np.full(n, np.nan)
    if curve is not None and good.any():
        zs, zok = batch.z_spread(curve, np.where(good, dirty, 1.0))
        z = np.where(good & zok, zs * 1e4, np.nan)

    out = []
    for i, (req, cb) in enumerate(part):
        if not good[i]:
            out.append(Result(req.bond.bond_id, "ERROR", errors[i] or "numerical failure"))
            continue
        face = req.bond.face_value
        out.append(Result(req.bond.bond_id, "OK", "", {
            "quote_type": req.quote_type.value,
            "settlement_date": req.settlement.isoformat(),
            "prev_coupon_date": cb.prev_coupon.isoformat(),
            "next_coupon_date": cb.next_coupon.isoformat(),
            "n_cashflows": len(cb.amounts),
            "ytm": y[i],
            "clean_price": dirty[i] - cb.accrued,
            "dirty_price": dirty[i],
            "accrued_interest": cb.accrued,
            "dirty_amount": dirty[i] * face / 100.0,
            "accrued_amount": cb.accrued * face / 100.0,
            "macaulay_duration": r["macaulay_duration"][i],
            "modified_duration": r["modified_duration"][i],
            "convexity": r["convexity"][i],
            "dv01": r["dv01"][i],
            "yield_elasticity": r["yield_elasticity"][i],
            "z_spread_bps": z[i],
        }))
    return out


# ------------------------------------------------------------------ CSV I/O
def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _fmt(v) -> str:
    if isinstance(v, float) or isinstance(v, np.floating):
        return "" if not math.isfinite(v) else f"{float(v):.10f}"
    return str(v)


def write_results(path: str | Path, results: Iterable[Result]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(OUTPUT_COLUMNS)
        for r in results:
            row = {"bond_id": r.bond_id, "status": r.status, "error": r.error, **r.values}
            w.writerow([_fmt(row.get(c, "")) for c in OUTPUT_COLUMNS])
