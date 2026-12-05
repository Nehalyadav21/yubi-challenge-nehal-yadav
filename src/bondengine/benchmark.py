"""Throughput / latency benchmark: vectorised kernels vs the scalar reference."""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from . import reference as R
from .batch import BondBatch, length_chunks
from .engine import parse_request, price_rows
from .curve import ZeroCurve
from .generator import generate
from .schedule import build_periods, compile_bond


RUNS: dict[str, list[float]] = {}


def _timeit(fn, repeat: int = 5, name: str | None = None) -> float:
    """Median wall time of ``repeat`` runs (all runs kept for the spread report)."""
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    if name:
        RUNS[name] = times
    return statistics.median(times)


def run(n: int = 100_000, scalar_n: int = 2_000, seed: int = 11, curve: ZeroCurve | None = None) -> dict:
    rows = generate(n, seed)
    reqs = [parse_request(i, r) for i, r in enumerate(rows)]

    build_periods.cache_clear()
    t0 = time.perf_counter()
    compiled = [compile_bond(q.bond, q.settlement) for q in reqs]
    t_compile = time.perf_counter() - t0
    compiled.sort(key=lambda c: len(c.amounts))

    rng = np.random.Generator(np.random.PCG64(seed))
    y = rng.uniform(-0.005, 0.15, n)
    chunks, pos = [], 0
    for part in length_chunks(compiled, 8192):
        chunks.append((BondBatch(part), slice(pos, pos + len(part))))
        pos += len(part)

    def vec_price():
        for b, sl in chunks:
            b.dirty_from_yield(y[sl])

    prices = np.concatenate([b.dirty_from_yield(y[sl]) for b, sl in chunks])

    def vec_ytm():
        for b, sl in chunks:
            b.yield_from_dirty(prices[sl])

    def vec_risk():
        for b, sl in chunks:
            b.risk(y[sl])

    RUNS.clear()
    t_vp = _timeit(vec_price, name="vectorised_price_from_yield")
    t_vy = _timeit(vec_ytm, name="vectorised_ytm_from_price")
    t_vr = _timeit(vec_risk, name="vectorised_full_risk")

    idx = np.linspace(0, n - 1, scalar_n).astype(int)
    t_sp = _timeit(lambda: [R.dirty_price(compiled[i], y[i]) for i in idx], 1) * n / scalar_n
    t_sy = _timeit(lambda: [R.yield_from_dirty(compiled[i], prices[i]) for i in idx], 1) * n / scalar_n

    # accuracy: vectorised vs scalar reference, and price->yield round trip
    vec_y = np.concatenate([b.yield_from_dirty(prices[sl])[0] for b, sl in chunks])
    max_rel_price_diff = max(abs(prices[i] - R.dirty_price(compiled[i], y[i])) / prices[i] for i in idx)
    t_max = np.concatenate([b.t_max for b, _ in chunks])
    max_yield_roundtrip = float(np.max(np.abs(vec_y - y)[t_max > 0]))  # yield undefined when t_max == 0

    # single-request latency through the full pipeline (parse -> compile -> solve -> risk)
    lat = []
    for r in rows[:500]:
        t = time.perf_counter()
        price_rows([r], curve)
        lat.append((time.perf_counter() - t) * 1e6)
    lat.sort()

    # end-to-end batch pipeline
    t_e2e = _timeit(lambda: price_rows(rows, curve), 1)

    ncf = np.array([len(c.amounts) for c in compiled])
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "threads": "single-threaded (NumPy elementwise; no BLAS)",
        },
        "dataset": {"bonds": n, "seed": seed, "mean_cashflows": float(ncf.mean()), "max_cashflows": int(ncf.max())},
        "throughput_bonds_per_sec": {
            "term_sheet_compile": n / t_compile,
            "vectorised_price_from_yield": n / t_vp,
            "vectorised_ytm_from_price": n / t_vy,
            "vectorised_full_risk": n / t_vr,
            "scalar_price_from_yield": n / t_sp,
            "scalar_ytm_from_price": n / t_sy,
            "end_to_end_pipeline": n / t_e2e,
        },
        "speedup_vs_scalar": {"price": t_sp / t_vp, "ytm": t_sy / t_vy},
        "timing_spread_cv": {k: statistics.pstdev(v) / statistics.mean(v) for k, v in RUNS.items()},
        "accuracy": {
            "max_rel_diff_vectorised_vs_scalar_price": max_rel_price_diff,
            "max_abs_yield_round_trip_error": max_yield_roundtrip,
        },
        "single_request_latency_us": {
            "p50": statistics.median(lat),
            "p95": lat[int(0.95 * len(lat)) - 1],
            "p99": lat[int(0.99 * len(lat)) - 1],
        },
    }


def write(result: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2))
    tp = result["throughput_bonds_per_sec"]
    lines = [
        f"# Benchmark ({result['dataset']['bonds']:,} bonds, mean {result['dataset']['mean_cashflows']:.1f} cash flows)",
        "",
        "| Stage | Bonds / sec |",
        "|---|---:|",
        *[f"| {k} | {v:,.0f} |" for k, v in tp.items()],
        "",
        f"Speed-up vs scalar: price x{result['speedup_vs_scalar']['price']:.1f}, "
        f"YTM x{result['speedup_vs_scalar']['ytm']:.1f}",
        "",
        "Timing: median of 5 runs; coefficient of variation " + ", ".join(
            f"{k.split('_', 1)[1]} {v:.1%}" for k, v in result["timing_spread_cv"].items()),
        "",
        "Accuracy: max relative |vectorised - scalar| price = "
        f"{result['accuracy']['max_rel_diff_vectorised_vs_scalar_price']:.2e}; "
        f"max |yield round-trip error| = {result['accuracy']['max_abs_yield_round_trip_error']:.2e}",
        "",
        "Single-request latency (us): " + ", ".join(f"{k}={v:,.0f}" for k, v in result["single_request_latency_us"].items()),
        "",
        "Environment: " + json.dumps(result["environment"]),
    ]
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
