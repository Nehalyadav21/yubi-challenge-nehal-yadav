"""Command line interface.

    python -m bondengine run                      # price sample data + benchmark (the `make run` path)
    python -m bondengine price -i bonds.csv -o results.csv [--curve curve.csv]
    python -m bondengine bench [-n 100000]
    python -m bondengine generate -n 5000 -o data/x.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from . import benchmark
from .curve import ZeroCurve
from .engine import price_rows, read_csv, write_results
from .generator import generate, write_csv


def _price(inp: str, out: str, curve_path: str | None) -> list:
    curve = ZeroCurve.from_csv(curve_path) if curve_path else None
    rows = read_csv(inp)
    t0 = time.perf_counter()
    results = price_rows(rows, curve)
    dt = time.perf_counter() - t0
    write_results(out, results)
    status = Counter(r.status for r in results)
    print(f"priced {len(rows):,} rows in {dt:.3f}s  ->  {out}   status={dict(status)}")
    return results


def _show(results, k: int = 8) -> None:
    cols = ["ytm", "clean_price", "dirty_price", "accrued_interest", "modified_duration", "convexity", "z_spread_bps"]
    print(f"\n{'bond_id':<16}" + "".join(f"{c:>18}" for c in cols))
    for r in results[:k]:
        if r.status != "OK":
            print(f"{r.bond_id:<16}  ERROR: {r.error}")
            continue
        print(f"{r.bond_id:<16}" + "".join(f"{r.values[c]:>18.6f}" for c in cols))
    print()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bondengine")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="end-to-end demo: price sample data then benchmark")
    r.add_argument("--data", default="data/sample_bonds.csv")
    r.add_argument("--curve", default="data/sample_curve.csv")
    r.add_argument("--out", default="out")
    r.add_argument("-n", type=int, default=100_000, help="benchmark size")

    pr = sub.add_parser("price", help="price a CSV of bonds")
    pr.add_argument("-i", "--input", required=True)
    pr.add_argument("-o", "--output", required=True)
    pr.add_argument("--curve")

    b = sub.add_parser("bench")
    b.add_argument("-n", type=int, default=100_000)
    b.add_argument("--curve", default="data/sample_curve.csv")
    b.add_argument("--out", default="out")

    g = sub.add_parser("generate")
    g.add_argument("-n", type=int, default=5000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("-o", "--output", required=True)

    a = p.parse_args(argv)
    if a.cmd == "price":
        _show(_price(a.input, a.output, a.curve))
    elif a.cmd == "generate":
        write_csv(a.output, generate(a.n, a.seed))
        print(f"wrote {a.n:,} bonds -> {a.output}")
    elif a.cmd in ("bench", "run"):
        curve_path = a.curve if Path(a.curve).exists() else None
        if a.cmd == "run":
            print("== 1/2 pricing sample data ==")
            _show(_price(a.data, str(Path(a.out) / "results.csv"), curve_path))
        print(f"== benchmark: {a.n:,} synthetic bonds ==")
        res = benchmark.run(a.n, curve=ZeroCurve.from_csv(curve_path) if curve_path else None)
        benchmark.write(res, a.out)
        print((Path(a.out) / "benchmark.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
