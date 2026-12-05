# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, vectorised pricing engine for fixed-rate bonds. It takes term sheets plus a market quote
(yield, clean price, dirty price, or a spread over a zero curve) and returns price, yield-to-maturity,
accrued interest, duration, convexity, DV01, yield elasticity and Z-spread.

* **Exact:** matches QuantLib to ≤ 1e-9 on hundreds of randomly generated bonds (all day counts, stubs, month-end rules).
* **Deterministic:** each bond's result is **bit-identical** whatever its batch, row order or chunk size.
* **Fast:** ~12M bonds/s for price-from-yield and ~0.4M bonds/s for yield-from-price, single-threaded. That is 15–40× faster than the scalar reference.
* **Robust:** bad rows are isolated and reported. One malformed term sheet never stops the batch.

## One-command run

```bash
make run
```

This builds the container and prices `data/sample_bonds.csv` (17 handcrafted cases plus 5,000 synthetic bonds) against
`data/sample_curve.csv`. Results go to `out/results.csv`. It then runs a 100,000-bond benchmark (`out/benchmark.md`, `out/benchmark.json`).
Total time is about 1–2 minutes including the image build.

Without `make`:

```bash
docker build -t yubi-bond-engine:1.0.0 .
docker run --rm -v "$PWD/out:/app/out" yubi-bond-engine:1.0.0 run
```

| Command | Purpose |
|---|---|
| `make test` | full test suite inside the container (89 tests incl. ~3,000 generated bonds) |
| `make price IN=path/bonds.csv` | price your own file → `out/results.csv` |
| `make local-install && make local-run && make local-test` | same steps without Docker (Python ≥ 3.11) |

Direct CLI: `python -m bondengine price -i bonds.csv -o results.csv --curve curve.csv`

## Input format

`bonds.csv` (one row per bond; prices are per 100 face, rates are decimals):

| column | example | notes |
|---|---|---|
| bond_id | GSEC-7.26-2033 | |
| face_value | 10000000 | used for `dirty_amount` / `accrued_amount` |
| coupon_rate | 0.0726 | annual; 0 = zero-coupon |
| issue_date, maturity_date, settlement_date | 2023-02-06 | ISO dates; issue ≤ settlement < maturity |
| frequency | 2 | 1, 2, 4, 12 |
| day_count | 30/360 | `30/360` (ISDA bond basis), `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT-ICMA` |
| quote_type | CLEAN_PRICE | `YIELD`, `CLEAN_PRICE`, `DIRTY_PRICE`, `CURVE_SPREAD` (bp over curve) |
| quote_value | 101.85 | |
| end_of_month | false | optional (default true): month-end roll rule |

`curve.csv`: `tenor_years,zero_rate` (continuously compounded zero rates; linear interpolation, flat extrapolation).

The output has one row per input row, in input order, with `status` = `OK` / `ERROR` and a reason for each error.

## Architecture / execution flow

```
CSV rows ──► engine.parse_request ──► termsheet.Bond (validated, immutable)
                                         │
                                         ▼
                 schedule.build_periods (backward from maturity, EOM rule, front stub, LRU-cached)
                                         │
                                         ▼
           schedule.compile_bond  ──►  CompiledBond: cash flows, discount times, accrued interest
                                         │   (day-count logic lives only here: daycount.py)
                                         ▼
    sort by #cash-flows ──► batch.length_chunks ──► BondBatch (padded N×K column-major matrices)
                                         │
             ┌───────────────────────────┼─────────────────────────────┐
             ▼                           ▼                             ▼
   dirty_from_yield / risk      yield_from_dirty (vectorised    dirty_from_curve / z_spread
   (closed-form sums)           safeguarded Newton + bisection)  (zero curve + spread)
             └───────────────────────────┼─────────────────────────────┘
                                         ▼
                        engine._price_chunk ──► results CSV (input order)
```

| Module | Responsibility |
|---|---|
| `dates.py` | month arithmetic, month-end rule (no dependencies) |
| `daycount.py` | the five day-count conventions |
| `termsheet.py` | validated `Bond` term sheet |
| `schedule.py` | coupon schedule, stubs, cash-flow compilation, accrued interest |
| `reference.py` | pure-Python scalar oracle (independent of NumPy) |
| `batch.py` | vectorised kernels and the bracketed Newton solver |
| `curve.py` | zero curve market data |
| `engine.py` | parsing, fault isolation, chunking, CSV I/O |
| `benchmark.py`, `generator.py`, `cli.py` | benchmark, seeded data generator, CLI |

## Conventions (all explicit)

* Schedule: unadjusted dates rolled backward from maturity (`maturity − k·12/f` months, computed fresh each step so month-end dates don't drift). A short front stub appears when issue is off-grid.
* Coupon = 100 · c · DCF(period start, end). For a stub under ACT/ACT-ICMA, DCF uses the notional reference period.
* Accrued = 100 · c · DCF(period start, settlement). A coupon falling on the settlement date goes to the seller.
* Yield: periodic compounding at the coupon frequency. `DF = (1 + y/f)^(−f·t)`, where `t` is cumulative day-count time and the first period is `DCF(start,end) − DCF(start,settle)`.
* Risk: Macaulay and modified duration, convexity, DV01 (per 100), and yield elasticity `(dP/P)/(dy/y) = −D_mod·y`.
* Curve: `DF = exp(−(z(τ)+s)·τ)` with τ in ACT/365F years. The Z-spread is solved with the same safeguarded Newton method.

## Tests

`tests/` holds unit tests, closed-form checks (annuity formula, zero-coupon, par bond = 100), Hypothesis property tests,
QuantLib parity tests, determinism tests and adversarial-input tests. See SUBMISSION.md §5.
