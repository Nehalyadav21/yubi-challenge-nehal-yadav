# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Nehal Yadav
**Institution & Roll Identifier:** VIT Bhopal University | 23BET10030
**GitHub Repository Link:** https://github.com/Nehalyadav21/yubi-challenge-nehal-yadav
**Target Commit Hash:** `<FILL-IN-FINAL-SHA>`

## 1. Problem Definition
Price fixed-rate bonds deterministically at high throughput from term sheets plus a market quote, matching market conventions exactly: day counts, schedules, stubs, month-end rules, accrued interest.

## 2. Solution Approach with Use Case
An analyst uploads 5,000 bonds quoted by clean price, yield or curve spread.
1. Rows become validated, immutable `Bond`s; invalid rows get `ERROR` + reason without stopping the batch.
2. The schedule is built backward from maturity and compiled into cash flows, discount times and accrued interest.
3. Bonds are grouped by cash-flow count and solved in vectorised batches.
4. Output: YTM, clean/dirty, accrued, durations, convexity, DV01, yield elasticity, Z-spread.

**Trade-off:** a pure-Python reference engine is kept beside the NumPy engine, so every optimisation is checked against an independent oracle.

## 3. User Interface Design
CLI, CSV in/out (`make run`, `make price IN=…`); an HTTP API would be a thin wrapper over `engine.price_rows`.

## 4. System Architecture & Technical Approach
- **Formulation:** `P_dirty = Σ CF_i (1+y/f)^(−f·t_i)`, with `t_1 = DCF(start,end) − DCF(start,settle)` and later `t_i` adding full-period DCFs. Clean = dirty − accrued. Curve mode: `Σ CF_i e^{−(z(τ_i)+s)τ_i}`.
- **Day counts:** 30/360 (ISDA bond basis), 30E/360, ACT/360, ACT/365F, ACT/ACT-ICMA (with a notional reference period for stubs).
- **Data structures:** padded column-major N×K matrices in length-bucketed batches; LRU-cached schedules (bonds share date grids).
- **Algorithms:** YTM and Z-spread use a vectorised *safeguarded Newton* solver: per-bond bracket, bisection fallback, iterating only unconverged rows. Risk measures are closed-form.
- **Determinism:** fixed-order column summation means zero padding never changes a float, so results are bit-identical across batching, ordering and chunk size (tested).

## 5. Invariants, Concurrency & Edge Conditions
Tested by 89 tests over ~3,000 Hypothesis-generated bonds:
- **QuantLib parity** ≤ 1e-9 (price, accrued, duration, convexity) across all conventions, frequencies, stubs, EOM rules.
- Price strictly decreasing and convex in yield; yield round trip ≤ 1e-10.
- `0 ≤ accrued ≤ period coupon`; dirty = clean + accrued; price at y=0 = undiscounted cash flows.
- Closed forms (par = 100, annuity, zero-coupon); analytic risk = finite differences.
- Bit-identical output under shuffling and re-chunking.

**Edge cases:** settlement on coupon/issue date or one day before maturity; Feb-29/EOM grids; 100-year monthly bonds; yields −199% to 5000%; unreachable prices; NaN/malformed fields; unknown conventions; 30E/360 30→31 Dec (zero time, yield undefined → flagged). Batches are stateless, so they parallelise safely.

## 6. Empirical Benchmarks & Performance Metrics
Python 3.11.15, NumPy 2.2.6, 2-vCPU x86_64 VM, single thread; 100,000 seeded synthetic bonds (mean 14.6 cash flows); median of 5 runs (CV ≤ 5%).

| Stage | Bonds/s | vs scalar |
|---|---:|---:|
| Price from yield | 12.7M | 40× |
| YTM from price | 0.39M | 19× |
| Full risk set | 5.5M | — |
| Term-sheet compile | 16k | — |
| End-to-end pipeline | 17k | — |

Single-request latency p50 0.53 ms, p99 2.9 ms. Max vectorised-vs-scalar relative error 3.7e-16; max YTM round-trip error 6.9e-14.

## 7. Trade-Off Analysis & Scalability Limits
- **float64 vs Decimal:** ~1e-16 relative error, far below a tick; Decimal ≈100× slower.
- **Ordered column summation:** slower than pairwise `sum`, but bit-reproducible.
- **Padding:** memory for SIMD-friendly matrices; bucketing caps waste at ≤25%.
- **Bottleneck at 10×:** pure-Python term-sheet compilation is ~95% of end-to-end time (1M bonds ≈ 60 s). Remedies: cache compiled cash flows per (term sheet, settlement), vectorise schedules with `datetime64`, shard compilation across processes, fuse the exp-sum kernel (Numba/Rust). Chunking bounds memory.
- **Out of scope:** business-day calendars, ex-coupon periods, callables/floaters, long first stubs.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) was used as an engineering assistant for implementation support, test-suite generation (unit, property-based, QuantLib parity) and documentation. Design choices, conventions and the verification strategy were reviewed and owned by me. The flaws below were caught by that test suite in AI-generated code:
1. **Wrong 30/360 discount time.** The generated code set the first period to `DCF(settle, next coupon)`; 30/360 is not additive across a 31st. *Diagnosis:* a 3,000-bond QuantLib sweep found 16 mismatches (up to 0.036 per 100), all 30/360 settling on a 31st. *Fix:* `t_1 = DCF(start,end) − DCF(start,settle)`; worst error now 6e-12.
2. **Solver stall.** Converged Newton steps landing on the bracket edge were replaced by bisection (~100 iterations; 5k bonds took 5.5 s). *Fix:* test convergence before the bracket check and iterate only active rows → 0.36 s (15×).
3. **Zero-coupon rejected:** `value or ""` treated `coupon_rate = 0.0` as missing. Fixed with a regression test.
4. **Undefined yield accepted:** for 30E/360 30→31 Dec, price is constant in yield but the solver reported success; now flagged.
