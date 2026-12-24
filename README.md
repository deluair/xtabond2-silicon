<div align="center">

# xtabond2-silicon

**Arellano–Bond (1991) Difference GMM, Blundell–Bond (1998) System GMM, Windmeijer (2005) Finite-Sample SE Correction, Hansen $J$, Arellano–Bond AR(1)/AR(2) & Roodman (2009) Collapse Sweeps in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`/`libm` Imports, `32.4 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-33147-byte-binary-mach-o--live-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-32.4%20KiB%20(3%2C260%20instrs)-C78B2B?style=flat-square)](#5-inside-the-33147-byte-binary-mach-o--live-neon-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%2019.5%20SE-355%20stats%20%E2%89%A41.32e--9-1E2924?style=flat-square)](#3-17-digit-verification-against-live-statanow-195-se)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20SE-7.2%C3%97%20to%2052.6%C3%97%20Compute-B84A39?style=flat-square)](#1-headline-benchmarks-compute-only-end-to-end--peak-rss)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![xtabond2-silicon](assets/header.jpg)

</div>

**What happens when you compile dynamic panel-data GMM econometrics (`xtabond` / `xtdpdsys` / `xtabond2`) straight from mathematical specification to raw 32-bit Apple Silicon ARM64 + 128-bit NEON machine code?**

No Stata (`2.5+ GiB`). No Python / NumPy / SciPy. No `clang`, `as`, `ld`, `codesign`, or `libc`/`libm` function calls (`otool -L` links only `/usr/lib/libSystem.B.dylib` for XNU Mach-O loading; `nm -u` exits `0` with `0` undefined symbols). Just **one `33,147-byte` (`32.4 KiB`) standalone ad-hoc signed macOS ARM64 Mach-O executable** (`dist/xtabond2_arm64`, `3,260` raw AArch64 instructions, `61` FP64 NEON ALU opcodes including `28` `fmla.2d`, `0` `mov *, xzr`, `0` `mov *, sp`, direct XNU `svc #0x80` syscalls, and hardware `CNTVCT_EL0` timing) that assembles and estimates the full dynamic panel suite directly from raw panel observations:

- **On-the-fly First-Differenced & System Stacked Equation Assembly**: Builds $\Delta y_i, \Delta X_i$, stacked level equations $(y_i, X_i)$, Arellano–Bond block-diagonal GMM lag matrices $Z_i$, arbitrary `max_lag` truncations, and **Roodman (2009) collapsed instrument blocks** inside the binary.
- **1-Step Robust GMM & 2-Step Optimal GMM**: Exact first-difference covariance weighting $H_i$ (tridiagonal `[2, -1; -1, 2]` on differenced rows, $I$ on level rows matching Stata `xtabond` / `xtdpdsys`) and cluster-robust optimal weight matrix $W_2 = (\sum_i Z_i' \hat{e}_{1i}\hat{e}_{1i}' Z_i)^+$.
- **Fast-Path NEON Cholesky + Automatic NEON Cyclic Jacobi Moore–Penrose Fallback**: Full-rank positive-definite weighting matrices take an $O(L^3/3)$ NEON Cholesky + `2×4` SYRK inverse; rank-deficient or ill-conditioned matrices (e.g., instrument proliferation where $L > G$) drop automatically into unit-stride NEON Cyclic Jacobi eigendecomposition Moore–Penrose `pinv()` with exact numerical rank reporting (`S1_RANK`, `S2_RANK`, `DF`).
- **Exact Windmeijer (2005) Finite-Sample Corrected 2-Step Variance–Covariance Matrix**: Computes $V_W = V_2 + D V_2 + V_2 D' + D V_1 D'$ alongside biased uncorrected 2-step SEs ($V_2$) and 1-step cluster-robust SEs ($V_1$).
- **Hansen $J$ Overidentification Test & Arellano–Bond AR(1)/AR(2) Serial Correlation Tests**: Prints instrument count `L`, numerical ranks `S1_RANK`/`S2_RANK`, overidentifying `DF`, Hansen $J = (Z' \hat{e}_2)' W_2 (Z' \hat{e}_2)$, and both 1-step and 2-step Windmeijer-corrected AR(1)/AR(2) $z$-statistics.
- **Built-In 8-Specification Sensitivity Sweep (`sweep` mode)**: Runs Difference GMM and System GMM across `{all lags, max_lag=4, max_lag=3, collapsed}` in a single invocation.

![Instrument Proliferation & Benchmark Chart](assets/xtabond2_benchmark.png)

---

## 1. Headline Benchmarks (Compute-Only, End-to-End & Peak RSS)

Benchmarked on two iconic, primary-source public labor-economics panels with **aligned compute timer boundaries** (file `mmap`, input validation, and single anonymous workspace `mmap` happen *before* `t_start` across ARM64 and both C baselines) and **7 rotated interleaved trials** (after 1 warm-up per engine):

1. **Arellano & Bond (1991, *REStud*) UK Manufacturing Firms (`abdata`)**: `1,031` firm-year observations across `140` firms (`1976–1984`); canonical AR(2) labor demand equation `n ~ L(1/2).n + L(0/1).w + L(0/2).(k ys) + yr1979..yr1984` (`611` diff obs, `751` level obs, `L = 21..49`).
2. **National Longitudinal Survey of Young Women (`nlswork`, 1968–1988)**: `28,101` complete person-wave observations across `4,699` women over `15` survey waves; dynamic wage equation `ln_wage ~ L1.ln_wage + age + age^2 + ttl_exp + ttl_exp^2 + tenure + tenure^2` (`13,995` diff obs across `3,154` women, `19,474` level obs across `3,906` women, `L = 97` Diff / `111` Sys).

### Panel A: Same-Machine Apple M4 Head-to-Head vs. Live StataNow 19.5 SE (`benchmarks/results_m4_stata.json`)

| Workload (Apple M4, macOS arm64) | Raw ARM64+NEON (`32.4 KiB`) | Matched NEON C (`-O3`) | Scalar C (`-O3`) | StataNow 19.5 SE (`xtabond`/`xtdpdsys`) | ARM64 vs. StataNow |
|---|---:|---:|---:|---:|---:|
| **`abdata` Diff GMM** (`N=611, L=41`)* | **0.289 ms** | 0.306 ms | 0.310 ms | 15.20 ms | **52.6×** |
| **`abdata` System GMM** (`N=751, L=49`)* | **0.571 ms** | 0.490 ms | 0.482 ms | 12.60 ms | **22.1×** |
| **`abdata` Sensitivity Sweep** (`8` specs vs. `6` in Stata) | **2.571 ms** | 2.213 ms | 2.306 ms | 70.67 ms | **27.5×** |
| **`nlswork` Diff GMM** (`N=13,995, G=3,154, L=97`) | **11.555 ms** | 10.544 ms | 12.652 ms | 135.33 ms | **11.7×** |
| **`nlswork` System GMM** (`N=19,474, G=3,906, L=111`) | **20.528 ms** | 17.994 ms | 21.212 ms | 147.67 ms | **7.2×** |

*\*Note: Each single ARM64/C run computes 1-step robust + 2-step Windmeijer + 2-step uncorrected + Hansen J + 1-step & 2-step AR(1)/AR(2) in one pass, whereas StataNow SE timings measure only a single `twostep vce(robust)` call (excluding `estat abond` and the separate uncorrected call required for `estat sargan`).*

### Panel B: Interleaved 4-Way Matrix on Apple M5 (`benchmarks/results_apple_m5.json`, 7 rotated trials)

| Workload (Apple M5, macOS arm64) | Raw ARM64+NEON<br>(`32.4 KiB`) | Matched NEON C<br>(`-O3 -mcpu=native`) | Scalar C<br>(`-O3 -mcpu=native`) | Python NumPy<br>(Apple Accelerate) | ARM64 vs. Python |
|---|---:|---:|---:|---:|---:|
| **`abdata` Diff (`L=41`)** | **0.274 ms** comp / 3.22 ms e2e<br>*(1.97 MiB RSS)* | **0.238 ms** comp / 2.57 ms e2e<br>*(1.98 MiB)* | 0.240 ms comp / 2.62 ms e2e<br>*(1.98 MiB)* | 6.331 ms comp / 52.36 ms e2e<br>*(30.92 MiB)* | **23.1×** comp<br>**16.3×** e2e |
| **`abdata` Sys (`L=49`)** | **0.444 ms** comp / 3.46 ms e2e<br>*(1.97 MiB RSS)* | **0.372 ms** comp / 3.06 ms e2e<br>*(1.98 MiB)* | 0.392 ms comp / 2.89 ms e2e<br>*(1.98 MiB)* | 7.463 ms comp / 55.47 ms e2e<br>*(31.38 MiB)* | **16.8×** comp<br>**16.0×** e2e |
| **`abdata` 8-Spec Sweep** | **2.136 ms** comp / 6.21 ms e2e<br>*(1.97 MiB RSS)* | **1.759 ms** comp / 4.85 ms e2e<br>*(1.98 MiB)* | 1.791 ms comp / 4.83 ms e2e<br>*(1.98 MiB)* | 48.992 ms comp / 100.21 ms e2e<br>*(33.77 MiB)* | **22.9×** comp<br>**16.1×** e2e |
| **`nlswork` Diff (`L=97`)** | **9.229 ms** comp / 12.12 ms e2e<br>*(10.19 MiB RSS)* | **8.421 ms** comp / 11.42 ms e2e<br>*(10.20 MiB)* | 10.336 ms comp / 13.16 ms e2e<br>*(10.20 MiB)* | 169.279 ms comp / 216.96 ms e2e<br>*(55.25 MiB)* | **18.3×** comp<br>**17.9×** e2e |
| **`nlswork` Sys (`L=111`)** | **15.718 ms** comp / 18.60 ms e2e<br>*(11.17 MiB RSS)* | **13.871 ms** comp / 16.84 ms e2e<br>*(11.19 MiB)* | 16.087 ms comp / 18.65 ms e2e<br>*(11.19 MiB)* | 208.507 ms comp / 252.23 ms e2e<br>*(79.20 MiB)* | **13.3×** comp<br>**13.6×** e2e |
| **`nlswork` 8-Spec Sweep** | **55.707 ms** comp / 59.12 ms e2e<br>*(11.17 MiB RSS)* | **45.806 ms** comp / 48.76 ms e2e<br>*(11.19 MiB)* | 54.222 ms comp / 57.41 ms e2e<br>*(11.19 MiB)* | 1,190.562 ms comp / 1,236.77 ms e2e<br>*(92.94 MiB)* | **21.4×** comp<br>**20.9×** e2e |

**Honest takeaway:** On the compute-bound `nlswork` panels (`L = 97..111`, `G = 3,154..3,906`), hand-emitted `dist/xtabond2_arm64` beats scalar C `-O3` (`9.23 ms` vs `10.34 ms` on Diff; `15.72 ms` vs `16.09 ms` on Sys), beats Python NumPy by **`13.3×–23.1×`** (at **`5.4×–17.1×` lower peak RSS**), and beats StataNow 19.5 SE by **`7.2×–52.6×`**. When `clang -O3 -mcpu=native` is given our exact same `2×4` NEON register-blocked micro-architecture (`xtabond2_c_simd.c`), LLVM edges out our hand-emitted binary by **`9.6%–21.6%`** via inlining leaf `axpy`/`dot` helpers and out-of-order instruction scheduling.

---

## 2. Full 8-Specification `abdata` Sensitivity Sweep (Arellano–Bond 1991 & Blundell–Bond 1998)

Output directly from `./dist/xtabond2_arm64 data/abdata.bin sweep` (`N_diff = 611`, `N_lev = 751`, `G = 140` UK firms, `1976–1984`):

| Specification | Instruments `L` (`df`) | 1-Step $\hat{\alpha}_1$ (`SE1`) | 2-Step $\hat{\alpha}_1$ | Uncorrected `SE2` (Biased) | **Windmeijer (2005) `SE2_WC`** | Hansen $J$ | AR(1) $z$ (2-step) | AR(2) $z$ (2-step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Diff GMM, all lags** *(AB91 Table 4)* | `41` (`25`) | `0.686226` (`0.144594`) | **`0.628709`** | `0.090454` | **`0.193414`** | `31.3814` | `-2.1255` | `-0.3517` |
| **Diff GMM, `max_lag=4`** *(`maxldep(3)`)* | `31` (`15`) | `0.474620` (`0.252686`) | **`0.411867`** | `0.173333` | **`0.345745`** | `19.7683` | `-0.9231` | `+0.1751` |
| **Diff GMM, `max_lag=3`** *(`maxldep(2)`)* | `26` (`10`) | `0.391694` (`0.265351`) | **`0.376103`** | `0.177887` | **`0.369040`** | `16.8244` | `-0.7972` | `+0.0577` |
| **Diff GMM, collapsed** *(Roodman 2009)* | `21` (`5`) | `1.358438` (`0.365381`) | **`1.535147`** | `0.317020` | **`0.502597`** | `6.1774` | `-2.4745` | `-0.8255` |
| **System GMM, all lags** *(BB98 / `xtdpdsys`)* | `49` (`32`) | `0.914331` (`0.127166`) | **`0.968358`** | `0.054063` | **`0.147899`** | `39.0318` | `-3.3633` | `-0.8286` |
| **System GMM, `max_lag=4`** *(`maxldep(3)`)* | `39` (`22`) | `0.912809` (`0.146466`) | **`0.995563`** | `0.067374` | **`0.142770`** | `22.8607` | `-3.1995` | `-0.4384` |
| **System GMM, `max_lag=3`** *(`maxldep(2)`)* | `34` (`17`) | `0.901698` (`0.149268`) | **`0.971713`** | `0.083290` | **`0.171316`** | `19.5815` | `-3.0879` | `-0.5749` |
| **System GMM, collapsed** *(Roodman 2009)* | `23` (`6`) | `1.210603` (`0.293145`) | **`1.320387`** | `0.256384` | **`0.446570`** | `8.2451` | `-2.4069` | `-0.8546` |

Notice Windmeijer's classic empirical finding reproduced exactly: in 2-step Diff GMM, uncorrected standard errors (`0.0905`) understate true finite-sample uncertainty by more than **2×** relative to Windmeijer's WC-robust SE (`0.1934`), and in 2-step System GMM by **2.7×** (`0.0541` vs. `0.1479`).

---

## 3. 17-Digit Verification Against Live StataNow 19.5 SE

All outputs from `dist/xtabond2_arm64` are formatted to **17 significant digits** (`[-]d.dddddddddddddddde±dd`) using a pure-ARM64 formatter with explicit `nan`/`inf`/`-inf` guards. Verified against **355 exact statistics** captured live from StataNow 19.5 SE (`benchmarks/stata_xtabond2_oracle.do` -> `benchmarks/stata_oracle.json`):

- **`abdata` (6 Stata specs: Diff & Sys × `all`, `maxldep(3)`, `maxldep(2)`, 319 statistics)**: max absolute error **`6.65e-10`**, max relative error **`1.32e-09`** (on near-zero dummy `yr1984 = -0.00234` in `sys_lag4`).
- **`nlswork` (2 Stata specs: Diff & Sys, 36 statistics)**: max absolute error **`1.90e-10`**, max relative error **`2.65e-11`**.
- **Roodman (2009) `collapse` specs + Rank-Deficient Instrument Proliferation (`G = 30 < L = 41`)**: verified in `tests/test_parity.py` across all 4 engines (ARM64, SIMD C, Scalar C, Python NumPy `eigh` `pinv`), confirming exact rank recovery (`S1_RANK = 34`, `S2_RANK = 30`, `DF = 14`) and `< 1e-7` relative agreement when Cholesky drops into the NEON Cyclic Jacobi Moore–Penrose fallback.

| Key Verified Statistic | Live StataNow 19.5 SE | Raw ARM64+NEON (`32.4 KiB`) | Rel. Error |
|---|---:|---:|---:|
| `abdata` Diff 1-Step `L1.n` (`b1`) | `6.8622614802234600e-01` | `6.8622614802234600e-01` | `< 1e-13` |
| `abdata` Diff 2-Step `L1.n` (`b2`) | `6.2870885450652510e-01` | `6.2870885450651776e-01` | `1.17e-14` |
| `abdata` Diff 2-Step Windmeijer SE (`L1.n`) | `1.9341378654524993e-01` | `1.9341378654533452e-01` | `4.37e-13` |
| `abdata` Diff 2-Step Hansen $J$ (`df=25`) | `3.1381427662134683e+01` | `3.1381427662158296e+01` | `7.52e-13` |
| `abdata` Diff 2-Step AR(1) / AR(2) $z$ | `-2.125469443844351` / `-0.351658261337594` | `-2.125469443843960` / `-0.351658261338061` | `1.33e-12` |
| `abdata` System 2-Step `L1.n` (`b2`) | `9.6835762361448170e-01` | `9.6835762361817152e-01` | `3.81e-12` |
| `abdata` System 2-Step Windmeijer SE (`L1.n`) | `1.4789921986446600e-01` | `1.4789921987101966e-01` | `4.43e-11` |
| `abdata` System 2-Step Hansen $J$ (`df=32`) | `3.9031795437538790e+01` | `3.9031795437820056e+01` | `7.21e-12` |
| `nlswork` Diff 2-Step `L1.ln_wage` (`b2`) | `1.5866964659878930e-01` | `1.5866964659909644e-01` | `1.94e-12` |
| `nlswork` Sys 2-Step `L1.ln_wage` (`b2`) | `3.4540690838729926e-01` | `3.4540690838701728e-01` | `8.16e-13` |
| `nlswork` Sys 2-Step Windmeijer SE | `2.6946945078548626e-02` | `2.6946945078508988e-02` | `1.47e-12` |
| `nlswork` Sys 2-Step Hansen $J$ (`df=103`) | `1.9127684737505896e+02` | `1.9127684737486920e+02` | `9.92e-13` |

---

## 4. Algorithmic & Numerical Architecture

1. **General `XTB20001` Binary Payload**: Stores raw panel observations `(firm_id, time_idx, exog_ok, y_raw, X_exog)` with overflow-checked size verification, strict bounds (`0 <= firm_id < G`, `0 <= time_idx < T`), duplicate `(firm, time)` rejection, and IEEE-754 non-finite (`NaN`/`Inf`) rejection before the compute timer starts.
2. **2×4 Register-Blocked NEON FP64 SYRK (`_neon_syrk_2x4`)**: Stores per-firm moment vectors $U = [Z_i' \hat{e}_{1i}] \in \mathbb{R}^{G \times L_{\text{pad}}}$ and forms $S_2 = U' U$ (and Cholesky inverse $A^{-1} = M' M$) using 8 dedicated 128-bit `Q` vector accumulators (`v16..v23` = 16 FP64 lanes in registers), issuing 8 `fmla.2d` instructions per inner row step.
3. **8-Wide NEON `axpy` / `dot` + Integer Zero-Skip**: Vectorizes $Z_i' X_i$, $Z_i' H_i Z_i$, $A_{\text{proj}}$, Windmeijer $D_{\text{inner}}$, and AR(1)/AR(2) contractions across 4 `Q` vectors (8 FP64 lanes/iter) while fast-skipping exact zero blocks of sparse Arellano–Bond $Z_i$ via integer `ldr + cbz` before touching the FP pipeline.
4. **Cholesky Fast-Path + Unit-Stride NEON Cyclic Jacobi Fallback (`_sym_pinv`)**: Attempts Cholesky factorization ($L L'$) with scale-aware pivot guard `diag > 1e-13 * max_diag`, row-wise NEON triangular inversion $M = L^{-1}$, and `2×4` SYRK reconstruction $A^{-1} = M' M$. If any pivot is non-positive or ill-conditioned, automatically falls back to unit-stride NEON Givens Cyclic Jacobi (`fmul.2d`/`fmls.2d`/`fmla.2d` on contiguous rows of $A$ and $V^\top$) and Moore–Penrose pseudoinverse with `rcond = 1e-12`.

---

## 5. Inside the `33,147-Byte` Binary: Mach-O & Live NEON Disassembly

- **Binary**: `dist/xtabond2_arm64` — **`33,147 bytes` (`32.4 KiB`)** (`3,260` raw 32-bit ARM64 instructions, `656 B` rodata, inline SHA-256 `LC_CODE_SIGNATURE`).
- **Linkage & Symbol Hygiene**: `otool -L` links **only** `/usr/lib/libSystem.B.dylib`; `nm -u` exits `0` with **zero undefined symbols**; `codesign -vvv` reports `valid on disk` and `satisfies its Designated Requirement`.
- **Full-Disassembly Audit (`otool -tV`)**: **`0`** `mov *, xzr`, **`0`** `mov *, sp`, **`61`** FP64 NEON vector ALU instructions including **`28`** `fmla.2d`, **`43`** `eor.16b` vector clears, and **`37`** 128-bit `Q` load/store instructions.

Live excerpt from `otool -tV dist/xtabond2_arm64` (8-wide NEON `axpy` & `dot` inner loops):
```asm
00000001000021bc  fmla.2d  v0, v2, v4
00000001000021c0  fmla.2d  v1, v3, v4
00000001000021c4  fmla.2d  v6, v16, v4
00000001000021c8  fmla.2d  v7, v17, v4
00000001000021cc  stp      q0, q1, [x0], #0x20
00000001000021d0  stp      q6, q7, [x0], #0x20
00000001000021d4  sub      x2, x2, #0x8
00000001000021d8  b        0x1000021a4
```

---

## 6. Primary-Source Datasets & Provenance (`data/manifest.json`)

Both fixtures are pinned by byte size and SHA-256 in [`data/manifest.json`](data/manifest.json) and verified read-only in Gate 1 of [`scripts/verify.sh`](scripts/verify.sh):

1. **`data/abdata.csv` & `data/abdata.bin`** — UK Manufacturing Firms (`140` firms, `1,031` firm-years, `1976–1984`), downloaded verbatim from Stata's official public repository (`https://www.stata-press.com/data/r18/abdata.dta`).
   - *Citations:* Arellano & Bond (1991, *Review of Economic Studies* 58(2): 277–297); Blundell & Bond (1998, *Journal of Econometrics* 87(1): 115–143); Windmeijer (2005, *Journal of Econometrics* 126(1): 25–51); Roodman (2009, *Stata Journal* 9(1): 86–136).
2. **`data/nlswork.bin`** — National Longitudinal Survey of Young Women (`4,699` women, `28,101` complete person-waves across `15` waves, `1968–1988`), downloaded verbatim from `https://www.stata-press.com/data/r18/nlswork.dta`.

---

## 7. Honest Scope, Econometric & Numerical Caveats

1. **Instrument Proliferation & Singular Weight Matrices**: When instrument count $L$ approaches or exceeds the cluster count $G$, the two-step cluster meat matrix $S_2 = \sum_i (Z_i' e_{1i})(Z_i' e_{1i})'$ becomes rank-deficient ($\text{rank}(S_2) \le G$). While our Jacobi Moore–Penrose `pinv()` computes an exact generalized inverse and accurately reports `S2_RANK` and `DF = S2_RANK - K`, Hansen's $J$ test loses power under instrument proliferation (Roodman 2009). Always inspect `L` vs. `N_FIRMS` and compare lag-truncated and `collapse` specifications.
2. **Stata `xtabond`/`xtdpdsys` vs. Roodman `xtabond2` Conventions**: Our System GMM `H_i` matrix uses Stata `xtdpdsys`'s block-diagonal default (`h(2)` in `xtabond2`: tridiagonal `[2,-1;-1,2]` on differenced rows, $I$ on level rows, zero cross-blocks) and strictly exogenous controls in the differenced equation (`iv(..., eq(diff))`). Forward orthogonal deviations (`orthogonal`), endogenous/predetermined non-$y$ covariates, small-sample $t$/$F$ adjustments (`small`), and Windmeijer's `h(3)` off-diagonal cross-blocks are outside this `32.4 KiB` kernel's scope.
3. **Mach-O Linkage & Timer Resolution**: macOS Apple Silicon requires `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` for XNU binary launch, though `dist/xtabond2_arm64` imports `0` symbols from it (`nm -u` is empty) and invokes XNU directly via `svc #0x80`. Hardware compute timing uses `CNTVCT_EL0` / `CNTFRQ_EL0`, which ticks at **24 MHz** (`41.67 ns` resolution) on Apple Silicon.
4. **Single-Core vs. LLVM NEON C**: `dist/xtabond2_arm64` is single-threaded and trails `clang -O3` matched NEON C (`xtabond2_c_simd.c`) by `9.6%–21.6%` on the largest sweeps because LLVM inlines leaf vector helpers and schedules across loop boundaries. Its value proposition is a **zero-compiler, zero-libc, `32.4 KiB` standalone executable** with exact StataNow 19.5 SE parity.

---

## 8. Reproduce Everything Locally

```bash
# Run all 6 local verification gates (manifest SHA-256, emit binary + codesign/nm,
# compile scalar & SIMD C baselines, ruff lint, 15 pytest tests, cost-guard)
./scripts/verify.sh

# Run individual specifications or the full 8-specification sweep
./dist/xtabond2_arm64 data/abdata.bin diff
./dist/xtabond2_arm64 data/abdata.bin sys
./dist/xtabond2_arm64 data/abdata.bin sweep
./dist/xtabond2_arm64 data/nlswork.bin sys

# Re-run interleaved 4-way benchmarks and regenerate assets/xtabond2_benchmark.png
PYTHONPATH=. uv run --with numpy,matplotlib python3 benchmarks/run_benchmarks.py
```
