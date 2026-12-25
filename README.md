<div align="center">

# xtabond2-silicon

**Arellano–Bond (1991) Difference GMM, Blundell–Bond (1998) System GMM, Windmeijer (2005) Finite-Sample SE Correction, Hansen $J$, Arellano–Bond AR(1)/AR(2) & Roodman (2009) Collapse Sweeps in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`/`libm` Imports, `32.4 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-33147-byte-binary-mach-o--live-neon-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-32.4%20KiB%20(3%2C844%20instrs)-C78B2B?style=flat-square)](#5-inside-the-33147-byte-binary-mach-o--live-neon-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%2019.5%20SE-355%20stats%20%E2%89%A49.92e--10-1E2924?style=flat-square)](#3-verification-against-live-statanow-195-se)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20SE-7.2%C3%97%20to%2052.6%C3%97%20Compute-B84A39?style=flat-square)](#1-headline-benchmarks-compute-only-end-to-end--peak-rss)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![xtabond2-silicon](assets/header.jpg)

</div>

**What happens when you compile dynamic panel-data GMM econometrics (`xtabond` / `xtdpdsys` / `xtabond2`) straight from mathematical specification to raw 32-bit Apple Silicon ARM64 + 128-bit NEON machine code?**

No Stata (`2.5+ GiB`). No Python / NumPy / SciPy. No `clang`, `as`, `ld`, `codesign`, or `libc`/`libm` function calls (`otool -L` links only `/usr/lib/libSystem.B.dylib` for XNU Mach-O loading; `nm -u` exits `0` with `0` undefined symbols). Just **one `33,147-byte` (`32.4 KiB`) standalone ad-hoc signed macOS ARM64 Mach-O executable** (`dist/xtabond2_arm64`, `3,844` raw AArch64 instructions, `210` FP64 NEON arithmetic opcodes including `151` `fmla.2d` plus `2` `dup.2d` broadcasts, `0` `mov *, xzr`, `0` `mov *, sp`, direct XNU `svc #0x80` syscalls, and hardware `CNTVCT_EL0` timing) that assembles and estimates the full dynamic panel suite directly from raw panel observations:

- **On-the-fly First-Differenced & System Stacked Equation Assembly**: Builds $\Delta y_i, \Delta X_i$, stacked level equations $(y_i, X_i)$, Arellano–Bond block-diagonal GMM lag matrices $Z_i$, arbitrary `max_lag` truncations, and **Roodman (2009) collapsed instrument blocks** inside the binary.
- **1-Step Robust GMM & 2-Step Optimal GMM**: Exact first-difference covariance weighting $H_i$ (tridiagonal `[2, -1; -1, 2]` on differenced rows, $I$ on level rows matching Stata `xtabond` / `xtdpdsys`) and cluster-robust optimal weight matrix $W_2 = (\sum_i Z_i' \hat{e}_{1i}\hat{e}_{1i}' Z_i)^+$.
- **Scale-Invariant Equilibrated Cholesky Fast-Path + Checked NEON Cyclic Jacobi Fallback**: Applies diagonal equilibration $\tilde{A} = D A D$ ($D_{ii} = |A_{ii}|^{-1/2}$) so estimates are invariant to arbitrary regressor rescaling; runs $O(L^3/3)$ NEON Cholesky + `2×4` SYRK inverse verified by pivot (`> 1e-12`) and condition bound ($\operatorname{tr}(\tilde{A}^{-1}) \cdot n < 10^{12}$), falling back to unit-stride NEON Cyclic Jacobi (`rcond = 1e-12`) with explicit 60-sweep convergence verification (exits with code `5` on non-convergence).
- **Windmeijer (2005) Finite-Sample Corrected 2-Step Variance–Covariance Matrix**: Computes $V_W = V_2 + D V_2 + V_2 D' + D V_1 D'$ alongside uncorrected 2-step SEs ($V_2$) and 1-step cluster-robust SEs ($V_1$), reporting `nan` (never `0`) if any variance diagonal is non-positive or non-finite.
- **Hansen $J$ Overidentification Test & Arellano–Bond AR(1)/AR(2) Serial Correlation Tests**: Prints instrument count `L`, numerical ranks `S1_RANK`/`S2_RANK`, overidentifying `DF`, Hansen $J = (Z' \hat{e}_2)' W_2 (Z' \hat{e}_2)$, and both 1-step and 2-step Windmeijer-corrected AR(1)/AR(2) $z$-statistics.
- **Built-In 8-Specification Sensitivity Sweep (`sweep` mode)**: Runs Difference GMM and System GMM across `{all lags, max_lag=4, max_lag=3, collapsed}` in a single invocation.

![Instrument Proliferation & Benchmark Chart](assets/xtabond2_benchmark.png)

---

## 1. Headline Benchmarks (Compute-Only, End-to-End & Peak RSS)

Benchmarked on two primary-source public labor-economics panels with **aligned compute timer boundaries** across ARM64, both C baselines, and Python: file `mmap`, header validation (`T >= P + 2`, overflow-checked payload size), bounds & IEEE-754 finiteness validation, and single anonymous workspace `mmap` happen *before* `t_start`, while grid unpacking and duplicate `(firm, time)` detection run *inside* the compute timer in all four engines:

1. **Arellano & Bond (1991, *REStud*) UK Manufacturing Firms (`abdata`)**: `1,031` firm-year observations across `140` firms (`1976–1984`); canonical AR(2) labor demand equation `n ~ L(1/2).n + L(0/1).w + L(0/2).(k ys) + yr1979..yr1984` (`611` diff obs, `751` level obs, `L = 21..49`).
2. **National Longitudinal Survey of Young Women (`nlswork`, 1968–1988)**: `28,101` complete person-wave observations across `4,699` women over `15` unevenly spaced survey waves mapped to consecutive wave index `0..14` (`egen wave = group(year)` in Stata); dynamic wage equation `ln_wage ~ L1.ln_wage + age + age^2 + ttl_exp + ttl_exp^2 + tenure + tenure^2` (`13,995` diff obs across `3,154` women, `19,474` level obs across `3,906` women, `L = 97` Diff / `111` Sys).

### Panel A: Same-Machine Apple M4 Comparison vs. Live StataNow 19.5 SE (`benchmarks/results_m4_stata.json`)

**Timing protocol note:** StataNow 19.5 SE timings in `benchmarks/results_m4_stata.json` come from `benchmarks/stata_xtabond2_oracle.do`, which averages **5 sequential reps** (`abdata` Diff & Sys) and **3 sequential reps** (`abdata` 6-spec sweep, `nlswork` Diff & Sys) via Stata's `timer` — they are **not** interleaved with the native binaries, and no automated harness regenerates `results_m4_stata.json` on hosts without a Stata license. The M4 native columns below are the same-machine capture taken alongside Stata on M4 (pre-equilibration / pre-triangular scalar C); see Panel B for the fresh post-remediation interleaved Apple M5 Max (macOS arm64) matrix with triangular scalar C.

| Workload (Apple M4, macOS arm64) | Raw ARM64+NEON | NEON C (`-O3`) | Scalar C (`-O3`) | StataNow 19.5 SE (`xtabond`/`xtdpdsys`) | ARM64 vs. StataNow |
|---|---:|---:|---:|---:|---:|
| **`abdata` Diff GMM** (`N=611, L=41`)* | **0.289 ms** | 0.306 ms | 0.310 ms | 15.20 ms (5-rep mean) | **52.6×** |
| **`abdata` System GMM** (`N=751, L=49`)* | **0.571 ms** | 0.490 ms | 0.482 ms | 12.60 ms (5-rep mean) | **22.1×** |
| **`abdata` Sensitivity Sweep** (`8` specs vs. `6` in Stata) | **2.571 ms** | 2.213 ms | 2.306 ms | 70.67 ms (3-rep mean) | **27.5×** |
| **`nlswork` Diff GMM** (`N=13,995, G=3,154, L=97`) | **11.555 ms** | 10.544 ms | 12.652 ms | 135.33 ms (3-rep mean) | **11.7×** |
| **`nlswork` System GMM** (`N=19,474, G=3,906, L=111`) | **20.528 ms** | 17.994 ms | 21.212 ms | 147.67 ms (3-rep mean) | **7.2×** |
| **`nlswork` 8-Spec Sweep** *(not timed in Stata)* | **68.550 ms** | 57.796 ms | 66.586 ms | — | — |

*\*Note: Each single ARM64/C run computes 1-step robust + 2-step Windmeijer + 2-step uncorrected + Hansen J + 1-step & 2-step AR(1)/AR(2) in one pass, whereas StataNow SE timings measure only a single `twostep vce(robust)` call (excluding `estat abond` and the separate uncorrected call required for `estat sargan`).*

### Panel B: Fresh Interleaved 4-Way Matrix on Apple M5 Max (macOS arm64) (`benchmarks/results_apple_m5.json`, 1 warm-up + 7 rotated interleaved trials)

Both C baselines use identical equilibrated Cholesky/Jacobi math and triangular `S2 = U'U` and `M'M` loops (`clang -O3 -mcpu=native`; Clang auto-vectorization is enabled by default under `-O3` for Scalar C):

| Workload (Apple M5 Max (macOS arm64)) | Raw ARM64+NEON<br>(`32.4 KiB`) | NEON-Intrinsics C<br>(`-O3 -mcpu=native`) | Scalar C (triangular)<br>(`-O3 -mcpu=native`) | Python NumPy<br>(Apple Accelerate) | ARM64 vs. Python | ARM64 vs. Scalar C |
|---|---:|---:|---:|---:|---:|---:|
| **`abdata` Diff (`L=41`)** | **0.196 ms** comp / 3.22 ms e2e<br>*(2.14 MiB RSS)* | **0.223 ms** comp / 2.84 ms e2e<br>*(2.17 MiB)* | 0.216 ms comp / 2.71 ms e2e<br>*(2.16 MiB)* | 5.881 ms comp / 47.99 ms e2e<br>*(31.16 MiB)* | **29.9×** comp<br>**14.9×** e2e | `-8.9%` |
| **`abdata` Sys (`L=49`)** | **0.323 ms** comp / 3.38 ms e2e<br>*(2.14 MiB RSS)* | **0.346 ms** comp / 3.00 ms e2e<br>*(2.17 MiB)* | 0.325 ms comp / 2.82 ms e2e<br>*(2.16 MiB)* | 6.833 ms comp / 48.88 ms e2e<br>*(31.81 MiB)* | **21.2×** comp<br>**14.5×** e2e | `-0.6%` |
| **`abdata` 8-Spec Sweep** | **1.386 ms** comp / 5.80 ms e2e<br>*(2.14 MiB RSS)* | **1.558 ms** comp / 4.55 ms e2e<br>*(2.17 MiB)* | 1.532 ms comp / 4.28 ms e2e<br>*(2.16 MiB)* | 43.659 ms comp / 86.71 ms e2e<br>*(33.61 MiB)* | **31.5×** comp<br>**14.9×** e2e | `-9.6%` |
| **`nlswork` Diff (`L=97`)** | **7.215 ms** comp / 10.59 ms e2e<br>*(10.36 MiB RSS)* | **7.529 ms** comp / 10.66 ms e2e<br>*(10.39 MiB)* | 7.860 ms comp / 10.77 ms e2e<br>*(10.39 MiB)* | 148.580 ms comp / 192.56 ms e2e<br>*(55.66 MiB)* | **20.6×** comp<br>**18.2×** e2e | `-8.2%` |
| **`nlswork` Sys (`L=111`)** | **13.538 ms** comp / 17.02 ms e2e<br>*(11.34 MiB RSS)* | **13.337 ms** comp / 16.56 ms e2e<br>*(11.38 MiB)* | 13.266 ms comp / 16.31 ms e2e<br>*(11.38 MiB)* | 200.010 ms comp / 243.73 ms e2e<br>*(79.75 MiB)* | **14.8×** comp<br>**14.3×** e2e | `+2.0%` |
| **`nlswork` 8-Spec Sweep** | **40.954 ms** comp / 44.70 ms e2e<br>*(11.34 MiB RSS)* | **41.911 ms** comp / 45.21 ms e2e<br>*(11.38 MiB)* | 43.197 ms comp / 46.22 ms e2e<br>*(11.38 MiB)* | 1,073.112 ms comp / 1,115.03 ms e2e<br>*(93.19 MiB)* | **26.2×** comp<br>**24.9×** e2e | `-5.2%` |

**Honest takeaway:** On Apple M5 Max (macOS arm64) with algorithmic parity restored (triangular `S2 = U'U` and `M'M` in Scalar C, strict IEEE-754 `-O3 -mcpu=native` with zero `-ffast-math`) and after fixing Apple Silicon assembly handicaps (`44` `eor.16b` false-dependency clears -> `movi.2d #0`, by-element `fmla.2d`, bottom-tested loops, hoisted `HZ_i`, and inlined Pass 1/2/3 `axpy`/`dot`), hand-emitted `dist/xtabond2_arm64` beats Python NumPy by **`14.8×–31.5×`** compute-only (at **`5.4×–15.7×` lower peak RSS**), beats StataNow 19.5 SE on M4 by **`7.2×–52.6×`**, and **beats matched NEON-C and auto-vectorized Scalar-C on 5 of 6 workloads** (`0.985×–1.135×` vs NEON-C; primary `nlswork` 8-spec sweep **`40.954 ms`** vs **`41.911 ms`**, **`1.023×`**), trailing only slightly on `nlswork` Sys (`13.538 ms` vs `13.337 ms`, `0.985×`); see [Section 7 (Where We Lose)](#7-scope-limitations--where-we-lose) for the full disclosure.

---

## 2. Full 8-Specification `abdata` Sensitivity Sweep (Arellano–Bond 1991 & Blundell–Bond 1998)

Generated directly from `./dist/xtabond2_arm64 data/abdata.bin sweep` (`N_diff = 611`, `N_lev = 751`, `G = 140` UK firms, `1976–1984`):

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

Notice Windmeijer's (2005) empirical finite-sample correction reproduced numerically: in 2-step Diff GMM, Windmeijer's WC-robust SE (`0.1934`) is **2.14×** the uncorrected 2-step asymptotic SE (`0.0905`), and in 2-step System GMM **2.74×** (`0.1479` vs. `0.0541`).

---

## 3. Verification Against Live StataNow 19.5 SE

All outputs from `dist/xtabond2_arm64` are printed in 17-significant-digit scientific notation (`[-]d.dddddddddddddddde±dd`) with explicit `nan`/`inf`/`-inf` guards. Note on printer rounding: the pure-ARM64 formatter scales mantissas in FP64 (`silicon/kernel_xtabond2.py`), so the 17th printed digit is not guaranteed correctly rounded to 0.5 ULP and can differ by up to a few units in the last digit from canonical IEEE-754 shortest formatting.

Verified against all **355 statistics** captured live from StataNow 19.5 SE (`benchmarks/stata_xtabond2_oracle.do` -> `benchmarks/stata_oracle.json`) using **true relative error** $|\hat{x} - x| / |x|$ (plus exact integer matches on `N`, `Ng`, `L`, and `DF`):

- **`abdata` (6 Stata specs: Diff & Sys × `all`, `maxldep(3)`, `maxldep(2)`, 319 statistics)**: max absolute error **`2.24e-10`** (`sys_lag3 HANSEN_J`), max true relative error **`9.92e-10`** (on near-zero year dummy `sys_lag3 B2_14 = 0.00289`).
- **`nlswork` (2 Stata specs: Diff & Sys, 36 statistics)**: max absolute error **`6.68e-11`** (`sys_all HANSEN_J`), max true relative error **`2.23e-11`** (`sys_all B2_1`).
- **Roodman (2009) `collapse` specs, `100,000×` column rescaling invariance, and Rank-Deficient Instrument Proliferation (`G = 30 < L = 41`)**: verified in `tests/test_parity.py` across all 4 engines (ARM64, SIMD C, Scalar C, Python NumPy `eigh` `pinv`), confirming `S1_RANK = 34`, `S2_RANK = 30`, `DF = 14`, `< 1e-7` true relative agreement across all statistics under Jacobi fallback, and `< 1e-10` invariance under `100,000×` exogenous column rescaling.

| Key Verified Statistic | Live StataNow 19.5 SE | Raw ARM64+NEON (`32.4 KiB`, live) | True Rel. Error |
|---|---:|---:|---:|
| `abdata` Diff 1-Step `L1.n` (`b1`) | `6.8622614802234616e-01` | `6.8622614802225176e-01` | `1.38e-13` |
| `abdata` Diff 2-Step `L1.n` (`b2`) | `6.2870885450652514e-01` | `6.2870885450652248e-01` | `4.24e-15` |
| `abdata` Diff 2-Step Windmeijer SE (`L1.n`) | `1.9341378654524993e-01` | `1.9341378654527056e-01` | `1.07e-13` |
| `abdata` Diff 2-Step Hansen $J$ (`df=25`) | `3.1381427662134683e+01` | `3.1381427662150708e+01` | `5.11e-13` |
| `abdata` Diff 2-Step AR(1) $z$ | `-2.1254694438443509e+00` | `-2.1254694438442120e+00` | `6.54e-14` |
| `abdata` Diff 2-Step AR(2) $z$ | `-3.5165826133759409e-01` | `-3.5165826133781728e-01` | `6.35e-13` |
| `abdata` System 2-Step `L1.n` (`b2`) | `9.6835762361448174e-01` | `9.6835762361580896e-01` | `1.37e-12` |
| `abdata` System 2-Step Windmeijer SE (`L1.n`) | `1.4789921986446600e-01` | `1.4789921986441206e-01` | `3.65e-13` |
| `abdata` System 2-Step Hansen $J$ (`df=32`) | `3.9031795437538790e+01` | `3.9031795437469120e+01` | `1.78e-12` |
| `nlswork` Diff 2-Step `L1.ln_wage` (`b2`) | `1.5866964659878929e-01` | `1.5866964659878292e-01` | `4.02e-14` |
| `nlswork` Sys 2-Step `L1.ln_wage` (`b2`) | `3.4540690838729926e-01` | `3.4540690838721068e-01` | `2.56e-13` |
| `nlswork` Sys 2-Step Windmeijer SE (`L1.ln_wage`) | `2.6946945078548626e-02` | `2.6946945078540284e-02` | `3.10e-13` |
| `nlswork` Sys 2-Step Hansen $J$ (`df=103`) | `1.9127684737505896e+02` | `1.9127684737499216e+02` | `3.49e-13` |

---

## 4. Algorithmic & Numerical Architecture

1. **General `XTB20001` Binary Payload**: Stores raw panel observations `(firm_id, time_idx, exog_ok, y_raw, X_exog)`. Header validation (`G >= 2`, `4 <= T <= 32`, `1 <= P <= 4`, `T >= P + 2`, `1 <= K_exog <= 64`, overflow-checked payload byte size), bounds (`0 <= firm_id < G`, `0 <= time_idx < T`), IEEE-754 non-finite rejection, and anonymous workspace `mmap` run *before* `t_start`. Unpacking into per-firm grids and rejecting duplicate `(firm, time)` pairs run *inside* the compute timer identically across all four engines.
2. **2×4 Register-Blocked NEON FP64 SYRK (`_neon_syrk_2x4`)**: Stores per-firm moment vectors $U = [Z_i' \hat{e}_{1i}] \in \mathbb{R}^{G \times L_{\text{pad}}}$ and forms $S_2 = U' U$ (and equilibrated Cholesky inverse $\tilde{A}^{-1} = M' M$) using 8 dedicated 128-bit `Q` vector accumulators (`v16..v23` = 16 FP64 lanes in registers), issuing 8 `fmla.2d` instructions per inner row step.
3. **8-Wide NEON `axpy` / `dot` + Integer Zero-Skip**: Vectorizes $Z_i' X_i$, $Z_i' H_i Z_i$, $A_{\text{proj}}$, Windmeijer $D_{\text{inner}}$, and AR(1)/AR(2) contractions across 4 `Q` vectors (8 FP64 lanes/iter in ARM64; 4 FP64 lanes/iter in `xtabond2_c_simd.c`) while fast-skipping exact zero blocks of sparse Arellano–Bond $Z_i$ via integer `ldr + cbz` before touching the FP pipeline.
4. **Equilibrated Cholesky Fast-Path + Checked NEON Cyclic Jacobi Fallback (`_sym_pinv`)**: Equilibrates $A$ via $D_{ii} = |A_{ii}|^{-1/2}$ ($0$ where $A_{ii} = 0$) so $\tilde{A} = D A D$ has unit positive diagonal and is invariant to arbitrary positive regressor scaling. Attempts Cholesky ($L L'$) with pivot guard `diag > 1e-12`, row-wise NEON inversion $M = L^{-1}$, `2×4` SYRK $\tilde{A}^{-1} = M' M$, and unified condition bound $\operatorname{tr}(\tilde{A}^{-1}) \cdot n < 10^{12}$ (which mathematically guarantees $\lambda_{\min}(\tilde{A}) > 10^{-12} \lambda_{\max}(\tilde{A})$). Any failure drops into unit-stride NEON Givens Cyclic Jacobi (`rcond = 1e-12`) with explicit 60-sweep convergence verification (returning `-1` / exit code `5` if off-diagonal max exceeds `1e-15 * scale_eq` after 60 sweeps).

---

## 5. Inside the `33,147-Byte` Binary: Mach-O & Live NEON Disassembly

- **Binary**: `dist/xtabond2_arm64` — **`33,147 bytes` (`32.4 KiB`)** (`3,844` raw 32-bit ARM64 instructions, `656 B` rodata, inline SHA-256 `LC_CODE_SIGNATURE`).
- **Linkage & Symbol Hygiene**: `otool -L` links **only** `/usr/lib/libSystem.B.dylib`; `nm -u` exits `0` with **zero undefined symbols**; `codesign -vvv` reports `valid on disk` and `satisfies its Designated Requirement`.
- **Full-Disassembly Audit (`otool -tV`)**: **`0`** `mov *, xzr`, **`0`** `mov *, sp`, **`210`** FP64 NEON vector arithmetic instructions (including **`151`** `fmla.2d`) plus **`2`** `dup.2d` broadcasts (`212` total FP64 NEON vector ops), **`57`** `movi.2d` zero-idiom clears (**`0`** `eor.16b`), and **`243`** 128-bit `Q`-register load/store instructions (`ldp`/`stp`/`ldr`/`str`).

Live excerpt from `otool -tV dist/xtabond2_arm64` (8-wide NEON `axpy` inner loop):
```asm
0000000100002214  fmla.2d  v0, v2, v4[0]
0000000100002218  fmla.2d  v1, v3, v4[0]
000000010000221c  fmla.2d  v6, v16, v4[0]
0000000100002220  fmla.2d  v7, v17, v4[0]
0000000100002224  stp  q0, q1, [x0], #0x20
0000000100002228  stp  q6, q7, [x0], #0x20
000000010000222c  subs  x2, x2, #0x8
0000000100002230  b.hs  0x100002204
```

---

## 6. Primary-Source Datasets & Provenance (`data/manifest.json`)

Both raw upstream `.dta` files are downloaded verbatim from Stata Press and verified against pinned byte sizes and SHA-256 hashes under `raw_sources` in [`data/manifest.json`](data/manifest.json). The committed fixtures (`data/abdata.csv`, `data/abdata.bin`, `data/nlswork.bin`) are **deterministically derived** from those raw `.dta` files by [`scripts/build_data.py`](scripts/build_data.py) (which verifies every raw and derived hash read-only by default and never overwrites `data/manifest.json` unless passed `--update-manifest`), and are verified read-only in Gate 1 of [`scripts/verify.sh`](scripts/verify.sh):

1. **`data/abdata.csv` & `data/abdata.bin`** (derived from `https://www.stata-press.com/data/r18/abdata.dta`, SHA-256 `9c8e04da…96fe53`) — UK Manufacturing Firms (`140` firms, `1,031` firm-years, `1976–1984`).
   - *Citations:* Arellano & Bond (1991, *Review of Economic Studies* 58(2): 277–297); Blundell & Bond (1998, *Journal of Econometrics* 87(1): 115–143); Windmeijer (2005, *Journal of Econometrics* 126(1): 25–51); Roodman (2009, *Stata Journal* 9(1): 86–136).
2. **`data/nlswork.bin`** (derived from `https://www.stata-press.com/data/r18/nlswork.dta`, SHA-256 `fa0c8a88…0b98b`) — National Longitudinal Survey of Young Women (`4,699` women, `28,101` complete person-waves across `15` unevenly spaced survey waves, `1968–1988`, mapped to wave index `0..14`).

---

## 7. Scope, Limitations & Where We Lose

### Where We Lose (Full Disclosure)
1. **Against NEON-Intrinsics C (`xtabond2_c_simd.c`, `-O3 -mcpu=native`)**: On Apple M5 Max (macOS arm64), after remediating the Apple Silicon assembly handicaps (`eor.16b` -> `movi.2d`, by-element `fmla.2d`, bottom-tested loops, hoisted `HZ_i`, and inlined Pass 1/2/3 `axpy`/`dot`), hand-emitted `dist/xtabond2_arm64` now beats NEON-C on **5 of 6 workloads** (`0.985×–1.135×`, including `40.954` vs `41.911 ms`, `1.023×` on `nlswork_sweep`), trailing narrowly only on `nlswork_sys` (13.538 vs 13.337 ms, 0.985×). On the earlier Apple M4 capture (pre-remediation), ARM64 trailed NEON-C on 5 of 6 workloads.
2. **Against Triangular Scalar C (`xtabond2_c.c`, `-O3 -mcpu=native`)**: Hand-emitted ARM64 now beats auto-vectorized Scalar C on **5 of 6 workloads**, trailing narrowly only on `nlswork_sys` (13.538 vs 13.266 ms, +2.0%). On the earlier Apple M4 capture (pre-remediation), ARM64 lost to Scalar C on `abdata_sys`, `abdata_sweep`, and `nlswork_sweep`.
3. **End-to-End Startup Overhead**: On sub-millisecond `abdata` runs, ARM64's e2e time (`3.22 ms`) trails both C binaries (`2.71–2.84 ms`) by ~`0.4–0.5 ms`, and our kernel is single-threaded. Its value proposition is a **zero-compiler, zero-libc, `32.4 KiB` standalone executable** achieving `< 1e-9` true relative agreement with StataNow 19.5 SE while outperforming Python NumPy (`14.8×–31.5×`) and StataNow SE (`7.2×–52.6×`).

### Econometric & Numerical Limitations
1. **Instrument Proliferation, Weak Instruments & Hansen $J$ Under Rank Reduction**: Difference GMM suffers from weak-instrument bias when persistence $\alpha_1 \to 1$. Conversely, when instrument count $L$ approaches or exceeds cluster count $G$, $S_2 = \sum_i (Z_i' e_{1i})(Z_i' e_{1i})'$ becomes rank-deficient ($\operatorname{rank}(S_2) \le G$). While our equilibrated Cyclic Jacobi pseudoinverse accurately reports `S2_RANK` and `DF = S2_RANK - K`, Hansen's $J$ test loses power under instrument proliferation (Roodman 2009), and its asymptotic $\chi^2_{\text{df}}$ reference distribution requires qualification under numerical rank reduction. Always inspect `L` vs. `N_FIRMS` and compare lag-truncated and `collapse` specifications.
2. **System GMM Initial-Conditions Restriction**: Blundell–Bond (1998) System GMM relies on mean stationarity ($E[\Delta y_{i,t-1} \mu_i] = 0$), which can fail if units are far from long-run steady state; Difference-in-Hansen diagnostics on the level instruments are outside this kernel's current output.
3. **Windmeijer SE Ratios & Identification**: Observing that Windmeijer's WC-robust SEs are `2.14×`–`2.74×` larger than uncorrected 2-step SEs reproduces Windmeijer's (2005) bias correction formula; it does not establish true finite-sample coverage without Monte Carlo evaluation. Likewise, numerical agreement with StataNow 19.5 SE establishes computational parity for the tested specifications, not causal validity of the underlying empirical equations.
4. **Irregular Wave Spacing in `nlswork`**: The NLSW 1968–1988 panel spans 15 unevenly spaced calendar survey years (1- to 3-year gaps). Both `scripts/build_data.py` and `benchmarks/stata_xtabond2_oracle.do` map these to consecutive survey-wave indices `0..14` (`egen wave = group(year); xtset idcode wave`), treating one wave as one lag — a benchmark convention rather than equal calendar-year spacing.
5. **Stata `xtabond`/`xtdpdsys` vs. Roodman `xtabond2` Scope**: Our System GMM `H_i` matrix uses Stata `xtdpdsys`'s block-diagonal default (`h(2)` in `xtabond2`: tridiagonal `[2,-1;-1,2]` on differenced rows, $I$ on level rows, zero cross-blocks) and strictly exogenous controls in the differenced equation (`iv(..., eq(diff))`). Forward orthogonal deviations (`orthogonal`), endogenous/predetermined non-$y$ covariates, small-sample $t$/$F$ adjustments (`small`), and Windmeijer's `h(3)` off-diagonal cross-blocks are outside this `32.4 KiB` kernel's scope.
6. **Mach-O Linkage & Timer Resolution**: macOS Apple Silicon requires `/usr/lib/libSystem.B.dylib` in `LC_LOAD_DYLIB` for XNU binary launch, though `dist/xtabond2_arm64` imports `0` symbols from it (`nm -u` is empty) and invokes XNU directly via `svc #0x80`. Hardware compute timing uses `CNTVCT_EL0` / `CNTFRQ_EL0`, ticking at **24 MHz** (`41.67 ns` resolution) on Apple Silicon.

---

## 8. Reproduce Everything Locally

```bash
# Run all 6 local verification gates (manifest SHA-256, emit binary + codesign/nm,
# compile scalar & SIMD C baselines, ruff lint, README live-sync check, pytest, zero-workflow check)
./scripts/verify.sh

# Run individual specifications or the full 8-specification sweep
./dist/xtabond2_arm64 data/abdata.bin diff
./dist/xtabond2_arm64 data/abdata.bin sys
./dist/xtabond2_arm64 data/abdata.bin sweep
./dist/xtabond2_arm64 data/nlswork.bin sys

# Re-run interleaved 4-way benchmarks and regenerate assets/xtabond2_benchmark.png
PYTHONPATH=. uv run --extra bench --frozen python3 benchmarks/run_benchmarks.py

# Regenerate README.md directly from live binary output and benchmark receipts
python3 scripts/sync_readme.py --write
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (xtabond2-silicon):** **Tie (`1.02×` vs matched NEON-C / LLVM; `1.05×` vs Scalar-C) — Rust / C (LLVM) with explicit NEON intrinsics remains the pragmatic production choice.** Once the Apple Silicon assembly handicaps (`44` `eor.16b` false-dependency clears, `dup.2d` inside SYRK/AXPY, top-tested branches, unhoisted `HZ_i`, and uninlined Pass 1/2/3 `axpy`/`dot`) are fixed, raw ARM64+NEON reaches clean parity (`40.95 ms` vs `41.91 ms` NEON-C on `nlswork` 8-spec sweep, and `1.04×–1.13×` on smaller workloads) while delivering `26.2×` over Python. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C captures ~98% of the native speedup with compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native`, auto-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`nlswork 8-Spec Diff/Sys GMM + Windmeijer SEs`) | **`40.95 ms`** (`1.00×`) | `41.91 ms` (**`1.02×`**) | `43.20 ms` (`1.05×`) | 1,073.1 ms (`26.2×` vs Python NumPy/Accelerate) |
| **Binary Footprint & Imports** | **`33,147 B`**, `512` NEON/Q ops, **`0` libc/libm imports** | `51,024 B` (`clang`/LLVM; same backend as `rustc`) | `50,856 B` (`libc`/`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Value (`nlswork` 8-Spec Sweep, Primary Workload) |
| :--- | :--- |
| **`arm64_ms`** | **`40.954 ms`** (live M5 Max median, 7 rotated interleaved trials; pre-fix M5 Max baseline: `49.717 ms`) |
| **`fair_c_ms`** | **`41.911 ms`** (`xtabond2_c_simd`, Apple clang 21.0.0 `-O3 -mcpu=native`, strict IEEE-754; Scalar C: `43.197 ms`) |
| **`live_ratio`** | **`1.023×`** (`fair_c_ms / arm64_ms`; across all 6 workloads: `0.985×–1.135×` vs NEON-C) |
| **`prior_ratio`** | **`0.858×`** (prior M5 README `43.936 / 51.198`; pre-fix live M5 Max: `0.861×`) |
| **`asm_handicap_found`** | **`Yes`** — `44` `eor.16b` zero-idiom false dependencies replaced with `movi.2d #0`; `dup.2d` inside SYRK/AXPY replaced with by-element `fmla.2d` + 128-bit `ldr q0` row-pair load; top-tested 2-branch loops converted to bottom-tested `subs`+branch; `has_prev`/`has_next` branches hoisted out of `HZ_i`; hot Pass 1/2/3 `axpy`/`dot` & `_assemble_firm` hoisted/inlined (same `33,147 B` binary, `0` `eor.16b`, `57` `movi.2d`, `151` `fmla.2d`) |
| **`c_ffast_math_check`** | **`PASS`** — benchmarked C binaries (`build/xtabond2_c_simd`, `build/xtabond2_c`) compile with strict IEEE-754 `clang -O3 -mcpu=native` (zero `-ffast-math`; `_fast` builds are parity-tested only) |
| **`verdict`** | **`PARITY_RESTORED (TIE, 1.023×)`** — strict IEEE-754 FP64 parity preserved (`17/17` pytest, all `355` StataNow 19.5 SE stats `<= 9.92e-10`, `6/6` `scripts/verify.sh` gates PASS) |
