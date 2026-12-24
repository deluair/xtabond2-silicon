/*
 * Matched 2x4 Register-Blocked NEON-Intrinsics C baseline for xtabond2-silicon.
 *
 * Implements the same high-level algorithmic structure as dist/xtabond2_arm64:
 *   - 2x4 register-blocked 128-bit NEON FP64 SYRK (8 Q accumulators = 16 FP64 lanes)
 *     for S2 = U' U and Cholesky inverse A_eq^{-1} = M' M
 *   - 128-bit NEON FP64 axpy/dot loops (4 doubles/iter in C vs 8 doubles/iter in ARM64)
 *     for S1 += Z_i' HZ_i, ZX, WZX, A_proj, V1, Windmeijer D, and V_W
 *   - Unit-stride 128-bit NEON Givens rotations in equilibrated Cyclic Jacobi symmetric pinv()
 *   - Identical aligned compute timer boundary (workspace mmap BEFORE t_start)
 *   - Full input validation (fstat, overflow, T >= P+2, firm/time bounds, duplicate/NaN/singularity guards)
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_U64 0x3130303032425458ULL /* "XTB20001" little-endian */
#define RCOND_TOL 1e-12
#define JACOBI_MAX_SWEEPS 60

static inline uint64_t f64_to_bits(double x) {
    volatile double vx = x;
    double tmp = vx;
    uint64_t bits;
    memcpy(&bits, &tmp, sizeof(bits));
    return bits;
}

static inline int f64_is_finite(double x) {
    return ((f64_to_bits(x) >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double f64_qnan(void) {
    uint64_t bits = 0x7FF8000000000000ULL;
    double val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

static void print_f64_17(const char *prefix, double val) {
    uint64_t bits = f64_to_bits(val);
    uint64_t exp_bits = (bits >> 52) & 0x7FFULL;
    uint64_t frac_bits = bits & 0xFFFFFFFFFFFFFULL;
    if (exp_bits == 0x7FFULL) {
        if (frac_bits != 0) printf("%snan\n", prefix);
        else if (bits >> 63) printf("%s-inf\n", prefix);
        else printf("%sinf\n", prefix);
        return;
    }
    if (val == 0.0) val = 0.0;
    printf("%s%.16e\n", prefix, val);
}

static inline size_t align16(size_t n) { return (n + 15U) & ~15U; }
static inline size_t pad4(size_t n) { return (n + 3U) & ~3U; }

/* 2x4 Register-Blocked NEON FP64 SYRK: C[L x L_pad] += A[N x L_pad]' @ A[N x L_pad] (upper triangle + mirror) */
static void neon_syrk_2x4(
    double *C,
    const double *A,
    size_t N,
    size_t L,
    size_t L_pad
) {
    for (size_t i = 0; i < L; i += 2) {
        size_t i1 = (i + 1 < L) ? (i + 1) : i;
        for (size_t j = (i & ~3U); j < L_pad; j += 8) {
            if (j + 8 <= L_pad) {
                float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0);
                float64x2_t c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
                float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0);
                float64x2_t c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
                const double *row = A;
                for (size_t r = 0; r < N; ++r, row += L_pad) {
                    float64x2_t a0 = vdupq_n_f64(row[i]);
                    float64x2_t a1 = vdupq_n_f64(row[i1]);
                    float64x2_t b0 = vld1q_f64(row + j);
                    float64x2_t b1 = vld1q_f64(row + j + 2);
                    float64x2_t b2 = vld1q_f64(row + j + 4);
                    float64x2_t b3 = vld1q_f64(row + j + 6);
                    c00 = vfmaq_f64(c00, a0, b0);
                    c01 = vfmaq_f64(c01, a0, b1);
                    c02 = vfmaq_f64(c02, a0, b2);
                    c03 = vfmaq_f64(c03, a0, b3);
                    c10 = vfmaq_f64(c10, a1, b0);
                    c11 = vfmaq_f64(c11, a1, b1);
                    c12 = vfmaq_f64(c12, a1, b2);
                    c13 = vfmaq_f64(c13, a1, b3);
                }
                double *dst0 = &C[i * L_pad + j];
                vst1q_f64(dst0, vaddq_f64(vld1q_f64(dst0), c00));
                vst1q_f64(dst0 + 2, vaddq_f64(vld1q_f64(dst0 + 2), c01));
                vst1q_f64(dst0 + 4, vaddq_f64(vld1q_f64(dst0 + 4), c02));
                vst1q_f64(dst0 + 6, vaddq_f64(vld1q_f64(dst0 + 6), c03));
                if (i + 1 < L) {
                    double *dst1 = &C[i1 * L_pad + j];
                    vst1q_f64(dst1, vaddq_f64(vld1q_f64(dst1), c10));
                    vst1q_f64(dst1 + 2, vaddq_f64(vld1q_f64(dst1 + 2), c11));
                    vst1q_f64(dst1 + 4, vaddq_f64(vld1q_f64(dst1 + 4), c12));
                    vst1q_f64(dst1 + 6, vaddq_f64(vld1q_f64(dst1 + 6), c13));
                }
            } else {
                float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0);
                float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0);
                const double *row = A;
                for (size_t r = 0; r < N; ++r, row += L_pad) {
                    float64x2_t a0 = vdupq_n_f64(row[i]);
                    float64x2_t a1 = vdupq_n_f64(row[i1]);
                    float64x2_t b0 = vld1q_f64(row + j);
                    float64x2_t b1 = vld1q_f64(row + j + 2);
                    c00 = vfmaq_f64(c00, a0, b0);
                    c01 = vfmaq_f64(c01, a0, b1);
                    c10 = vfmaq_f64(c10, a1, b0);
                    c11 = vfmaq_f64(c11, a1, b1);
                }
                double *dst0 = &C[i * L_pad + j];
                vst1q_f64(dst0, vaddq_f64(vld1q_f64(dst0), c00));
                vst1q_f64(dst0 + 2, vaddq_f64(vld1q_f64(dst0 + 2), c01));
                if (i + 1 < L) {
                    double *dst1 = &C[i1 * L_pad + j];
                    vst1q_f64(dst1, vaddq_f64(vld1q_f64(dst1), c10));
                    vst1q_f64(dst1 + 2, vaddq_f64(vld1q_f64(dst1 + 2), c11));
                }
            }
        }
    }
    /* Mirror upper triangle into lower triangle and zero padding */
    for (size_t i = 0; i < L; ++i) {
        for (size_t j = 0; j < i; ++j) {
            C[i * L_pad + j] = C[j * L_pad + i];
        }
        for (size_t j = L; j < L_pad; ++j) {
            C[i * L_pad + j] = 0.0;
        }
    }
}

static inline void neon_axpy(double *dst, const double *src, double alpha, size_t n_pad) {
    float64x2_t va = vdupq_n_f64(alpha);
    size_t c = 0;
    for (; c + 4 <= n_pad; c += 4) {
        float64x2_t d0 = vld1q_f64(dst + c);
        float64x2_t d1 = vld1q_f64(dst + c + 2);
        float64x2_t s0 = vld1q_f64(src + c);
        float64x2_t s1 = vld1q_f64(src + c + 2);
        vst1q_f64(dst + c, vfmaq_f64(d0, va, s0));
        vst1q_f64(dst + c + 2, vfmaq_f64(d1, va, s1));
    }
    for (; c + 2 <= n_pad; c += 2) {
        vst1q_f64(dst + c, vfmaq_f64(vld1q_f64(dst + c), va, vld1q_f64(src + c)));
    }
}

static inline double neon_dot(const double *a, const double *b, size_t n_pad) {
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    size_t c = 0;
    for (; c + 4 <= n_pad; c += 4) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + c), vld1q_f64(b + c));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + c + 2), vld1q_f64(b + c + 2));
    }
    for (; c + 2 <= n_pad; c += 2) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + c), vld1q_f64(b + c));
    }
    return vaddvq_f64(vaddq_f64(acc0, acc1));
}

/* Scale-invariant equilibrated NEON Cholesky SPD inverse with Cyclic Jacobi fallback */
static int sym_pinv_jacobi_neon(
    const double *A_in,
    double *A_pinv,
    double *A_work,
    double *V_T,
    double *eigvals,
    double *scale_vec,
    size_t n,
    size_t stride
) {
    int all_pos_diag = 1;
    int any_nonzero = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = A_in[i * stride + i];
        if (!f64_is_finite(d)) return -1;
        if (d > 0.0) {
            scale_vec[i] = 1.0 / sqrt(d);
            any_nonzero = 1;
        } else if (d == 0.0) {
            scale_vec[i] = 0.0;
            all_pos_diag = 0;
        } else {
            scale_vec[i] = 1.0 / sqrt(-d);
            all_pos_diag = 0;
            any_nonzero = 1;
        }
    }
    if (!any_nonzero) {
        memset(A_pinv, 0, n * stride * sizeof(double));
        return 0;
    }

    /* Fast-path Cholesky L L' on equilibrated unit-diagonal matrix A_eq = D A D */
    int spd_ok = all_pos_diag;
    if (spd_ok) {
        for (size_t i = 0; i < n; ++i) {
            double *li = &A_work[i * stride];
            double si = scale_vec[i];
            memset(li, 0, stride * sizeof(double));
            for (size_t j = 0; j < i; ++j) {
                const double *lj = &A_work[j * stride];
                double dot = neon_dot(li, lj, (j + 1U) & ~1U);
                if (j & 1U) dot -= li[j] * lj[j];
                double aij = 0.5 * (A_in[i * stride + j] + A_in[j * stride + i]);
                if (!f64_is_finite(aij)) return -1;
                double sum = aij * si * scale_vec[j] - dot;
                li[j] = sum / lj[j];
            }
            double ddot = neon_dot(li, li, (i + 1U) & ~1U);
            double diag = 1.0 - ddot;
            if (!f64_is_finite(diag) || diag <= RCOND_TOL) {
                spd_ok = 0;
                break;
            }
            li[i] = sqrt(diag);
        }
    }

    if (spd_ok) {
        memset(V_T, 0, n * stride * sizeof(double));
        for (size_t i = 0; i < n; ++i) {
            const double *li = &A_work[i * stride];
            double inv_d = 1.0 / li[i];
            double *mi = &V_T[i * stride];
            for (size_t k = 0; k < i; ++k) {
                neon_axpy(mi, &V_T[k * stride], -li[k] * inv_d, (k + 2U) & ~1U);
            }
            mi[i] = inv_d;
        }
        memset(A_pinv, 0, n * stride * sizeof(double));
        neon_syrk_2x4(A_pinv, V_T, n, n, stride);
        double tr_inv = 0.0;
        for (size_t i = 0; i < n; ++i) tr_inv += A_pinv[i * stride + i];
        if (f64_is_finite(tr_inv) && tr_inv * (double)n < 1e12) {
            for (size_t i = 0; i < n; ++i) {
                double si = scale_vec[i];
                double *row = &A_pinv[i * stride];
                for (size_t j = 0; j < n; ++j) row[j] *= si * scale_vec[j];
            }
            return (int)n;
        }
    }

    /* Fallback: full NEON Cyclic Jacobi Moore-Penrose pinv on equilibrated A_eq */
    double scale_eq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double si = scale_vec[i];
        for (size_t j = 0; j < n; ++j) {
            double aij = 0.5 * (A_in[i * stride + j] + A_in[j * stride + i]);
            if (!f64_is_finite(aij)) return -1;
            A_work[i * stride + j] = aij * si * scale_vec[j];
        }
        for (size_t j = n; j < stride; ++j) A_work[i * stride + j] = 0.0;
        double ad = fabs(A_work[i * stride + i]);
        if (ad > scale_eq) scale_eq = ad;
        memset(&V_T[i * stride], 0, stride * sizeof(double));
        V_T[i * stride + i] = 1.0;
    }

    double stop_tol = 1e-15 * scale_eq;
    double skip_tol = 1e-16 * scale_eq;
    int converged = 0;

    for (int sweep = 0; sweep < JACOBI_MAX_SWEEPS; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double apq = A_work[p * stride + q];
                double abs_apq = fabs(apq);
                if (abs_apq > max_off) max_off = abs_apq;
                if (abs_apq <= skip_tol) continue;

                double app = A_work[p * stride + p];
                double aqq = A_work[q * stride + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                float64x2_t vc = vdupq_n_f64(c);
                float64x2_t vs = vdupq_n_f64(s);

                double *rp = &A_work[p * stride];
                double *rq = &A_work[q * stride];
                for (size_t k = 0; k < stride; k += 2) {
                    float64x2_t a = vld1q_f64(rp + k);
                    float64x2_t b = vld1q_f64(rq + k);
                    float64x2_t np = vfmsq_f64(vmulq_f64(vc, a), vs, b);
                    float64x2_t nq = vfmaq_f64(vmulq_f64(vs, a), vc, b);
                    vst1q_f64(rp + k, np);
                    vst1q_f64(rq + k, nq);
                }
                for (size_t k = 0; k < n; ++k) {
                    A_work[k * stride + p] = rp[k];
                    A_work[k * stride + q] = rq[k];
                }
                rp[p] = app - t * apq;
                rq[q] = aqq + t * apq;
                rp[q] = 0.0;
                rq[p] = 0.0;

                double *vp = &V_T[p * stride];
                double *vq = &V_T[q * stride];
                for (size_t k = 0; k < stride; k += 2) {
                    float64x2_t a = vld1q_f64(vp + k);
                    float64x2_t b = vld1q_f64(vq + k);
                    float64x2_t np = vfmsq_f64(vmulq_f64(vc, a), vs, b);
                    float64x2_t nq = vfmaq_f64(vmulq_f64(vs, a), vc, b);
                    vst1q_f64(vp + k, np);
                    vst1q_f64(vq + k, nq);
                }
            }
        }
        if (max_off <= stop_tol) {
            converged = 1;
            break;
        }
    }
    if (!converged) return -1;

    double max_eig = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double ev = A_work[i * stride + i];
        eigvals[i] = ev;
        double ae = fabs(ev);
        if (ae > max_eig) max_eig = ae;
    }
    double thresh = RCOND_TOL * max_eig;
    int rank = 0;
    for (size_t i = 0; i < n; ++i) {
        if (eigvals[i] > thresh) {
            eigvals[i] = 1.0 / eigvals[i];
            rank++;
        } else {
            eigvals[i] = 0.0;
        }
    }

    memset(A_pinv, 0, n * stride * sizeof(double));
    for (size_t j = 0; j < n; ++j) {
        double inv_ev = eigvals[j];
        if (inv_ev == 0.0) continue;
        const double *vj = &V_T[j * stride];
        for (size_t r = 0; r < n; ++r) {
            neon_axpy(&A_pinv[r * stride], vj, inv_ev * vj[r], stride);
        }
    }
    for (size_t r = 0; r < n; ++r) {
        double sr = scale_vec[r];
        double *row = &A_pinv[r * stride];
        for (size_t c = 0; c < n; ++c) row[c] *= sr * scale_vec[c];
        for (size_t c = n; c < stride; ++c) row[c] = 0.0;
    }
    return rank;
}

typedef struct {
    const char *name;
    int is_sys;
    int max_lag;
    int collapse;
} SpecCfg;

typedef struct {
    char name[32];
    uint64_t n_diff, n_lev, n_firms, K, L;
    int s1_rank, s2_rank, df;
    double b1[80], se1[80], b2[80], se2_unc[80], se2_wc[80];
    double hansen_j, ar1_1, ar2_1, ar1_2, ar2_2;
} SpecOut;

typedef struct {
    uint8_t *y_pres, *e_ok, *lev_valid;
    uint32_t *diff_ts, *lev_ts, *diff_off;
    double *y_grid, *X_grid;
    double *y_i, *X_i, *Z_i, *HZ_i, *e_i;
    double *S1, *W1, *S2, *W2, *J_work, *J_VT, *J_eig, *J_scale;
    size_t L_max_p, K_max_p;
    double *ZX, *WZX, *D_inner, *Zy;
    double *B_mat, *B_inv, *V1, *V2, *V_W, *D_mat, *tmpKK;
    double *A1_proj, *A2_proj, *A1_S2, *U;
    double *Ze2, *w_vec, *u_tmp, *Ze_we1, *Ze_we2;
    double *v_tmp, *wX1, *wX2;
} Workspace;

static size_t assemble_firm(
    const Workspace *ws, size_t g, size_t T, size_t P, size_t K_exog,
    int is_sys, size_t max_l, int collapse, size_t n_diff_gmm, size_t n_lev_gmm,
    size_t K_pad, size_t L_pad, size_t *out_nd, size_t *out_nl
) {
    const uint8_t *yp = &ws->y_pres[g * T];
    const uint8_t *eo = &ws->e_ok[g * T];
    const double *yg = &ws->y_grid[g * T];
    const double *Xg = &ws->X_grid[g * T * K_exog];

    for (size_t t = 0; t < T; ++t) ws->lev_valid[t] = 0;
    for (size_t t = P; t < T; ++t) {
        if (!eo[t]) continue;
        int ok = 1;
        for (size_t j = 0; j <= P; ++j) if (!yp[t - j]) { ok = 0; break; }
        ws->lev_valid[t] = (uint8_t)ok;
    }

    size_t nd = 0, nl = 0;
    for (size_t t = P + 1; t < T; ++t)
        if (ws->lev_valid[t] && ws->lev_valid[t - 1]) ws->diff_ts[nd++] = (uint32_t)t;
    if (is_sys)
        for (size_t t = P; t < T; ++t)
            if (ws->lev_valid[t]) ws->lev_ts[nl++] = (uint32_t)t;

    *out_nd = nd;
    *out_nl = nl;
    size_t nr = nd + nl;
    if (nr == 0) return 0;

    memset(ws->X_i, 0, nr * K_pad * sizeof(double));
    memset(ws->Z_i, 0, nr * L_pad * sizeof(double));
    size_t iv_off = n_diff_gmm + n_lev_gmm;

    for (size_t idx = 0; idx < nd; ++idx) {
        size_t t = ws->diff_ts[idx];
        ws->y_i[idx] = yg[t] - yg[t - 1];
        double *xr = &ws->X_i[idx * K_pad];
        double *zr = &ws->Z_i[idx * L_pad];
        for (size_t j = 1; j <= P; ++j) xr[j - 1] = yg[t - j] - yg[t - j - 1];
        const double *xt = &Xg[t * K_exog];
        const double *xtm1 = &Xg[(t - 1) * K_exog];
        for (size_t c = 0; c < K_exog; ++c) {
            double dx = xt[c] - xtm1[c];
            xr[P + c] = dx;
            zr[iv_off + c] = dx;
        }
        size_t lim_l = (t < max_l) ? t : max_l;
        if (collapse) {
            for (size_t lag = 2; lag <= lim_l; ++lag)
                if (yp[t - lag]) zr[lag - 2] = yg[t - lag];
        } else {
            size_t base_c = ws->diff_off[t];
            for (size_t lag = 2; lag <= lim_l; ++lag)
                if (yp[t - lag]) zr[base_c + (lag - 2)] = yg[t - lag];
        }
    }

    for (size_t jdx = 0; jdx < nl; ++jdx) {
        size_t t = ws->lev_ts[jdx];
        size_t r = nd + jdx;
        ws->y_i[r] = yg[t];
        double *xr = &ws->X_i[r * K_pad];
        double *zr = &ws->Z_i[r * L_pad];
        for (size_t j = 1; j <= P; ++j) xr[j - 1] = yg[t - j];
        const double *xt = &Xg[t * K_exog];
        for (size_t c = 0; c < K_exog; ++c) xr[P + c] = xt[c];
        xr[P + K_exog] = 1.0;
        if (t >= 2 && yp[t - 1] && yp[t - 2]) {
            double dy_l1 = yg[t - 1] - yg[t - 2];
            if (collapse) zr[n_diff_gmm] = dy_l1;
            else zr[n_diff_gmm + (t - 2)] = dy_l1;
        }
        zr[iv_off + K_exog] = 1.0;
    }
    return nr;
}

static int run_spec_neon(
    Workspace *ws, size_t G, size_t T, size_t P, size_t K_exog,
    const SpecCfg *cfg, SpecOut *out
) {
    int is_sys = cfg->is_sys;
    int collapse = cfg->collapse;
    size_t max_l = (cfg->max_lag == 0 || (size_t)cfg->max_lag > T - 1) ? (T - 1) : (size_t)cfg->max_lag;
    if (max_l < 2) return 2;

    size_t n_diff_gmm = 0;
    if (collapse) {
        n_diff_gmm = max_l - 1;
    } else {
        for (size_t t = P + 1; t < T; ++t) {
            ws->diff_off[t] = (uint32_t)n_diff_gmm;
            size_t lim_l = (t < max_l) ? t : max_l;
            n_diff_gmm += (lim_l - 1);
        }
    }
    size_t n_lev_gmm = is_sys ? (collapse ? 1U : (T - 2U)) : 0U;
    size_t n_cons = is_sys ? 1U : 0U;
    size_t K = P + K_exog + n_cons;
    size_t L = n_diff_gmm + n_lev_gmm + K_exog + n_cons;
    size_t K_pad = pad4(K);
    size_t L_pad = pad4(L);
    if (K_pad > ws->K_max_p || L_pad > ws->L_max_p) return 2;

    memset(ws->S1, 0, L * L_pad * sizeof(double));
    memset(ws->ZX, 0, L * K_pad * sizeof(double));
    memset(ws->Zy, 0, L_pad * sizeof(double));

    uint64_t n_diff_tot = 0, n_lev_tot = 0, n_firms_act = 0;

    /* Pass 1: NEON-accelerated S1, ZX, Zy */
    for (size_t g = 0; g < G; ++g) {
        size_t nd = 0, nl = 0;
        size_t nr = assemble_firm(ws, g, T, P, K_exog, is_sys, max_l, collapse,
                                  n_diff_gmm, n_lev_gmm, K_pad, L_pad, &nd, &nl);
        if (nr == 0) continue;
        n_firms_act++;
        n_diff_tot += nd;
        n_lev_tot += nl;

        float64x2_t vtwo = vdupq_n_f64(2.0);
        for (size_t a = 0; a < nd; ++a) {
            const double *za = &ws->Z_i[a * L_pad];
            double *hza = &ws->HZ_i[a * L_pad];
            int has_prev = (a > 0 && ws->diff_ts[a] - ws->diff_ts[a - 1] == 1);
            int has_next = (a + 1 < nd && ws->diff_ts[a + 1] - ws->diff_ts[a] == 1);
            const double *zp = has_prev ? &ws->Z_i[(a - 1) * L_pad] : NULL;
            const double *zn = has_next ? &ws->Z_i[(a + 1) * L_pad] : NULL;
            for (size_t c = 0; c < L_pad; c += 2) {
                float64x2_t v = vmulq_f64(vtwo, vld1q_f64(za + c));
                if (has_prev) v = vsubq_f64(v, vld1q_f64(zp + c));
                if (has_next) v = vsubq_f64(v, vld1q_f64(zn + c));
                vst1q_f64(hza + c, v);
            }
        }
        if (nl > 0) {
            memcpy(&ws->HZ_i[nd * L_pad], &ws->Z_i[nd * L_pad], nl * L_pad * sizeof(double));
        }

        for (size_t r = 0; r < nr; ++r) {
            const double *zr = &ws->Z_i[r * L_pad];
            const double *hzr = &ws->HZ_i[r * L_pad];
            const double *xr = &ws->X_i[r * K_pad];
            neon_axpy(ws->Zy, zr, ws->y_i[r], L_pad);
            for (size_t p = 0; p < L; ++p) {
                double zp = zr[p];
                if (zp == 0.0) continue;
                neon_axpy(&ws->ZX[p * K_pad], xr, zp, K_pad);
                neon_axpy(&ws->S1[p * L_pad], hzr, zp, L_pad);
            }
        }
    }

    if (n_diff_tot == 0 || n_firms_act < 2) return 4;

    int s1_rank = sym_pinv_jacobi_neon(ws->S1, ws->W1, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, L, L_pad);
    if (s1_rank < 0) return 5;
    if (s1_rank < (int)K) return 4;

    /* WZX = W1 @ ZX */
    for (size_t p = 0; p < L; ++p) {
        double *dst = &ws->WZX[p * K_pad];
        memset(dst, 0, K_pad * sizeof(double));
        const double *w1p = &ws->W1[p * L_pad];
        for (size_t q = 0; q < L; ++q) {
            neon_axpy(dst, &ws->ZX[q * K_pad], w1p[q], K_pad);
        }
    }

    /* B1 = ZX' @ WZX */
    memset(ws->B_mat, 0, K * K_pad * sizeof(double));
    for (size_t q = 0; q < L; ++q) {
        const double *zxq = &ws->ZX[q * K_pad];
        const double *wzxq = &ws->WZX[q * K_pad];
        for (size_t i = 0; i < K; ++i) {
            neon_axpy(&ws->B_mat[i * K_pad], wzxq, zxq[i], K_pad);
        }
    }

    int b1_rank = sym_pinv_jacobi_neon(ws->B_mat, ws->B_inv, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, K, K_pad);
    if (b1_rank < 0) return 5;
    if (b1_rank < (int)K) return 4;

    /* A1_proj = B1_inv @ WZX' */
    for (size_t i = 0; i < K; ++i) {
        const double *bi = &ws->B_inv[i * K_pad];
        double *ai = &ws->A1_proj[i * L_pad];
        memset(ai, 0, L_pad * sizeof(double));
        for (size_t p = 0; p < L; ++p) {
            ai[p] = neon_dot(bi, &ws->WZX[p * K_pad], K_pad);
        }
    }

    /* b1 = A1_proj @ Zy */
    double b1_pad[80];
    memset(b1_pad, 0, K_pad * sizeof(double));
    for (size_t i = 0; i < K; ++i) {
        double val = neon_dot(&ws->A1_proj[i * L_pad], ws->Zy, L_pad);
        if (!f64_is_finite(val)) return 5;
        out->b1[i] = val;
        b1_pad[i] = val;
    }

    /* Pass 2: U[f] = Z_i' e1_i + 1-step AR(1)/AR(2) */
    double ar1_num1 = 0.0, ar1_d1_1 = 0.0, ar2_num1 = 0.0, ar2_d1_1 = 0.0;
    memset(ws->wX1, 0, K_pad * sizeof(double));
    memset(ws->wX2, 0, K_pad * sizeof(double));
    memset(ws->Ze_we1, 0, L_pad * sizeof(double));
    memset(ws->Ze_we2, 0, L_pad * sizeof(double));

    size_t f_act = 0;
    for (size_t g = 0; g < G; ++g) {
        size_t nd = 0, nl = 0;
        size_t nr = assemble_firm(ws, g, T, P, K_exog, is_sys, max_l, collapse,
                                  n_diff_gmm, n_lev_gmm, K_pad, L_pad, &nd, &nl);
        if (nr == 0) continue;

        double *ug = &ws->U[f_act * L_pad];
        memset(ug, 0, L_pad * sizeof(double));
        for (size_t r = 0; r < nr; ++r) {
            double er = ws->y_i[r] - neon_dot(&ws->X_i[r * K_pad], b1_pad, K_pad);
            ws->e_i[r] = er;
            neon_axpy(ug, &ws->Z_i[r * L_pad], er, L_pad);
        }

        double we1 = 0.0, we2 = 0.0;
        for (size_t a = 0; a < nd; ++a) {
            uint32_t ta = ws->diff_ts[a];
            double w1 = 0.0, w2 = 0.0;
            if (a >= 1 && ws->diff_ts[a - 1] == ta - 1) w1 = ws->e_i[a - 1];
            if (a >= 2 && ws->diff_ts[a - 2] == ta - 2) w2 = ws->e_i[a - 2];
            else if (a >= 1 && ws->diff_ts[a - 1] == ta - 2) w2 = ws->e_i[a - 1];
            we1 += w1 * ws->e_i[a];
            we2 += w2 * ws->e_i[a];
            if (w1 != 0.0) neon_axpy(ws->wX1, &ws->X_i[a * K_pad], w1, K_pad);
            if (w2 != 0.0) neon_axpy(ws->wX2, &ws->X_i[a * K_pad], w2, K_pad);
        }
        ar1_num1 += we1; ar1_d1_1 += we1 * we1;
        ar2_num1 += we2; ar2_d1_1 += we2 * we2;
        neon_axpy(ws->Ze_we1, ug, we1, L_pad);
        neon_axpy(ws->Ze_we2, ug, we2, L_pad);
        f_act++;
    }

    /* S2 = U' @ U using 2x4 Register-Blocked NEON SYRK! */
    memset(ws->S2, 0, L * L_pad * sizeof(double));
    neon_syrk_2x4(ws->S2, ws->U, f_act, L, L_pad);

    /* V1 = A1_proj @ S2 @ A1_proj' */
    for (size_t i = 0; i < K; ++i) {
        double *dst = &ws->A1_S2[i * L_pad];
        memset(dst, 0, L_pad * sizeof(double));
        const double *ai = &ws->A1_proj[i * L_pad];
        for (size_t p = 0; p < L; ++p) {
            neon_axpy(dst, &ws->S2[p * L_pad], ai[p], L_pad);
        }
    }
    memset(ws->V1, 0, K * K_pad * sizeof(double));
    for (size_t i = 0; i < K; ++i) {
        const double *a1s = &ws->A1_S2[i * L_pad];
        for (size_t j = 0; j < K; ++j) {
            ws->V1[i * K_pad + j] = neon_dot(a1s, &ws->A1_proj[j * L_pad], L_pad);
        }
        double diag = ws->V1[i * K_pad + i];
        out->se1[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    /* Finish 1-step AR(1)/AR(2) */
    {
        double d2_1 = 0.0, d3_1 = 0.0, d2_2 = 0.0, d3_2 = 0.0;
        for (size_t i = 0; i < K; ++i) {
            d2_1 += ws->wX1[i] * neon_dot(&ws->A1_proj[i * L_pad], ws->Ze_we1, L_pad);
            d2_2 += ws->wX2[i] * neon_dot(&ws->A1_proj[i * L_pad], ws->Ze_we2, L_pad);
            d3_1 += ws->wX1[i] * neon_dot(&ws->V1[i * K_pad], ws->wX1, K_pad);
            d3_2 += ws->wX2[i] * neon_dot(&ws->V1[i * K_pad], ws->wX2, K_pad);
        }
        double den1 = ar1_d1_1 - 2.0 * d2_1 + d3_1;
        double den2 = ar2_d1_1 - 2.0 * d2_2 + d3_2;
        out->ar1_1 = (f64_is_finite(den1) && den1 > 0.0) ? (ar1_num1 / sqrt(den1)) : f64_qnan();
        out->ar2_1 = (f64_is_finite(den2) && den2 > 0.0) ? (ar2_num1 / sqrt(den2)) : f64_qnan();
    }

    /* 2-step GMM */
    int s2_rank = sym_pinv_jacobi_neon(ws->S2, ws->W2, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, L, L_pad);
    if (s2_rank < 0) return 5;
    if (s2_rank < (int)K) return 4;

    for (size_t p = 0; p < L; ++p) {
        double *dst = &ws->WZX[p * K_pad];
        memset(dst, 0, K_pad * sizeof(double));
        const double *w2p = &ws->W2[p * L_pad];
        for (size_t q = 0; q < L; ++q) {
            neon_axpy(dst, &ws->ZX[q * K_pad], w2p[q], K_pad);
        }
    }

    memset(ws->B_mat, 0, K * K_pad * sizeof(double));
    for (size_t q = 0; q < L; ++q) {
        const double *zxq = &ws->ZX[q * K_pad];
        const double *wzxq = &ws->WZX[q * K_pad];
        for (size_t i = 0; i < K; ++i) {
            neon_axpy(&ws->B_mat[i * K_pad], wzxq, zxq[i], K_pad);
        }
    }

    int b2_rank = sym_pinv_jacobi_neon(ws->B_mat, ws->V2, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, K, K_pad);
    if (b2_rank < 0) return 5;
    if (b2_rank < (int)K) return 4;

    for (size_t i = 0; i < K; ++i) {
        const double *bi = &ws->V2[i * K_pad];
        double *ai = &ws->A2_proj[i * L_pad];
        memset(ai, 0, L_pad * sizeof(double));
        for (size_t p = 0; p < L; ++p) {
            ai[p] = neon_dot(bi, &ws->WZX[p * K_pad], K_pad);
        }
    }

    double b2_pad[80];
    memset(b2_pad, 0, K_pad * sizeof(double));
    for (size_t i = 0; i < K; ++i) {
        double val = neon_dot(&ws->A2_proj[i * L_pad], ws->Zy, L_pad);
        if (!f64_is_finite(val)) return 5;
        out->b2[i] = val;
        b2_pad[i] = val;
        double diag = ws->V2[i * K_pad + i];
        out->se2_unc[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    memset(ws->Ze2, 0, L_pad * sizeof(double));
    for (size_t p = 0; p < L; ++p) {
        ws->Ze2[p] = ws->Zy[p] - neon_dot(&ws->ZX[p * K_pad], b2_pad, K_pad);
    }

    memset(ws->w_vec, 0, L_pad * sizeof(double));
    for (size_t p = 0; p < L; ++p) {
        ws->w_vec[p] = neon_dot(&ws->W2[p * L_pad], ws->Ze2, L_pad);
    }
    out->hansen_j = neon_dot(ws->Ze2, ws->w_vec, L_pad);

    /* Pass 3: Windmeijer D_inner + 2-step AR(1)/AR(2) */
    memset(ws->D_inner, 0, L * K_pad * sizeof(double));
    double ar1_num2 = 0.0, ar1_d1_2 = 0.0, ar2_num2 = 0.0, ar2_d1_2 = 0.0;
    memset(ws->wX1, 0, K_pad * sizeof(double));
    memset(ws->wX2, 0, K_pad * sizeof(double));
    memset(ws->Ze_we1, 0, L_pad * sizeof(double));
    memset(ws->Ze_we2, 0, L_pad * sizeof(double));

    f_act = 0;
    for (size_t g = 0; g < G; ++g) {
        size_t nd = 0, nl = 0;
        size_t nr = assemble_firm(ws, g, T, P, K_exog, is_sys, max_l, collapse,
                                  n_diff_gmm, n_lev_gmm, K_pad, L_pad, &nd, &nl);
        if (nr == 0) continue;

        const double *ug = &ws->U[f_act * L_pad];
        double s_i = neon_dot(ug, ws->w_vec, L_pad);

        memset(ws->v_tmp, 0, K_pad * sizeof(double));
        memset(ws->u_tmp, 0, L_pad * sizeof(double));
        for (size_t r = 0; r < nr; ++r) {
            const double *zr = &ws->Z_i[r * L_pad];
            const double *xr = &ws->X_i[r * K_pad];
            double zw = neon_dot(zr, ws->w_vec, L_pad);
            neon_axpy(ws->v_tmp, xr, zw, K_pad);
            double e2r = ws->y_i[r] - neon_dot(xr, b2_pad, K_pad);
            ws->e_i[r] = e2r;
            neon_axpy(ws->u_tmp, zr, e2r, L_pad);
            for (size_t p = 0; p < L; ++p) {
                double zrp = zr[p];
                if (zrp != 0.0) {
                    neon_axpy(&ws->D_inner[p * K_pad], xr, s_i * zrp, K_pad);
                }
            }
        }
        for (size_t p = 0; p < L; ++p) {
            neon_axpy(&ws->D_inner[p * K_pad], ws->v_tmp, ug[p], K_pad);
        }

        double we1 = 0.0, we2 = 0.0;
        for (size_t a = 0; a < nd; ++a) {
            uint32_t ta = ws->diff_ts[a];
            double w1 = 0.0, w2 = 0.0;
            if (a >= 1 && ws->diff_ts[a - 1] == ta - 1) w1 = ws->e_i[a - 1];
            if (a >= 2 && ws->diff_ts[a - 2] == ta - 2) w2 = ws->e_i[a - 2];
            else if (a >= 1 && ws->diff_ts[a - 1] == ta - 2) w2 = ws->e_i[a - 1];
            we1 += w1 * ws->e_i[a];
            we2 += w2 * ws->e_i[a];
            if (w1 != 0.0) neon_axpy(ws->wX1, &ws->X_i[a * K_pad], w1, K_pad);
            if (w2 != 0.0) neon_axpy(ws->wX2, &ws->X_i[a * K_pad], w2, K_pad);
        }
        ar1_num2 += we1; ar1_d1_2 += we1 * we1;
        ar2_num2 += we2; ar2_d1_2 += we2 * we2;
        neon_axpy(ws->Ze_we1, ws->u_tmp, we1, L_pad);
        neon_axpy(ws->Ze_we2, ws->u_tmp, we2, L_pad);
        f_act++;
    }

    /* D = A2_proj @ D_inner */
    for (size_t i = 0; i < K; ++i) {
        double *di = &ws->D_mat[i * K_pad];
        memset(di, 0, K_pad * sizeof(double));
        const double *ai = &ws->A2_proj[i * L_pad];
        for (size_t p = 0; p < L; ++p) {
            neon_axpy(di, &ws->D_inner[p * K_pad], ai[p], K_pad);
        }
    }

    /* V_W = V2 + D V2 + V2 D' + D V1 D' */
    for (size_t i = 0; i < K; ++i) {
        double *ti = &ws->tmpKK[i * K_pad];
        memset(ti, 0, K_pad * sizeof(double));
        const double *di = &ws->D_mat[i * K_pad];
        for (size_t m = 0; m < K; ++m) {
            neon_axpy(ti, &ws->V1[m * K_pad], di[m], K_pad);
        }
    }
    memset(ws->V_W, 0, K * K_pad * sizeof(double));
    for (size_t i = 0; i < K; ++i) {
        const double *di = &ws->D_mat[i * K_pad];
        const double *v2i = &ws->V2[i * K_pad];
        const double *ti = &ws->tmpKK[i * K_pad];
        for (size_t j = 0; j < K; ++j) {
            const double *dj = &ws->D_mat[j * K_pad];
            double dv2 = neon_dot(di, &ws->V2[j * K_pad], K_pad); /* V2 symmetric */
            double v2dt = neon_dot(v2i, dj, K_pad);
            double dv1dt = neon_dot(ti, dj, K_pad);
            ws->V_W[i * K_pad + j] = v2i[j] + dv2 + v2dt + dv1dt;
        }
        double diag = ws->V_W[i * K_pad + i];
        out->se2_wc[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    /* Finish 2-step AR(1)/AR(2) */
    {
        double d2_1 = 0.0, d3_1 = 0.0, d2_2 = 0.0, d3_2 = 0.0;
        for (size_t i = 0; i < K; ++i) {
            d2_1 += ws->wX1[i] * neon_dot(&ws->A2_proj[i * L_pad], ws->Ze_we1, L_pad);
            d2_2 += ws->wX2[i] * neon_dot(&ws->A2_proj[i * L_pad], ws->Ze_we2, L_pad);
            d3_1 += ws->wX1[i] * neon_dot(&ws->V_W[i * K_pad], ws->wX1, K_pad);
            d3_2 += ws->wX2[i] * neon_dot(&ws->V_W[i * K_pad], ws->wX2, K_pad);
        }
        double den1 = ar1_d1_2 - 2.0 * d2_1 + d3_1;
        double den2 = ar2_d1_2 - 2.0 * d2_2 + d3_2;
        out->ar1_2 = (f64_is_finite(den1) && den1 > 0.0) ? (ar1_num2 / sqrt(den1)) : f64_qnan();
        out->ar2_2 = (f64_is_finite(den2) && den2 > 0.0) ? (ar2_num2 / sqrt(den2)) : f64_qnan();
    }

    strncpy(out->name, cfg->name, sizeof(out->name) - 1);
    out->name[sizeof(out->name) - 1] = '\0';
    out->n_diff = n_diff_tot;
    out->n_lev = n_lev_tot;
    out->n_firms = n_firms_act;
    out->K = K;
    out->L = L;
    out->s1_rank = s1_rank;
    out->s2_rank = s2_rank;
    out->df = (s2_rank > (int)K) ? (s2_rank - (int)K) : 0;
    return 0;
}

static void print_spec(const SpecOut *r) {
    char pfx[64];
    printf("SPEC=%s\n", r->name);
    printf("N_DIFF=%llu\n", (unsigned long long)r->n_diff);
    printf("N_LEV=%llu\n", (unsigned long long)r->n_lev);
    printf("N_FIRMS=%llu\n", (unsigned long long)r->n_firms);
    printf("K=%llu\n", (unsigned long long)r->K);
    printf("L=%llu\n", (unsigned long long)r->L);
    printf("S1_RANK=%d\n", r->s1_rank);
    printf("S2_RANK=%d\n", r->s2_rank);
    printf("DF=%d\n", r->df);
    for (uint64_t j = 0; j < r->K; ++j) {
        snprintf(pfx, sizeof(pfx), "B1_%llu=", (unsigned long long)j);
        print_f64_17(pfx, r->b1[j]);
    }
    for (uint64_t j = 0; j < r->K; ++j) {
        snprintf(pfx, sizeof(pfx), "SE1_%llu=", (unsigned long long)j);
        print_f64_17(pfx, r->se1[j]);
    }
    for (uint64_t j = 0; j < r->K; ++j) {
        snprintf(pfx, sizeof(pfx), "B2_%llu=", (unsigned long long)j);
        print_f64_17(pfx, r->b2[j]);
    }
    for (uint64_t j = 0; j < r->K; ++j) {
        snprintf(pfx, sizeof(pfx), "SE2_UNC_%llu=", (unsigned long long)j);
        print_f64_17(pfx, r->se2_unc[j]);
    }
    for (uint64_t j = 0; j < r->K; ++j) {
        snprintf(pfx, sizeof(pfx), "SE2_WC_%llu=", (unsigned long long)j);
        print_f64_17(pfx, r->se2_wc[j]);
    }
    print_f64_17("HANSEN_J=", r->hansen_j);
    print_f64_17("AR1_1=", r->ar1_1);
    print_f64_17("AR2_1=", r->ar2_1);
    print_f64_17("AR1_2=", r->ar1_2);
    print_f64_17("AR2_2=", r->ar2_2);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) return 1;

    static const SpecCfg SWEEP_SPECS[8] = {
        {"diff_all", 0, 0, 0},
        {"diff_lag4", 0, 4, 0},
        {"diff_lag3", 0, 3, 0},
        {"diff_collapse", 0, 0, 1},
        {"sys_all", 1, 0, 0},
        {"sys_lag4", 1, 4, 0},
        {"sys_lag3", 1, 3, 0},
        {"sys_collapse", 1, 0, 1},
    };

    const SpecCfg *specs = NULL;
    size_t n_specs = 0;
    SpecCfg single_spec;

    if (argc == 2 || strcmp(argv[2], "diff") == 0 || strcmp(argv[2], "diff_all") == 0) {
        single_spec = SWEEP_SPECS[0]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "diff_lag4") == 0) {
        single_spec = SWEEP_SPECS[1]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "diff_lag3") == 0) {
        single_spec = SWEEP_SPECS[2]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "diff_collapse") == 0) {
        single_spec = SWEEP_SPECS[3]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "sys") == 0 || strcmp(argv[2], "sys_all") == 0) {
        single_spec = SWEEP_SPECS[4]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "sys_lag4") == 0) {
        single_spec = SWEEP_SPECS[5]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "sys_lag3") == 0) {
        single_spec = SWEEP_SPECS[6]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "sys_collapse") == 0) {
        single_spec = SWEEP_SPECS[7]; specs = &single_spec; n_specs = 1;
    } else if (strcmp(argv[2], "sweep") == 0) {
        specs = SWEEP_SPECS; n_specs = 8;
    } else {
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return 2; }
    size_t file_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)mapped;
    uint64_t magic = hdr[0], G = hdr[1], T = hdr[2], P = hdr[3];
    uint64_t K_exog = hdr[4], N_obs = hdr[5], reserved = hdr[7];

    if (magic != MAGIC_U64 || reserved != 0 || G < 2 || G > 200000 ||
        T < 4 || T > 32 || P < 1 || P > 4 || T < P + 2 || K_exog < 1 || K_exog > 64 ||
        N_obs < 2 || N_obs > 5000000) {
        munmap(mapped, file_size);
        return 2;
    }
    if (N_obs > (UINT64_MAX - 64ULL) / (12ULL + 8ULL * (1ULL + K_exog))) {
        munmap(mapped, file_size);
        return 2;
    }
    uint64_t pad_u32 = ((3ULL * N_obs) & 1ULL);
    uint64_t off_f = 64ULL;
    uint64_t off_t = off_f + 4ULL * N_obs;
    uint64_t off_ok = off_t + 4ULL * N_obs;
    uint64_t off_y = off_ok + 4ULL * (N_obs + pad_u32);
    uint64_t off_x = off_y + 8ULL * N_obs;
    uint64_t expected_size = off_x + 8ULL * N_obs * K_exog;
    if ((uint64_t)file_size != expected_size) {
        munmap(mapped, file_size);
        return 2;
    }

    const uint32_t *firm_id = (const uint32_t *)((const uint8_t *)mapped + off_f);
    const uint32_t *time_idx = (const uint32_t *)((const uint8_t *)mapped + off_t);
    const uint32_t *exog_ok = (const uint32_t *)((const uint8_t *)mapped + off_ok);
    const double *y_raw = (const double *)((const uint8_t *)mapped + off_y);
    const double *X_exog = (const double *)((const uint8_t *)mapped + off_x);

    for (uint64_t r = 0; r < N_obs; ++r) {
        if (firm_id[r] >= G || time_idx[r] >= T || !f64_is_finite(y_raw[r])) {
            munmap(mapped, file_size);
            return 3;
        }
        const double *xr = &X_exog[r * K_exog];
        for (uint64_t c = 0; c < K_exog; ++c) {
            if (!f64_is_finite(xr[c])) {
                munmap(mapped, file_size);
                return 3;
            }
        }
    }

    size_t max_diff_gmm = 0;
    for (size_t t = (size_t)P + 1; t < (size_t)T; ++t) max_diff_gmm += (t - 1);
    if (max_diff_gmm < (size_t)T - 2) max_diff_gmm = (size_t)T - 2;
    size_t L_max = max_diff_gmm + ((size_t)T - 2) + (size_t)K_exog + 1;
    size_t K_max = (size_t)P + (size_t)K_exog + 1;
    size_t L_max_p = pad4(L_max);
    size_t K_max_p = pad4(K_max);
    size_t GT = (size_t)G * (size_t)T;

    size_t ws_bytes = 0;
    ws_bytes += align16(GT) * 2;
    ws_bytes += align16(GT * sizeof(double));
    ws_bytes += align16(GT * (size_t)K_exog * sizeof(double));
    ws_bytes += align16((size_t)T * sizeof(uint32_t)) * 3 + align16((size_t)T);
    ws_bytes += align16(2 * (size_t)T * sizeof(double)) * 2;
    ws_bytes += align16(2 * (size_t)T * K_max_p * sizeof(double));
    ws_bytes += align16(2 * (size_t)T * L_max_p * sizeof(double)) * 2;
    ws_bytes += 6 * align16(L_max_p * L_max_p * sizeof(double));
    ws_bytes += align16(L_max_p * sizeof(double)) * 8;
    ws_bytes += 3 * align16(L_max_p * K_max_p * sizeof(double));
    ws_bytes += 7 * align16(K_max_p * K_max_p * sizeof(double));
    ws_bytes += 3 * align16(K_max_p * L_max_p * sizeof(double));
    ws_bytes += align16((size_t)G * L_max_p * sizeof(double));
    ws_bytes += 3 * align16(K_max_p * sizeof(double));

    uint8_t *arena = (uint8_t *)mmap(NULL, ws_bytes, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) { munmap(mapped, file_size); return 6; }

    Workspace ws;
    ws.L_max_p = L_max_p;
    ws.K_max_p = K_max_p;
    uint8_t *cur = arena;
#define CARVE(ptr, type, bytes) do { (ptr) = (type *)cur; cur += align16(bytes); } while (0)
    CARVE(ws.y_pres, uint8_t, GT);
    CARVE(ws.e_ok, uint8_t, GT);
    CARVE(ws.y_grid, double, GT * sizeof(double));
    CARVE(ws.X_grid, double, GT * (size_t)K_exog * sizeof(double));
    CARVE(ws.diff_ts, uint32_t, (size_t)T * sizeof(uint32_t));
    CARVE(ws.lev_ts, uint32_t, (size_t)T * sizeof(uint32_t));
    CARVE(ws.diff_off, uint32_t, (size_t)T * sizeof(uint32_t));
    CARVE(ws.lev_valid, uint8_t, (size_t)T);
    CARVE(ws.y_i, double, 2 * (size_t)T * sizeof(double));
    CARVE(ws.e_i, double, 2 * (size_t)T * sizeof(double));
    CARVE(ws.X_i, double, 2 * (size_t)T * K_max_p * sizeof(double));
    CARVE(ws.Z_i, double, 2 * (size_t)T * L_max_p * sizeof(double));
    CARVE(ws.HZ_i, double, 2 * (size_t)T * L_max_p * sizeof(double));
    CARVE(ws.S1, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.W1, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.S2, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.W2, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_work, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_VT, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_eig, double, L_max_p * sizeof(double));
    CARVE(ws.J_scale, double, L_max_p * sizeof(double));
    CARVE(ws.Zy, double, L_max_p * sizeof(double));
    CARVE(ws.Ze2, double, L_max_p * sizeof(double));
    CARVE(ws.w_vec, double, L_max_p * sizeof(double));
    CARVE(ws.u_tmp, double, L_max_p * sizeof(double));
    CARVE(ws.Ze_we1, double, L_max_p * sizeof(double));
    CARVE(ws.Ze_we2, double, L_max_p * sizeof(double));
    CARVE(ws.ZX, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.WZX, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.D_inner, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.B_mat, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.B_inv, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.V1, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.V2, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.V_W, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.D_mat, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.tmpKK, double, K_max_p * K_max_p * sizeof(double));
    CARVE(ws.A1_proj, double, K_max_p * L_max_p * sizeof(double));
    CARVE(ws.A2_proj, double, K_max_p * L_max_p * sizeof(double));
    CARVE(ws.A1_S2, double, K_max_p * L_max_p * sizeof(double));
    CARVE(ws.U, double, (size_t)G * L_max_p * sizeof(double));
    CARVE(ws.v_tmp, double, K_max_p * sizeof(double));
    CARVE(ws.wX1, double, K_max_p * sizeof(double));
    CARVE(ws.wX2, double, K_max_p * sizeof(double));
#undef CARVE

    SpecOut results[8];
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t t0 = mach_absolute_time();

    memset(ws.y_pres, 0, GT);
    memset(ws.e_ok, 0, GT);
    for (uint64_t r = 0; r < N_obs; ++r) {
        size_t pos = (size_t)firm_id[r] * (size_t)T + (size_t)time_idx[r];
        if (ws.y_pres[pos]) {
            munmap(arena, ws_bytes);
            munmap(mapped, file_size);
            return 3;
        }
        ws.y_pres[pos] = 1;
        ws.e_ok[pos] = exog_ok[r] ? 1 : 0;
        ws.y_grid[pos] = y_raw[r];
        memcpy(&ws.X_grid[pos * (size_t)K_exog], &X_exog[r * (size_t)K_exog],
               (size_t)K_exog * sizeof(double));
    }

    for (size_t s = 0; s < n_specs; ++s) {
        int rc = run_spec_neon(&ws, (size_t)G, (size_t)T, (size_t)P, (size_t)K_exog,
                               &specs[s], &results[s]);
        if (rc != 0) {
            munmap(arena, ws_bytes);
            munmap(mapped, file_size);
            return rc;
        }
    }

    uint64_t t1 = mach_absolute_time();
    double compute_ms = ((double)(t1 - t0) * (double)tb.numer) / ((double)tb.denom * 1e6);

    for (size_t s = 0; s < n_specs; ++s) print_spec(&results[s]);
    printf("COMPUTE_MS=%.6f\n", compute_ms);

    munmap(arena, ws_bytes);
    munmap(mapped, file_size);
    return 0;
}
