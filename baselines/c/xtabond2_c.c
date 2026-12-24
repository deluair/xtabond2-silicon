/*
 * Scalar C baseline for xtabond2-silicon.
 *
 * Implements Arellano-Bond (1991) Difference GMM, Blundell-Bond (1998) System GMM,
 * Windmeijer (2005) finite-sample corrected 2-step VCE, Hansen J overidentification test,
 * Arellano-Bond AR(1)/AR(2) serial correlation tests, and Roodman (2009) lag-truncation
 * & instrument-collapsing sweeps from raw `XTB20001` binary payloads.
 *
 * Timer boundary: file mmap, validation, and single anonymous workspace mmap occur
 * BEFORE t_start (matching dist/xtabond2_arm64 and xtabond2_c_simd.c).
 */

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

/* Bit-exact IEEE-754 finiteness check that remains active under -ffast-math */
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
        if (frac_bits != 0) {
            printf("%snan\n", prefix);
        } else if (bits >> 63) {
            printf("%s-inf\n", prefix);
        } else {
            printf("%sinf\n", prefix);
        }
        return;
    }
    if (val == 0.0) {
        val = 0.0; /* normalize -0.0 */
    }
    printf("%s%.16e\n", prefix, val);
}

static inline size_t align16(size_t n) {
    return (n + 15U) & ~15U;
}

static inline size_t pad4(size_t n) {
    return (n + 3U) & ~3U;
}

/*
 * Scale-invariant equilibrated symmetric generalized inverse:
 *   D = diag(1/sqrt(|A_ii|)) (0 where A_ii == 0), A_eq = D A D.
 * Fast-path Cholesky SPD inverse (A_eq = L L', M = L^{-1}, A_eq^{-1} = M' M)
 * verified by pivot guard (diag > 1e-12) and condition bound (tr(A_eq^{-1}) * n < 1e12,
 * proving lambda_min(A_eq) > 1e-12 * lambda_max(A_eq)), with automatic fallback to
 * Cyclic Jacobi eigendecomposition (rcond = 1e-12) and explicit convergence verification.
 * Returns numerical rank >= 0, or -1 on non-finite input or Jacobi non-convergence.
 */
static int sym_pinv_jacobi(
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

    /* Fast-path Cholesky on equilibrated unit-diagonal matrix A_eq = D A D */
    int spd_ok = all_pos_diag;
    if (spd_ok) {
        for (size_t i = 0; i < n; ++i) {
            double *li = &A_work[i * stride];
            double si = scale_vec[i];
            for (size_t j = 0; j < i; ++j) {
                const double *lj = &A_work[j * stride];
                double aij = 0.5 * (A_in[i * stride + j] + A_in[j * stride + i]);
                if (!f64_is_finite(aij)) return -1;
                double sum = aij * si * scale_vec[j];
                for (size_t k = 0; k < j; ++k) sum -= li[k] * lj[k];
                li[j] = sum / lj[j];
            }
            double diag = 1.0;
            for (size_t k = 0; k < i; ++k) diag -= li[k] * li[k];
            if (!f64_is_finite(diag) || diag <= RCOND_TOL) {
                spd_ok = 0;
                break;
            }
            li[i] = sqrt(diag);
        }
    }

    if (spd_ok) {
        /* Compute M = L^{-1} row-by-row in V_T */
        memset(V_T, 0, n * stride * sizeof(double));
        for (size_t i = 0; i < n; ++i) {
            const double *li = &A_work[i * stride];
            double inv_d = 1.0 / li[i];
            double *mi = &V_T[i * stride];
            for (size_t k = 0; k < i; ++k) {
                double s = -li[k] * inv_d;
                const double *mk = &V_T[k * stride];
                for (size_t j = 0; j <= k; ++j) mi[j] += s * mk[j];
            }
            mi[i] = inv_d;
        }
        /* A_eq^{-1} = M' M (upper triangle + mirror, matching ARM64/SIMD C work) */
        memset(A_pinv, 0, n * stride * sizeof(double));
        for (size_t r = 0; r < n; ++r) {
            const double *mr = &V_T[r * stride];
            for (size_t i = 0; i <= r; ++i) {
                double mri = mr[i];
                double *dst = &A_pinv[i * stride];
                for (size_t j = i; j <= r; ++j) dst[j] += mri * mr[j];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < i; ++j) {
                A_pinv[i * stride + j] = A_pinv[j * stride + i];
            }
        }
        /* Unified rank guarantee: tr(A_eq^{-1}) * n < 1e12 => lambda_min > 1e-12 * lambda_max */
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

    /* Fallback: full Cyclic Jacobi symmetric eigendecomposition on equilibrated A_eq */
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
                double t;
                if (tau >= 0.0) {
                    t = 1.0 / (tau + sqrt(1.0 + tau * tau));
                } else {
                    t = -1.0 / (-tau + sqrt(1.0 + tau * tau));
                }
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                double *rp = &A_work[p * stride];
                double *rq = &A_work[q * stride];
                for (size_t k = 0; k < n; ++k) {
                    double apk = rp[k];
                    double aqk = rq[k];
                    rp[k] = c * apk - s * aqk;
                    rq[k] = s * apk + c * aqk;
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
                for (size_t k = 0; k < n; ++k) {
                    double vpk = vp[k];
                    double vqk = vq[k];
                    vp[k] = c * vpk - s * vqk;
                    vq[k] = s * vpk + c * vqk;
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
            double s = inv_ev * vj[r];
            double *dst = &A_pinv[r * stride];
            for (size_t c = 0; c < n; ++c) {
                dst[c] += s * vj[c];
            }
        }
    }
    for (size_t r = 0; r < n; ++r) {
        double sr = scale_vec[r];
        double *dst = &A_pinv[r * stride];
        for (size_t c = 0; c < n; ++c) {
            dst[c] *= sr * scale_vec[c];
        }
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
    uint64_t n_diff;
    uint64_t n_lev;
    uint64_t n_firms;
    uint64_t K;
    uint64_t L;
    int s1_rank;
    int s2_rank;
    int df;
    double b1[80];
    double se1[80];
    double b2[80];
    double se2_unc[80];
    double se2_wc[80];
    double hansen_j;
    double ar1_1;
    double ar2_1;
    double ar1_2;
    double ar2_2;
} SpecOut;

/* Workspace layout carved from one anonymous mmap */
typedef struct {
    uint8_t *y_pres;      /* G * T */
    uint8_t *e_ok;        /* G * T */
    double *y_grid;       /* G * T */
    double *X_grid;       /* G * T * K_exog */
    uint32_t *diff_ts;    /* T */
    uint32_t *lev_ts;     /* T */
    uint8_t *lev_valid;   /* T */
    uint32_t *diff_off;   /* T */
    double *y_i;          /* 2*T */
    double *X_i;          /* 2*T * K_max_p */
    double *Z_i;          /* 2*T * L_max_p */
    double *HZ_i;         /* 2*T * L_max_p */
    double *e_i;          /* 2*T */
    double *w_d;          /* T */
    double *zw_i;         /* 2*T */
    double *S1;           /* L_max_p * L_max_p */
    double *W1;           /* L_max_p * L_max_p */
    double *S2;           /* L_max_p * L_max_p */
    double *W2;           /* L_max_p * L_max_p */
    double *J_work;       /* L_max_p * L_max_p */
    double *J_VT;         /* L_max_p * L_max_p */
    double *J_eig;        /* L_max_p */
    double *J_scale;      /* L_max_p */
    size_t L_max_p;
    size_t K_max_p;
    double *ZX;           /* L_max_p * K_max_p */
    double *Zy;           /* L_max_p */
    double *WZX;          /* L_max_p * K_max_p */
    double *B_mat;        /* K_max_p * K_max_p */
    double *B_inv;        /* K_max_p * K_max_p */
    double *A1_proj;      /* K_max_p * L_max_p */
    double *A2_proj;      /* K_max_p * L_max_p */
    double *A1_S2;        /* K_max_p * L_max_p */
    double *V1;           /* K_max_p * K_max_p */
    double *V2;           /* K_max_p * K_max_p */
    double *V_W;          /* K_max_p * K_max_p */
    double *D_inner;      /* L_max_p * K_max_p */
    double *D_mat;        /* K_max_p * K_max_p */
    double *tmpKK;        /* K_max_p * K_max_p */
    double *U;            /* G * L_max_p */
    double *Ze2;          /* L_max_p */
    double *w_vec;        /* L_max_p */
    double *u_tmp;        /* L_max_p */
    double *v_tmp;        /* K_max_p */
    double *wX1;          /* K_max_p */
    double *wX2;          /* K_max_p */
    double *Ze_we1;       /* L_max_p */
    double *Ze_we2;       /* L_max_p */
} Workspace;

static size_t assemble_firm(
    const Workspace *ws,
    size_t g,
    size_t T,
    size_t P,
    size_t K_exog,
    int is_sys,
    size_t max_l,
    int collapse,
    size_t n_diff_gmm,
    size_t n_lev_gmm,
    size_t K_pad,
    size_t L_pad,
    size_t *out_nd,
    size_t *out_nl
) {
    const uint8_t *yp = &ws->y_pres[g * T];
    const uint8_t *eo = &ws->e_ok[g * T];
    const double *yg = &ws->y_grid[g * T];
    const double *Xg = &ws->X_grid[g * T * K_exog];

    for (size_t t = 0; t < T; ++t) ws->lev_valid[t] = 0;
    for (size_t t = P; t < T; ++t) {
        if (!eo[t]) continue;
        int ok = 1;
        for (size_t j = 0; j <= P; ++j) {
            if (!yp[t - j]) { ok = 0; break; }
        }
        ws->lev_valid[t] = (uint8_t)ok;
    }

    size_t nd = 0, nl = 0;
    for (size_t t = P + 1; t < T; ++t) {
        if (ws->lev_valid[t] && ws->lev_valid[t - 1]) {
            ws->diff_ts[nd++] = (uint32_t)t;
        }
    }
    if (is_sys) {
        for (size_t t = P; t < T; ++t) {
            if (ws->lev_valid[t]) {
                ws->lev_ts[nl++] = (uint32_t)t;
            }
        }
    }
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
        for (size_t j = 1; j <= P; ++j) {
            xr[j - 1] = yg[t - j] - yg[t - j - 1];
        }
        const double *xt = &Xg[t * K_exog];
        const double *xtm1 = &Xg[(t - 1) * K_exog];
        for (size_t c = 0; c < K_exog; ++c) {
            double dx = xt[c] - xtm1[c];
            xr[P + c] = dx;
            zr[iv_off + c] = dx;
        }
        size_t lim_l = (t < max_l) ? t : max_l;
        if (collapse) {
            for (size_t lag = 2; lag <= lim_l; ++lag) {
                if (yp[t - lag]) zr[lag - 2] = yg[t - lag];
            }
        } else {
            size_t base_c = ws->diff_off[t];
            for (size_t lag = 2; lag <= lim_l; ++lag) {
                if (yp[t - lag]) zr[base_c + (lag - 2)] = yg[t - lag];
            }
        }
    }

    for (size_t jdx = 0; jdx < nl; ++jdx) {
        size_t t = ws->lev_ts[jdx];
        size_t r = nd + jdx;
        ws->y_i[r] = yg[t];
        double *xr = &ws->X_i[r * K_pad];
        double *zr = &ws->Z_i[r * L_pad];
        for (size_t j = 1; j <= P; ++j) {
            xr[j - 1] = yg[t - j];
        }
        const double *xt = &Xg[t * K_exog];
        for (size_t c = 0; c < K_exog; ++c) {
            xr[P + c] = xt[c];
        }
        xr[P + K_exog] = 1.0;
        if (t >= 2 && yp[t - 1] && yp[t - 2]) {
            double dy_l1 = yg[t - 1] - yg[t - 2];
            if (collapse) {
                zr[n_diff_gmm] = dy_l1;
            } else {
                zr[n_diff_gmm + (t - 2)] = dy_l1;
            }
        }
        zr[iv_off + K_exog] = 1.0;
    }

    return nr;
}

static int run_spec(
    Workspace *ws,
    size_t G,
    size_t T,
    size_t P,
    size_t K_exog,
    const SpecCfg *cfg,
    SpecOut *out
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

    /* Pass 1: S1 = sum Z_i' H_i Z_i, ZX = sum Z_i' X_i, Zy = sum Z_i' y_i */
    for (size_t g = 0; g < G; ++g) {
        size_t nd = 0, nl = 0;
        size_t nr = assemble_firm(ws, g, T, P, K_exog, is_sys, max_l, collapse,
                                  n_diff_gmm, n_lev_gmm, K_pad, L_pad, &nd, &nl);
        if (nr == 0) continue;
        n_firms_act++;
        n_diff_tot += nd;
        n_lev_tot += nl;

        /* Build HZ_i */
        for (size_t a = 0; a < nd; ++a) {
            const double *za = &ws->Z_i[a * L_pad];
            double *hza = &ws->HZ_i[a * L_pad];
            int has_prev = (a > 0 && ws->diff_ts[a] - ws->diff_ts[a - 1] == 1);
            int has_next = (a + 1 < nd && ws->diff_ts[a + 1] - ws->diff_ts[a] == 1);
            const double *zp = has_prev ? &ws->Z_i[(a - 1) * L_pad] : NULL;
            const double *zn = has_next ? &ws->Z_i[(a + 1) * L_pad] : NULL;
            for (size_t c = 0; c < L; ++c) {
                double v = 2.0 * za[c];
                if (has_prev) v -= zp[c];
                if (has_next) v -= zn[c];
                hza[c] = v;
            }
        }
        for (size_t jdx = 0; jdx < nl; ++jdx) {
            memcpy(&ws->HZ_i[(nd + jdx) * L_pad], &ws->Z_i[(nd + jdx) * L_pad], L * sizeof(double));
        }

        /* Accumulate Zy, ZX, S1 */
        for (size_t r = 0; r < nr; ++r) {
            const double *zr = &ws->Z_i[r * L_pad];
            const double *hzr = &ws->HZ_i[r * L_pad];
            const double *xr = &ws->X_i[r * K_pad];
            double yr = ws->y_i[r];
            for (size_t p = 0; p < L; ++p) {
                double zp = zr[p];
                if (zp == 0.0) continue;
                ws->Zy[p] += zp * yr;
                double *zxp = &ws->ZX[p * K_pad];
                for (size_t k = 0; k < K; ++k) {
                    zxp[k] += zp * xr[k];
                }
                double *s1p = &ws->S1[p * L_pad];
                for (size_t q = 0; q < L; ++q) {
                    s1p[q] += zp * hzr[q];
                }
            }
        }
    }

    if (n_diff_tot == 0 || n_firms_act < 2) return 4;

    /* W1 = pinv(S1) */
    int s1_rank = sym_pinv_jacobi(ws->S1, ws->W1, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, L, L_pad);
    if (s1_rank < 0) return 5;
    if (s1_rank < (int)K) return 4;

    /* WZX = W1 @ ZX [L x K] */
    for (size_t p = 0; p < L; ++p) {
        const double *w1p = &ws->W1[p * L_pad];
        double *dst = &ws->WZX[p * K_pad];
        for (size_t k = 0; k < K; ++k) dst[k] = 0.0;
        for (size_t q = 0; q < L; ++q) {
            double w = w1p[q];
            const double *zxq = &ws->ZX[q * K_pad];
            for (size_t k = 0; k < K; ++k) dst[k] += w * zxq[k];
        }
    }

    /* B1 = ZX' @ WZX [K x K] */
    memset(ws->B_mat, 0, K * K_pad * sizeof(double));
    for (size_t q = 0; q < L; ++q) {
        const double *zxq = &ws->ZX[q * K_pad];
        const double *wzxq = &ws->WZX[q * K_pad];
        for (size_t i = 0; i < K; ++i) {
            double zi = zxq[i];
            double *bi = &ws->B_mat[i * K_pad];
            for (size_t j = 0; j < K; ++j) bi[j] += zi * wzxq[j];
        }
    }

    int b1_rank = sym_pinv_jacobi(ws->B_mat, ws->B_inv, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, K, K_pad);
    if (b1_rank < 0) return 5;
    if (b1_rank < (int)K) return 4;

    /* A1_proj = B1_inv @ WZX' [K x L] */
    for (size_t i = 0; i < K; ++i) {
        const double *bi = &ws->B_inv[i * K_pad];
        double *ai = &ws->A1_proj[i * L_pad];
        for (size_t p = 0; p < L; ++p) {
            const double *wzxp = &ws->WZX[p * K_pad];
            double sum = 0.0;
            for (size_t j = 0; j < K; ++j) sum += bi[j] * wzxp[j];
            ai[p] = sum;
        }
    }

    /* b1 = A1_proj @ Zy */
    for (size_t i = 0; i < K; ++i) {
        const double *ai = &ws->A1_proj[i * L_pad];
        double sum = 0.0;
        for (size_t p = 0; p < L; ++p) sum += ai[p] * ws->Zy[p];
        if (!f64_is_finite(sum)) return 5;
        out->b1[i] = sum;
    }

    /* Pass 2: 1-step residuals, store U[idx_f] = Z_i' e1_i, accumulate 1-step AR(1)/AR(2) stats */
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
            const double *xr = &ws->X_i[r * K_pad];
            double xb = 0.0;
            for (size_t k = 0; k < K; ++k) xb += xr[k] * out->b1[k];
            double er = ws->y_i[r] - xb;
            ws->e_i[r] = er;
            const double *zr = &ws->Z_i[r * L_pad];
            for (size_t p = 0; p < L; ++p) ug[p] += zr[p] * er;
        }

        /* AR(1) and AR(2) on diff residuals */
        double we1 = 0.0, we2 = 0.0;
        for (size_t a = 0; a < nd; ++a) {
            uint32_t ta = ws->diff_ts[a];
            double w1 = 0.0, w2 = 0.0;
            if (a >= 1 && ws->diff_ts[a - 1] == ta - 1) w1 = ws->e_i[a - 1];
            if (a >= 2 && ws->diff_ts[a - 2] == ta - 2) {
                w2 = ws->e_i[a - 2];
            } else if (a >= 1 && ws->diff_ts[a - 1] == ta - 2) {
                w2 = ws->e_i[a - 1];
            }
            we1 += w1 * ws->e_i[a];
            we2 += w2 * ws->e_i[a];
            const double *xa = &ws->X_i[a * K_pad];
            if (w1 != 0.0) {
                for (size_t k = 0; k < K; ++k) ws->wX1[k] += w1 * xa[k];
            }
            if (w2 != 0.0) {
                for (size_t k = 0; k < K; ++k) ws->wX2[k] += w2 * xa[k];
            }
        }
        ar1_num1 += we1;
        ar1_d1_1 += we1 * we1;
        ar2_num1 += we2;
        ar2_d1_1 += we2 * we2;
        for (size_t p = 0; p < L; ++p) {
            ws->Ze_we1[p] += ug[p] * we1;
            ws->Ze_we2[p] += ug[p] * we2;
        }
        f_act++;
    }

    /* S2 = U' @ U [L x L] (upper triangle + mirror, matching ARM64 & SIMD C) */
    memset(ws->S2, 0, L * L_pad * sizeof(double));
    for (size_t f = 0; f < f_act; ++f) {
        const double *uf = &ws->U[f * L_pad];
        for (size_t p = 0; p < L; ++p) {
            double up = uf[p];
            double *s2p = &ws->S2[p * L_pad];
            for (size_t q = p; q < L; ++q) {
                s2p[q] += up * uf[q];
            }
        }
    }
    for (size_t p = 0; p < L; ++p) {
        for (size_t q = 0; q < p; ++q) {
            ws->S2[p * L_pad + q] = ws->S2[q * L_pad + p];
        }
    }

    /* V1 = A1_proj @ S2 @ A1_proj' */
    for (size_t i = 0; i < K; ++i) {
        const double *ai = &ws->A1_proj[i * L_pad];
        double *dst = &ws->A1_S2[i * L_pad];
        for (size_t q = 0; q < L; ++q) dst[q] = 0.0;
        for (size_t p = 0; p < L; ++p) {
            double aip = ai[p];
            const double *s2p = &ws->S2[p * L_pad];
            for (size_t q = 0; q < L; ++q) dst[q] += aip * s2p[q];
        }
    }
    for (size_t i = 0; i < K; ++i) {
        const double *a1s = &ws->A1_S2[i * L_pad];
        for (size_t j = 0; j < K; ++j) {
            const double *aj = &ws->A1_proj[j * L_pad];
            double sum = 0.0;
            for (size_t q = 0; q < L; ++q) sum += a1s[q] * aj[q];
            ws->V1[i * K_pad + j] = sum;
        }
        double diag = ws->V1[i * K_pad + i];
        out->se1[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    /* Finish 1-step AR(1) and AR(2) */
    {
        double d2_1 = 0.0, d3_1 = 0.0, d2_2 = 0.0, d3_2 = 0.0;
        for (size_t i = 0; i < K; ++i) {
            const double *ai = &ws->A1_proj[i * L_pad];
            double az1 = 0.0, az2 = 0.0;
            for (size_t p = 0; p < L; ++p) {
                az1 += ai[p] * ws->Ze_we1[p];
                az2 += ai[p] * ws->Ze_we2[p];
            }
            d2_1 += ws->wX1[i] * az1;
            d2_2 += ws->wX2[i] * az2;
            double v1x1 = 0.0, v1x2 = 0.0;
            const double *vi = &ws->V1[i * K_pad];
            for (size_t j = 0; j < K; ++j) {
                v1x1 += vi[j] * ws->wX1[j];
                v1x2 += vi[j] * ws->wX2[j];
            }
            d3_1 += ws->wX1[i] * v1x1;
            d3_2 += ws->wX2[i] * v1x2;
        }
        double den1 = ar1_d1_1 - 2.0 * d2_1 + d3_1;
        double den2 = ar2_d1_1 - 2.0 * d2_2 + d3_2;
        out->ar1_1 = (f64_is_finite(den1) && den1 > 0.0) ? (ar1_num1 / sqrt(den1)) : f64_qnan();
        out->ar2_1 = (f64_is_finite(den2) && den2 > 0.0) ? (ar2_num1 / sqrt(den2)) : f64_qnan();
    }

    /* 2-step GMM: W2 = pinv(S2) */
    int s2_rank = sym_pinv_jacobi(ws->S2, ws->W2, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, L, L_pad);
    if (s2_rank < 0) return 5;
    if (s2_rank < (int)K) return 4;

    /* WZX = W2 @ ZX */
    for (size_t p = 0; p < L; ++p) {
        const double *w2p = &ws->W2[p * L_pad];
        double *dst = &ws->WZX[p * K_pad];
        for (size_t k = 0; k < K; ++k) dst[k] = 0.0;
        for (size_t q = 0; q < L; ++q) {
            double w = w2p[q];
            const double *zxq = &ws->ZX[q * K_pad];
            for (size_t k = 0; k < K; ++k) dst[k] += w * zxq[k];
        }
    }

    /* B2 = ZX' @ WZX */
    memset(ws->B_mat, 0, K * K_pad * sizeof(double));
    for (size_t q = 0; q < L; ++q) {
        const double *zxq = &ws->ZX[q * K_pad];
        const double *wzxq = &ws->WZX[q * K_pad];
        for (size_t i = 0; i < K; ++i) {
            double zi = zxq[i];
            double *bi = &ws->B_mat[i * K_pad];
            for (size_t j = 0; j < K; ++j) bi[j] += zi * wzxq[j];
        }
    }

    int b2_rank = sym_pinv_jacobi(ws->B_mat, ws->V2, ws->J_work, ws->J_VT, ws->J_eig, ws->J_scale, K, K_pad);
    if (b2_rank < 0) return 5;
    if (b2_rank < (int)K) return 4;

    /* A2_proj = V2 @ WZX' [K x L] */
    for (size_t i = 0; i < K; ++i) {
        const double *bi = &ws->V2[i * K_pad];
        double *ai = &ws->A2_proj[i * L_pad];
        for (size_t p = 0; p < L; ++p) {
            const double *wzxp = &ws->WZX[p * K_pad];
            double sum = 0.0;
            for (size_t j = 0; j < K; ++j) sum += bi[j] * wzxp[j];
            ai[p] = sum;
        }
    }

    /* b2 = A2_proj @ Zy */
    for (size_t i = 0; i < K; ++i) {
        const double *ai = &ws->A2_proj[i * L_pad];
        double sum = 0.0;
        for (size_t p = 0; p < L; ++p) sum += ai[p] * ws->Zy[p];
        if (!f64_is_finite(sum)) return 5;
        out->b2[i] = sum;
        double diag = ws->V2[i * K_pad + i];
        out->se2_unc[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    /* Ze2 = Zy - ZX @ b2 (exact, avoids extra firm pass before w_vec!) */
    for (size_t p = 0; p < L; ++p) {
        const double *zxp = &ws->ZX[p * K_pad];
        double xb = 0.0;
        for (size_t k = 0; k < K; ++k) xb += zxp[k] * out->b2[k];
        ws->Ze2[p] = ws->Zy[p] - xb;
    }

    /* w_vec = W2 @ Ze2, Hansen J = Ze2' @ w_vec */
    double hansen_j = 0.0;
    for (size_t p = 0; p < L; ++p) {
        const double *w2p = &ws->W2[p * L_pad];
        double sum = 0.0;
        for (size_t q = 0; q < L; ++q) sum += w2p[q] * ws->Ze2[q];
        ws->w_vec[p] = sum;
        hansen_j += ws->Ze2[p] * sum;
    }
    out->hansen_j = hansen_j;

    /* Pass 3: Windmeijer (2005) D_inner AND 2-step AR(1)/AR(2) in ONE firm pass */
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
        double s_i = 0.0;
        for (size_t p = 0; p < L; ++p) s_i += ug[p] * ws->w_vec[p];

        /* zw_i = Z_i @ w_vec, v_tmp = X_i' @ zw_i, and e2_i = y_i - X_i @ b2, u2 = Z_i' @ e2_i */
        memset(ws->v_tmp, 0, K_pad * sizeof(double));
        memset(ws->u_tmp, 0, L_pad * sizeof(double));
        for (size_t r = 0; r < nr; ++r) {
            const double *zr = &ws->Z_i[r * L_pad];
            const double *xr = &ws->X_i[r * K_pad];
            double zw = 0.0;
            for (size_t p = 0; p < L; ++p) zw += zr[p] * ws->w_vec[p];
            double xb = 0.0;
            for (size_t k = 0; k < K; ++k) {
                ws->v_tmp[k] += xr[k] * zw;
                xb += xr[k] * out->b2[k];
            }
            double e2r = ws->y_i[r] - xb;
            ws->e_i[r] = e2r;
            for (size_t p = 0; p < L; ++p) {
                double zrp = zr[p];
                if (zrp == 0.0) continue;
                ws->u_tmp[p] += zrp * e2r;
                double s_z = s_i * zrp;
                double *dp = &ws->D_inner[p * K_pad];
                for (size_t k = 0; k < K; ++k) dp[k] += s_z * xr[k];
            }
        }
        /* D_inner += u_i @ v_i' */
        for (size_t p = 0; p < L; ++p) {
            double up = ug[p];
            double *dp = &ws->D_inner[p * K_pad];
            for (size_t k = 0; k < K; ++k) dp[k] += up * ws->v_tmp[k];
        }

        /* 2-step AR(1)/AR(2) */
        double we1 = 0.0, we2 = 0.0;
        for (size_t a = 0; a < nd; ++a) {
            uint32_t ta = ws->diff_ts[a];
            double w1 = 0.0, w2 = 0.0;
            if (a >= 1 && ws->diff_ts[a - 1] == ta - 1) w1 = ws->e_i[a - 1];
            if (a >= 2 && ws->diff_ts[a - 2] == ta - 2) {
                w2 = ws->e_i[a - 2];
            } else if (a >= 1 && ws->diff_ts[a - 1] == ta - 2) {
                w2 = ws->e_i[a - 1];
            }
            we1 += w1 * ws->e_i[a];
            we2 += w2 * ws->e_i[a];
            const double *xa = &ws->X_i[a * K_pad];
            if (w1 != 0.0) {
                for (size_t k = 0; k < K; ++k) ws->wX1[k] += w1 * xa[k];
            }
            if (w2 != 0.0) {
                for (size_t k = 0; k < K; ++k) ws->wX2[k] += w2 * xa[k];
            }
        }
        ar1_num2 += we1;
        ar1_d1_2 += we1 * we1;
        ar2_num2 += we2;
        ar2_d1_2 += we2 * we2;
        for (size_t p = 0; p < L; ++p) {
            ws->Ze_we1[p] += ws->u_tmp[p] * we1;
            ws->Ze_we2[p] += ws->u_tmp[p] * we2;
        }
        f_act++;
    }

    /* D = A2_proj @ D_inner [K x K] */
    for (size_t i = 0; i < K; ++i) {
        const double *ai = &ws->A2_proj[i * L_pad];
        double *di = &ws->D_mat[i * K_pad];
        for (size_t j = 0; j < K; ++j) di[j] = 0.0;
        for (size_t p = 0; p < L; ++p) {
            double aip = ai[p];
            const double *dp = &ws->D_inner[p * K_pad];
            for (size_t j = 0; j < K; ++j) di[j] += aip * dp[j];
        }
    }

    /* V_W = V2 + D @ V2 + V2 @ D' + D @ V1 @ D' */
    /* tmpKK = D @ V1 */
    for (size_t i = 0; i < K; ++i) {
        const double *di = &ws->D_mat[i * K_pad];
        double *ti = &ws->tmpKK[i * K_pad];
        for (size_t j = 0; j < K; ++j) ti[j] = 0.0;
        for (size_t m = 0; m < K; ++m) {
            double dim = di[m];
            const double *v1m = &ws->V1[m * K_pad];
            for (size_t j = 0; j < K; ++j) ti[j] += dim * v1m[j];
        }
    }
    for (size_t i = 0; i < K; ++i) {
        const double *di = &ws->D_mat[i * K_pad];
        const double *v2i = &ws->V2[i * K_pad];
        const double *ti = &ws->tmpKK[i * K_pad];
        for (size_t j = 0; j < K; ++j) {
            const double *dj = &ws->D_mat[j * K_pad];
            double dv2 = 0.0, v2dt = 0.0, dv1dt = 0.0;
            for (size_t m = 0; m < K; ++m) {
                dv2 += di[m] * ws->V2[m * K_pad + j];
                v2dt += v2i[m] * dj[m];
                dv1dt += ti[m] * dj[m];
            }
            ws->V_W[i * K_pad + j] = v2i[j] + dv2 + v2dt + dv1dt;
        }
        double diag = ws->V_W[i * K_pad + i];
        out->se2_wc[i] = (f64_is_finite(diag) && diag > 0.0) ? sqrt(diag) : f64_qnan();
    }

    /* Finish 2-step AR(1) and AR(2) using Windmeijer V_W */
    {
        double d2_1 = 0.0, d3_1 = 0.0, d2_2 = 0.0, d3_2 = 0.0;
        for (size_t i = 0; i < K; ++i) {
            const double *ai = &ws->A2_proj[i * L_pad];
            double az1 = 0.0, az2 = 0.0;
            for (size_t p = 0; p < L; ++p) {
                az1 += ai[p] * ws->Ze_we1[p];
                az2 += ai[p] * ws->Ze_we2[p];
            }
            d2_1 += ws->wX1[i] * az1;
            d2_2 += ws->wX2[i] * az2;
            double vwx1 = 0.0, vwx2 = 0.0;
            const double *vi = &ws->V_W[i * K_pad];
            for (size_t j = 0; j < K; ++j) {
                vwx1 += vi[j] * ws->wX1[j];
                vwx2 += vi[j] * ws->wX2[j];
            }
            d3_1 += ws->wX1[i] * vwx1;
            d3_2 += ws->wX2[i] * vwx2;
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
        single_spec = SWEEP_SPECS[0];
        specs = &single_spec; n_specs = 1;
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
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return 2;
    }
    size_t file_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)mapped;
    uint64_t magic = hdr[0];
    uint64_t G = hdr[1];
    uint64_t T = hdr[2];
    uint64_t P = hdr[3];
    uint64_t K_exog = hdr[4];
    uint64_t N_obs = hdr[5];
    uint64_t reserved = hdr[7];

    if (magic != MAGIC_U64 || reserved != 0 || G < 2 || G > 200000 ||
        T < 4 || T > 32 || P < 1 || P > 4 || T < P + 2 || K_exog < 1 || K_exog > 64 ||
        N_obs < 2 || N_obs > 5000000) {
        munmap(mapped, file_size);
        return 2;
    }

    /* Overflow-checked exact payload byte size */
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

    /* Validate bounds and IEEE-754 finiteness BEFORE compute timer */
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

    /* Compute max workspace dimensions (upper bound over both uncollapsed and collapsed specs) */
    size_t max_diff_gmm = 0;
    for (size_t t = (size_t)P + 1; t < (size_t)T; ++t) max_diff_gmm += (t - 1);
    if (max_diff_gmm < (size_t)T - 2) max_diff_gmm = (size_t)T - 2;
    size_t L_max = max_diff_gmm + ((size_t)T - 2) + (size_t)K_exog + 1;
    size_t K_max = (size_t)P + (size_t)K_exog + 1;
    size_t L_max_p = pad4(L_max);
    size_t K_max_p = pad4(K_max);
    size_t GT = (size_t)G * (size_t)T;

    size_t ws_bytes = 0;
    ws_bytes += align16(GT); /* y_pres */
    ws_bytes += align16(GT); /* e_ok */
    ws_bytes += align16(GT * sizeof(double)); /* y_grid */
    ws_bytes += align16(GT * (size_t)K_exog * sizeof(double)); /* X_grid */
    ws_bytes += align16((size_t)T * sizeof(uint32_t)); /* diff_ts */
    ws_bytes += align16((size_t)T * sizeof(uint32_t)); /* lev_ts */
    ws_bytes += align16((size_t)T); /* lev_valid */
    ws_bytes += align16((size_t)T * sizeof(uint32_t)); /* diff_off */
    ws_bytes += align16(2 * (size_t)T * sizeof(double)); /* y_i */
    ws_bytes += align16(2 * (size_t)T * K_max_p * sizeof(double)); /* X_i */
    ws_bytes += align16(2 * (size_t)T * L_max_p * sizeof(double)); /* Z_i */
    ws_bytes += align16(2 * (size_t)T * L_max_p * sizeof(double)); /* HZ_i */
    ws_bytes += align16(2 * (size_t)T * sizeof(double)); /* e_i */
    ws_bytes += align16((size_t)T * sizeof(double)); /* w_d */
    ws_bytes += align16(2 * (size_t)T * sizeof(double)); /* zw_i */
    ws_bytes += 6 * align16(L_max_p * L_max_p * sizeof(double)); /* S1,W1,S2,W2,J_work,J_VT */
    ws_bytes += 2 * align16(L_max_p * sizeof(double)); /* J_eig, J_scale */
    ws_bytes += 3 * align16(L_max_p * K_max_p * sizeof(double)); /* ZX,WZX,D_inner */
    ws_bytes += align16(L_max_p * sizeof(double)); /* Zy */
    ws_bytes += 7 * align16(K_max_p * K_max_p * sizeof(double)); /* B,Binv,V1,V2,VW,D,tmpKK */
    ws_bytes += 3 * align16(K_max_p * L_max_p * sizeof(double)); /* A1_proj,A2_proj,A1_S2 */
    ws_bytes += align16((size_t)G * L_max_p * sizeof(double)); /* U */
    ws_bytes += 5 * align16(L_max_p * sizeof(double)); /* Ze2,w_vec,u_tmp,Ze_we1,Ze_we2 */
    ws_bytes += 3 * align16(K_max_p * sizeof(double)); /* v_tmp,wX1,wX2 */

    uint8_t *arena = (uint8_t *)mmap(NULL, ws_bytes, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) {
        munmap(mapped, file_size);
        return 6;
    }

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
    CARVE(ws.lev_valid, uint8_t, (size_t)T);
    CARVE(ws.diff_off, uint32_t, (size_t)T * sizeof(uint32_t));
    CARVE(ws.y_i, double, 2 * (size_t)T * sizeof(double));
    CARVE(ws.X_i, double, 2 * (size_t)T * K_max_p * sizeof(double));
    CARVE(ws.Z_i, double, 2 * (size_t)T * L_max_p * sizeof(double));
    CARVE(ws.HZ_i, double, 2 * (size_t)T * L_max_p * sizeof(double));
    CARVE(ws.e_i, double, 2 * (size_t)T * sizeof(double));
    CARVE(ws.w_d, double, (size_t)T * sizeof(double));
    CARVE(ws.zw_i, double, 2 * (size_t)T * sizeof(double));
    CARVE(ws.S1, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.W1, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.S2, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.W2, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_work, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_VT, double, L_max_p * L_max_p * sizeof(double));
    CARVE(ws.J_eig, double, L_max_p * sizeof(double));
    CARVE(ws.J_scale, double, L_max_p * sizeof(double));
    CARVE(ws.ZX, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.WZX, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.D_inner, double, L_max_p * K_max_p * sizeof(double));
    CARVE(ws.Zy, double, L_max_p * sizeof(double));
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
    CARVE(ws.Ze2, double, L_max_p * sizeof(double));
    CARVE(ws.w_vec, double, L_max_p * sizeof(double));
    CARVE(ws.u_tmp, double, L_max_p * sizeof(double));
    CARVE(ws.Ze_we1, double, L_max_p * sizeof(double));
    CARVE(ws.Ze_we2, double, L_max_p * sizeof(double));
    CARVE(ws.v_tmp, double, K_max_p * sizeof(double));
    CARVE(ws.wX1, double, K_max_p * sizeof(double));
    CARVE(ws.wX2, double, K_max_p * sizeof(double));
#undef CARVE

    SpecOut results[8];

    /* Start aligned compute timer AFTER validation & workspace allocation */
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    uint64_t t0 = mach_absolute_time();

    /* Unpack raw observations into dense per-firm T-period grids */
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
        int rc = run_spec(&ws, (size_t)G, (size_t)T, (size_t)P, (size_t)K_exog,
                          &specs[s], &results[s]);
        if (rc != 0) {
            munmap(arena, ws_bytes);
            munmap(mapped, file_size);
            return rc;
        }
    }

    uint64_t t1 = mach_absolute_time();
    double compute_ms = ((double)(t1 - t0) * (double)tb.numer) / ((double)tb.denom * 1e6);

    for (size_t s = 0; s < n_specs; ++s) {
        print_spec(&results[s]);
    }
    printf("COMPUTE_MS=%.6f\n", compute_ms);

    munmap(arena, ws_bytes);
    munmap(mapped, file_size);
    return 0;
}
