"""Independent Python/NumPy/SciPy reference oracle for xtabond2-silicon.

Implements Arellano-Bond (1991) Difference GMM, Blundell-Bond (1998) System GMM,
Windmeijer (2005) finite-sample corrected 2-step VCE, Hansen J overidentification test,
Arellano-Bond AR(1)/AR(2) serial correlation tests, and Roodman (2009) lag-truncation
& instrument-collapsing sweeps from raw `XTB20001` binary payloads.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

MAGIC_U64 = 0x3130303032425458


@dataclass
class PanelData:
    G: int
    T: int
    P: int
    K_exog: int
    N_obs: int
    flags: int
    firm_id: np.ndarray
    time_idx: np.ndarray
    exog_ok: np.ndarray
    y_raw: np.ndarray
    X_exog: np.ndarray


@dataclass
class GmmResult:
    spec_name: str
    is_sys: int
    max_lag: int
    collapse: int
    n_diff: int
    n_lev: int
    n_firms: int
    K: int
    L: int
    s1_rank: int
    s2_rank: int
    df: int
    b1: np.ndarray
    se1: np.ndarray
    b2: np.ndarray
    se2_unc: np.ndarray
    se2_wc: np.ndarray
    hansen_j: float
    ar1_1: float
    ar2_1: float
    ar1_2: float
    ar2_2: float


def load_xtb2(path: pathlib.Path) -> PanelData:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError("Truncated XTB20001 header")
    magic, G, T, P, K_exog, N_obs, flags, reserved = struct.unpack_from("<8Q", raw, 0)
    if magic != MAGIC_U64 or reserved != 0:
        raise ValueError("Invalid XTB20001 magic or reserved header field")
    if G < 2 or T < 4 or P < 1 or P > 4 or T < P + 2 or K_exog < 1 or K_exog > 64 or N_obs < 2:
        raise ValueError("Invalid XTB20001 header dimensions")

    pad_u32 = 1 if (3 * N_obs) % 2 == 1 else 0
    off_f = 64
    off_t = off_f + 4 * N_obs
    off_ok = off_t + 4 * N_obs
    off_y = off_ok + 4 * (N_obs + pad_u32)
    off_x = off_y + 8 * N_obs
    expected = off_x + 8 * N_obs * K_exog
    if len(raw) != expected:
        raise ValueError(f"File size mismatch: {len(raw)} != {expected}")

    firm_id = np.frombuffer(raw, dtype="<u4", count=N_obs, offset=off_f).copy()
    time_idx = np.frombuffer(raw, dtype="<u4", count=N_obs, offset=off_t).copy()
    exog_ok = np.frombuffer(raw, dtype="<u4", count=N_obs, offset=off_ok).copy()
    y_raw = np.frombuffer(raw, dtype="<f8", count=N_obs, offset=off_y).copy()
    X_exog = np.frombuffer(raw, dtype="<f8", count=N_obs * K_exog, offset=off_x).reshape(N_obs, K_exog).copy()

    if np.any(firm_id >= G) or np.any(time_idx >= T):
        raise ValueError("Index out of bounds")
    if not np.all(np.isfinite(y_raw)) or not np.all(np.isfinite(X_exog)):
        raise ValueError("Non-finite input values")

    return PanelData(G, T, P, K_exog, N_obs, flags, firm_id, time_idx, exog_ok, y_raw, X_exog)


def sym_pinv(A: np.ndarray, rcond: float = 1e-12) -> tuple[np.ndarray, int]:
    """Scale-invariant equilibrated symmetric Moore-Penrose pseudoinverse with numerical rank."""
    S = 0.5 * (A + A.T)
    if not np.all(np.isfinite(S)):
        raise ValueError("Non-finite matrix in sym_pinv")
    abs_d = np.abs(np.diag(S))
    s = np.where(abs_d > 0.0, 1.0 / np.sqrt(np.where(abs_d > 0.0, abs_d, 1.0)), 0.0)
    if not np.any(s > 0.0):
        return np.zeros_like(S), 0
    S_eq = (S * s[:, None]) * s[None, :]
    w, V = np.linalg.eigh(S_eq)
    max_abs = float(np.max(np.abs(w))) if w.size > 0 else 0.0
    if max_abs == 0.0:
        return np.zeros_like(S), 0
    thresh = rcond * max_abs
    inv_w = np.where(w > thresh, 1.0 / np.where(w > thresh, w, 1.0), 0.0)
    rank = int(np.sum(w > thresh))
    G_eq = (V * inv_w) @ V.T
    return (G_eq * s[:, None]) * s[None, :], rank


def unpack_grids(data: PanelData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y_pres = np.zeros((data.G, data.T), dtype=np.uint8)
    e_ok = np.zeros((data.G, data.T), dtype=np.uint8)
    y_grid = np.zeros((data.G, data.T), dtype=np.float64)
    X_grid = np.zeros((data.G, data.T, data.K_exog), dtype=np.float64)
    for r in range(data.N_obs):
        g = int(data.firm_id[r])
        t = int(data.time_idx[r])
        if y_pres[g, t]:
            raise ValueError(f"Duplicate (firm, time) entry ({g}, {t})")
        y_pres[g, t] = 1
        e_ok[g, t] = 1 if data.exog_ok[r] else 0
        y_grid[g, t] = data.y_raw[r]
        X_grid[g, t, :] = data.X_exog[r, :]
    return y_pres, e_ok, y_grid, X_grid


def estimate_spec(
    data: PanelData,
    grids: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    is_sys: int,
    max_lag: int,
    collapse: int,
    spec_name: str = "custom",
) -> GmmResult:
    y_pres, e_ok, y_grid, X_grid = grids
    G, T, P, K_exog = data.G, data.T, data.P, data.K_exog
    max_l = (T - 1) if (max_lag == 0 or max_lag > T - 1) else max_lag
    if max_l < 2:
        raise ValueError("max_lag must be >= 2")

    diff_start = P + 1
    lev_start = P
    if collapse:
        n_diff_gmm = max_l - 1
    else:
        n_diff_gmm = sum(min(t, max_l) - 1 for t in range(diff_start, T))
    n_lev_gmm = (1 if collapse else (T - 2)) if is_sys else 0
    n_cons = 1 if is_sys else 0

    K = P + K_exog + n_cons
    L = n_diff_gmm + n_lev_gmm + K_exog + n_cons

    # Precompute diff GMM column offsets per t in diff_start..T-1
    diff_col_off = {}
    acc = 0
    for t in range(diff_start, T):
        diff_col_off[t] = acc
        acc += min(t, max_l) - 1

    firms = []
    n_diff_tot = 0
    n_lev_tot = 0
    n_firms_active = 0

    for g in range(G):
        # Level valid at t >= P iff exog_ok[g, t] and y_pres[g, t-j] for j=0..P
        lev_valid = np.zeros(T, dtype=np.uint8)
        for t in range(lev_start, T):
            if e_ok[g, t] and all(y_pres[g, t - j] for j in range(P + 1)):
                lev_valid[t] = 1
        diff_ts = [t for t in range(diff_start, T) if lev_valid[t] and lev_valid[t - 1]]
        lev_ts = [t for t in range(lev_start, T) if lev_valid[t]] if is_sys else []

        nd = len(diff_ts)
        nl = len(lev_ts)
        nr = nd + nl
        if nr == 0:
            continue
        n_firms_active += 1
        n_diff_tot += nd
        n_lev_tot += nl

        y_i = np.zeros(nr, dtype=np.float64)
        X_i = np.zeros((nr, K), dtype=np.float64)
        Z_i = np.zeros((nr, L), dtype=np.float64)

        for idx, t in enumerate(diff_ts):
            y_i[idx] = y_grid[g, t] - y_grid[g, t - 1]
            for j in range(1, P + 1):
                X_i[idx, j - 1] = y_grid[g, t - j] - y_grid[g, t - j - 1]
            X_i[idx, P : P + K_exog] = X_grid[g, t, :] - X_grid[g, t - 1, :]
            # Diff GMM instruments: y_{g, t-l} for l = 2..min(t, max_l)
            lim_l = min(t, max_l)
            if collapse:
                for lag in range(2, lim_l + 1):
                    if y_pres[g, t - lag]:
                        Z_i[idx, lag - 2] = y_grid[g, t - lag]
            else:
                base_c = diff_col_off[t]
                for lag in range(2, lim_l + 1):
                    if y_pres[g, t - lag]:
                        Z_i[idx, base_c + (lag - 2)] = y_grid[g, t - lag]
            # Standard IV (differenced exogenous regressors)
            Z_i[idx, n_diff_gmm + n_lev_gmm : n_diff_gmm + n_lev_gmm + K_exog] = X_i[idx, P : P + K_exog]

        for jdx, t in enumerate(lev_ts):
            r = nd + jdx
            y_i[r] = y_grid[g, t]
            for j in range(1, P + 1):
                X_i[r, j - 1] = y_grid[g, t - j]
            X_i[r, P : P + K_exog] = X_grid[g, t, :]
            X_i[r, P + K_exog] = 1.0
            if t >= 2 and y_pres[g, t - 1] and y_pres[g, t - 2]:
                dy_l1 = y_grid[g, t - 1] - y_grid[g, t - 2]
                if collapse:
                    Z_i[r, n_diff_gmm] = dy_l1
                else:
                    Z_i[r, n_diff_gmm + (t - 2)] = dy_l1
            Z_i[r, n_diff_gmm + n_lev_gmm + K_exog] = 1.0

        firms.append((y_i, X_i, Z_i, diff_ts, nd, nl))

    # Pass 1: S1 = sum Z_i' H_i Z_i, ZX = sum Z_i' X_i, Zy = sum Z_i' y_i
    S1 = np.zeros((L, L), dtype=np.float64)
    ZX = np.zeros((L, K), dtype=np.float64)
    Zy = np.zeros(L, dtype=np.float64)
    for y_i, X_i, Z_i, dts, nd, nl in firms:
        HZ_i = np.zeros_like(Z_i)
        for a in range(nd):
            HZ_i[a, :] = 2.0 * Z_i[a, :]
            if a > 0 and dts[a] - dts[a - 1] == 1:
                HZ_i[a, :] -= Z_i[a - 1, :]
            if a + 1 < nd and dts[a + 1] - dts[a] == 1:
                HZ_i[a, :] -= Z_i[a + 1, :]
        if nl > 0:
            HZ_i[nd:, :] = Z_i[nd:, :]
        S1 += Z_i.T @ HZ_i
        ZX += Z_i.T @ X_i
        Zy += Z_i.T @ y_i

    W1, s1_rank = sym_pinv(S1, rcond=1e-12)
    B1_mat = ZX.T @ W1 @ ZX
    B1_inv, b1_rank = sym_pinv(B1_mat, rcond=1e-12)
    if b1_rank < K:
        raise ValueError(f"Singular 1-step normal matrix (rank {b1_rank} < {K})")
    A1_proj = B1_inv @ (ZX.T @ W1)
    b1 = A1_proj @ Zy

    # Pass 2: 1-step residuals, U = [Z_i' e1_i], S2 = U' U
    U = np.zeros((len(firms), L), dtype=np.float64)
    e1_list = []
    for idx_f, (y_i, X_i, Z_i, dts, nd, nl) in enumerate(firms):
        e1 = y_i - X_i @ b1
        e1_list.append(e1)
        U[idx_f, :] = Z_i.T @ e1
    S2 = U.T @ U

    # 1-step robust VCE
    V1 = A1_proj @ S2 @ A1_proj.T

    # 2-step optimal GMM
    W2, s2_rank = sym_pinv(S2, rcond=1e-12)
    B2_mat = ZX.T @ W2 @ ZX
    B2_inv, b2_rank = sym_pinv(B2_mat, rcond=1e-12)
    if b2_rank < K:
        raise ValueError(f"Singular 2-step normal matrix (rank {b2_rank} < {K})")
    A2_proj = B2_inv @ (ZX.T @ W2)
    b2 = A2_proj @ Zy
    V2 = B2_inv

    # Pass 3: 2-step residuals, Hansen J, Windmeijer (2005) D matrix
    Ze2 = np.zeros(L, dtype=np.float64)
    e2_list = []
    for y_i, X_i, Z_i, dts, nd, nl in firms:
        e2 = y_i - X_i @ b2
        e2_list.append(e2)
        Ze2 += Z_i.T @ e2
    w_vec = W2 @ Ze2
    hansen_j = float(Ze2 @ w_vec)

    D_inner = np.zeros((L, K), dtype=np.float64)
    for idx_f, (y_i, X_i, Z_i, dts, nd, nl) in enumerate(firms):
        u_i = U[idx_f, :]
        s_i = float(u_i @ w_vec)
        zw = Z_i @ w_vec
        v_i = X_i.T @ zw
        D_inner += (Z_i.T @ X_i) * s_i + np.outer(u_i, v_i)
    D = A2_proj @ D_inner
    V_W = V2 + D @ V2 + V2 @ D.T + D @ V1 @ D.T

    def ar_stat(e_list: list[np.ndarray], A_proj: np.ndarray, V_cov: np.ndarray, order: int) -> float:
        num = 0.0
        d1 = 0.0
        wX = np.zeros(K, dtype=np.float64)
        Ze_we = np.zeros(L, dtype=np.float64)
        for idx_f, (y_i, X_i, Z_i, dts, nd, nl) in enumerate(firms):
            e_full = e_list[idx_f]
            e_d = e_full[:nd]
            X_d = X_i[:nd]
            t_pos = {t: p for p, t in enumerate(dts)}
            w_d = np.zeros(nd, dtype=np.float64)
            for p, t in enumerate(dts):
                if (t - order) in t_pos:
                    w_d[p] = e_d[t_pos[t - order]]
            we = float(w_d @ e_d)
            num += we
            d1 += we * we
            wX += w_d @ X_d
            Ze_we += (Z_i.T @ e_full) * we
        d2 = -2.0 * float(wX @ A_proj @ Ze_we)
        d3 = float(wX @ V_cov @ wX)
        denom = d1 + d2 + d3
        return num / np.sqrt(denom) if denom > 0.0 else float("nan")

    ar1_1 = ar_stat(e1_list, A1_proj, V1, 1)
    ar2_1 = ar_stat(e1_list, A1_proj, V1, 2)
    ar1_2 = ar_stat(e2_list, A2_proj, V_W, 1)
    ar2_2 = ar_stat(e2_list, A2_proj, V_W, 2)

    def safe_se(V: np.ndarray) -> np.ndarray:
        d = np.diag(V)
        valid = np.isfinite(d) & (d > 0.0)
        return np.where(valid, np.sqrt(np.where(valid, d, 1.0)), np.nan)

    se1 = safe_se(V1)
    se2_unc = safe_se(V2)
    se2_wc = safe_se(V_W)
    df = max(0, s2_rank - K)

    return GmmResult(
        spec_name=spec_name,
        is_sys=is_sys,
        max_lag=max_l,
        collapse=collapse,
        n_diff=n_diff_tot,
        n_lev=n_lev_tot,
        n_firms=n_firms_active,
        K=K,
        L=L,
        s1_rank=s1_rank,
        s2_rank=s2_rank,
        df=df,
        b1=b1,
        se1=se1,
        b2=b2,
        se2_unc=se2_unc,
        se2_wc=se2_wc,
        hansen_j=hansen_j,
        ar1_1=ar1_1,
        ar2_1=ar2_1,
        ar1_2=ar1_2,
        ar2_2=ar2_2,
    )


SWEEP_SPECS = [
    ("diff_all", 0, 0, 0),
    ("diff_lag4", 0, 4, 0),
    ("diff_lag3", 0, 3, 0),
    ("diff_collapse", 0, 0, 1),
    ("sys_all", 1, 0, 0),
    ("sys_lag4", 1, 4, 0),
    ("sys_lag3", 1, 3, 0),
    ("sys_collapse", 1, 0, 1),
]


def run_mode(path: pathlib.Path, mode: str) -> tuple[list[GmmResult], float]:
    data = load_xtb2(path)
    t0 = time.perf_counter()
    grids = unpack_grids(data)
    if mode == "sweep":
        results = [
            estimate_spec(data, grids, is_sys, ml, col, name) for name, is_sys, ml, col in SWEEP_SPECS
        ]
    else:
        spec_map = {
            "diff": ("diff_all", 0, 0, 0),
            "diff_all": ("diff_all", 0, 0, 0),
            "diff_lag4": ("diff_lag4", 0, 4, 0),
            "diff_lag3": ("diff_lag3", 0, 3, 0),
            "diff_collapse": ("diff_collapse", 0, 0, 1),
            "sys": ("sys_all", 1, 0, 0),
            "sys_all": ("sys_all", 1, 0, 0),
            "sys_lag4": ("sys_lag4", 1, 4, 0),
            "sys_lag3": ("sys_lag3", 1, 3, 0),
            "sys_collapse": ("sys_collapse", 1, 0, 1),
        }
        if mode not in spec_map:
            raise ValueError(f"Unknown mode: {mode}")
        name, is_sys, ml, col = spec_map[mode]
        results = [estimate_spec(data, grids, is_sys, ml, col, name)]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return results, dt_ms


def format_result(r: GmmResult) -> str:
    lines = [
        f"SPEC={r.spec_name}",
        f"N_DIFF={r.n_diff}",
        f"N_LEV={r.n_lev}",
        f"N_FIRMS={r.n_firms}",
        f"K={r.K}",
        f"L={r.L}",
        f"S1_RANK={r.s1_rank}",
        f"S2_RANK={r.s2_rank}",
        f"DF={r.df}",
    ]
    for j in range(r.K):
        lines.append(f"B1_{j}={r.b1[j]:.16e}")
    for j in range(r.K):
        lines.append(f"SE1_{j}={r.se1[j]:.16e}")
    for j in range(r.K):
        lines.append(f"B2_{j}={r.b2[j]:.16e}")
    for j in range(r.K):
        lines.append(f"SE2_UNC_{j}={r.se2_unc[j]:.16e}")
    for j in range(r.K):
        lines.append(f"SE2_WC_{j}={r.se2_wc[j]:.16e}")
    lines.append(f"HANSEN_J={r.hansen_j:.16e}")
    lines.append(f"AR1_1={r.ar1_1:.16e}")
    lines.append(f"AR2_1={r.ar2_1:.16e}")
    lines.append(f"AR1_2={r.ar1_2:.16e}")
    lines.append(f"AR2_2={r.ar2_2:.16e}")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: xtabond2_ref.py <data.bin> [diff|sys|sweep|...]", file=sys.stderr)
        sys.exit(1)
    path = pathlib.Path(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) >= 3 else "diff"
    results, dt_ms = run_mode(path, mode)
    for r in results:
        print(format_result(r))
    print(f"COMPUTE_MS={dt_ms:.6f}")


if __name__ == "__main__":
    main()
