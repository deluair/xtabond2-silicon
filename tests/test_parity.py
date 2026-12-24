"""High-precision parity, Jacobi rank-deficiency, and malformed/NaN/singularity safety tests."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.python.xtabond2_ref import MAGIC_U64, load_xtb2, run_mode

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = REPO_ROOT / "dist" / "xtabond2_arm64"
C_SCALAR_BIN = REPO_ROOT / "build" / "xtabond2_c"
C_SIMD_BIN = REPO_ROOT / "build" / "xtabond2_c_simd"
C_SCALAR_FAST = REPO_ROOT / "build" / "xtabond2_c_fast"
C_SIMD_FAST = REPO_ROOT / "build" / "xtabond2_c_simd_fast"
ABDATA_BIN = REPO_ROOT / "data" / "abdata.bin"
NLSWORK_BIN = REPO_ROOT / "data" / "nlswork.bin"
STATA_ORACLE = REPO_ROOT / "benchmarks" / "stata_oracle.json"


def parse_output(stdout: str) -> dict[str, dict[str, float | int | str]]:
    specs: dict[str, dict[str, float | int | str]] = {}
    cur: dict[str, float | int | str] | None = None
    for ln in stdout.splitlines():
        if "=" not in ln or ln.startswith("COMPUTE_MS="):
            continue
        k, v = ln.split("=", 1)
        if k == "SPEC":
            cur = {"SPEC": v}
            specs[v] = cur
        elif cur is not None:
            if k in ("N_DIFF", "N_LEV", "N_FIRMS", "K", "L", "S1_RANK", "S2_RANK", "DF"):
                cur[k] = int(v)
            else:
                cur[k] = float(v)
    return specs


def rel_err(a: float, b: float) -> float:
    """True relative error (falls back to absolute error only when b == 0)."""
    if b == 0.0:
        return abs(a)
    return abs(a - b) / abs(b)


def pack_raw_xtb2(
    path: pathlib.Path,
    firm_ids: np.ndarray,
    time_idxs: np.ndarray,
    exog_ok: np.ndarray,
    y_raw: np.ndarray,
    X_exog: np.ndarray,
    G: int,
    T: int,
    P: int,
    flags: int = 0,
    reserved: int = 0,
    magic: int = MAGIC_U64,
) -> None:
    N_obs = len(firm_ids)
    K_exog = X_exog.shape[1]
    hdr = struct.pack("<8Q", magic, G, T, P, K_exog, N_obs, flags, reserved)
    pad = b"\x00\x00\x00\x00" if (3 * N_obs) % 2 == 1 else b""
    payload = (
        hdr
        + np.ascontiguousarray(firm_ids, dtype="<u4").tobytes()
        + np.ascontiguousarray(time_idxs, dtype="<u4").tobytes()
        + np.ascontiguousarray(exog_ok, dtype="<u4").tobytes()
        + pad
        + np.ascontiguousarray(y_raw, dtype="<f8").tobytes()
        + np.ascontiguousarray(X_exog, dtype="<f8").tobytes()
    )
    path.write_bytes(payload)


def test_statanow_parity_abdata_all_6_specs() -> None:
    oracle = json.loads(STATA_ORACLE.read_text(encoding="utf-8"))["datasets"]["abdata"]
    out = subprocess.check_output([str(ARM64_BIN), str(ABDATA_BIN), "sweep"], text=True)
    got_all = parse_output(out)

    for sp_name, exp in oracle.items():
        got = got_all[sp_name]
        assert got["L"] == exp["L"], f"{sp_name}: L mismatch"
        assert got["DF"] == exp["DF"], f"{sp_name}: DF mismatch"
        if "N" in exp:
            obs_key = "N_LEV" if sp_name.startswith("sys_") else "N_DIFF"
            assert got[obs_key] == exp["N"], f"{sp_name}: {obs_key} mismatch vs Stata N"
        if "Ng" in exp:
            assert got["N_FIRMS"] == exp["Ng"], f"{sp_name}: N_FIRMS mismatch vs Stata Ng"
        for k, ev in exp.items():
            if k in ("N", "Ng", "L", "DF"):
                continue
            gv = float(got[k])
            err = rel_err(gv, float(ev))
            assert err < 1e-9, f"abdata {sp_name} {k}: got={gv:.16e} stata={ev:.16e} rel={err:.2e}"


def test_statanow_parity_nlswork_diff_and_sys() -> None:
    oracle = json.loads(STATA_ORACLE.read_text(encoding="utf-8"))["datasets"]["nlswork"]
    for mode, sp_name in [("diff", "diff_all"), ("sys", "sys_all")]:
        out = subprocess.check_output([str(ARM64_BIN), str(NLSWORK_BIN), mode], text=True)
        got = parse_output(out)[sp_name]
        exp = oracle[sp_name]
        assert got["L"] == exp["L"]
        assert got["DF"] == exp["DF"]
        if "N" in exp:
            obs_key = "N_LEV" if sp_name.startswith("sys_") else "N_DIFF"
            assert got[obs_key] == exp["N"]
        if "Ng" in exp:
            assert got["N_FIRMS"] == exp["Ng"]
        for k, ev in exp.items():
            if k in ("N", "Ng", "L", "DF"):
                continue
            gv = float(got[k])
            err = rel_err(gv, float(ev))
            assert err < 1e-10, f"nlswork {sp_name} {k}: got={gv:.16e} stata={ev:.16e} rel={err:.2e}"


def test_four_way_parity_abdata_sweep_incl_roodman_collapse() -> None:
    py_list, _ = run_mode(ABDATA_BIN, "sweep")
    py_map = {r.spec_name: r for r in py_list}

    bins = [ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN, C_SCALAR_FAST, C_SIMD_FAST]
    for bpath in bins:
        assert bpath.is_file(), f"Missing baseline binary {bpath} (build via scripts/verify.sh)"
        out = subprocess.check_output([str(bpath), str(ABDATA_BIN), "sweep"], text=True)
        got_all = parse_output(out)
        assert set(got_all.keys()) == set(py_map.keys())
        for sp_name, pr in py_map.items():
            g = got_all[sp_name]
            assert g["N_DIFF"] == pr.n_diff
            assert g["N_LEV"] == pr.n_lev
            assert g["N_FIRMS"] == pr.n_firms
            assert g["K"] == pr.K
            assert g["L"] == pr.L
            assert g["S1_RANK"] == pr.s1_rank
            assert g["S2_RANK"] == pr.s2_rank
            assert g["DF"] == pr.df
            tol = 5e-9
            for j in range(pr.K):
                assert rel_err(float(g[f"B1_{j}"]), float(pr.b1[j])) < tol
                assert rel_err(float(g[f"SE1_{j}"]), float(pr.se1[j])) < tol
                assert rel_err(float(g[f"B2_{j}"]), float(pr.b2[j])) < tol
                assert rel_err(float(g[f"SE2_UNC_{j}"]), float(pr.se2_unc[j])) < tol
                assert rel_err(float(g[f"SE2_WC_{j}"]), float(pr.se2_wc[j])) < tol
            assert rel_err(float(g["HANSEN_J"]), pr.hansen_j) < tol
            assert rel_err(float(g["AR1_1"]), pr.ar1_1) < tol
            assert rel_err(float(g["AR2_1"]), pr.ar2_1) < tol
            assert rel_err(float(g["AR1_2"]), pr.ar1_2) < tol
            assert rel_err(float(g["AR2_2"]), pr.ar2_2) < tol


def test_jacobi_moore_penrose_fallback_instrument_proliferation() -> None:
    """When G=30 < L=41, S1 (rank 34) and S2 (rank 30) are strictly rank-deficient.

    Verifies Cholesky detects rank deficiency and falls back cleanly to NEON Cyclic Jacobi
    Moore-Penrose pseudoinverse matching NumPy eigh() pinv across all reported statistics.
    """
    d = load_xtb2(ABDATA_BIN)
    mask = d.firm_id < 30
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "ab30.bin"
        pack_raw_xtb2(
            p,
            d.firm_id[mask],
            d.time_idx[mask],
            d.exog_ok[mask],
            d.y_raw[mask],
            d.X_exog[mask],
            G=30,
            T=d.T,
            P=d.P,
        )
        py_res = run_mode(p, "diff")[0][0]
        assert py_res.s1_rank == 34
        assert py_res.s2_rank == 30
        assert py_res.df == 14

        for bpath in (ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN):
            assert bpath.is_file(), f"Missing baseline binary {bpath}"
            out = subprocess.check_output([str(bpath), str(p), "diff"], text=True)
            g = parse_output(out)["diff_all"]
            assert g["N_DIFF"] == py_res.n_diff
            assert g["N_LEV"] == py_res.n_lev
            assert g["N_FIRMS"] == py_res.n_firms
            assert g["S1_RANK"] == 34
            assert g["S2_RANK"] == 30
            assert g["DF"] == 14
            for j in range(py_res.K):
                assert rel_err(float(g[f"B1_{j}"]), float(py_res.b1[j])) < 1e-7
                assert rel_err(float(g[f"SE1_{j}"]), float(py_res.se1[j])) < 1e-7
                assert rel_err(float(g[f"B2_{j}"]), float(py_res.b2[j])) < 1e-7
                assert rel_err(float(g[f"SE2_UNC_{j}"]), float(py_res.se2_unc[j])) < 1e-7
                assert rel_err(float(g[f"SE2_WC_{j}"]), float(py_res.se2_wc[j])) < 1e-7
            assert rel_err(float(g["HANSEN_J"]), py_res.hansen_j) < 1e-7
            assert rel_err(float(g["AR1_1"]), py_res.ar1_1) < 1e-7
            assert rel_err(float(g["AR2_1"]), py_res.ar2_1) < 1e-7
            assert rel_err(float(g["AR1_2"]), py_res.ar1_2) < 1e-7
            assert rel_err(float(g["AR2_2"]), py_res.ar2_2) < 1e-7


def test_column_rescaling_invariance_100000x() -> None:
    """Rescaling an exogenous regressor by 100,000x must preserve all economic estimates."""
    d = load_xtb2(ABDATA_BIN)
    scale = 100000.0
    X_scaled = d.X_exog.copy()
    X_scaled[:, 0] *= scale
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "abdata_scaled.bin"
        pack_raw_xtb2(p, d.firm_id, d.time_idx, d.exog_ok, d.y_raw, X_scaled, d.G, d.T, d.P)

        py_orig = run_mode(ABDATA_BIN, "diff")[0][0]
        py_sc = run_mode(p, "diff")[0][0]
        assert rel_err(float(py_sc.b2[0]), float(py_orig.b2[0])) < 1e-11
        assert rel_err(float(py_sc.b2[2]) * scale, float(py_orig.b2[2])) < 1e-11

        for bpath in (ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN):
            assert bpath.is_file(), f"Missing baseline binary {bpath}"
            g0 = parse_output(subprocess.check_output([str(bpath), str(ABDATA_BIN), "diff"], text=True))[
                "diff_all"
            ]
            g1 = parse_output(subprocess.check_output([str(bpath), str(p), "diff"], text=True))["diff_all"]
            assert g1["S1_RANK"] == g0["S1_RANK"]
            assert g1["S2_RANK"] == g0["S2_RANK"]
            assert rel_err(float(g1["B1_0"]), float(g0["B1_0"])) < 1e-10
            assert rel_err(float(g1["B2_0"]), float(g0["B2_0"])) < 1e-10
            assert rel_err(float(g1["B2_2"]) * scale, float(g0["B2_2"])) < 1e-10
            assert rel_err(float(g1["SE2_WC_0"]), float(g0["SE2_WC_0"])) < 1e-10
            assert rel_err(float(g1["SE2_WC_2"]) * scale, float(g0["SE2_WC_2"])) < 1e-10
            assert rel_err(float(g1["HANSEN_J"]), float(g0["HANSEN_J"])) < 1e-10
            assert rel_err(float(g1["AR1_2"]), float(g0["AR1_2"])) < 1e-10
            assert rel_err(float(g1["AR2_2"]), float(g0["AR2_2"])) < 1e-10


def test_header_guard_t_lt_p_plus_2_and_workspace_bound() -> None:
    """Reject T < P + 2 cleanly across all engines so collapsed specs can never exceed L_max_p."""
    with tempfile.TemporaryDirectory() as td:
        p_bad = pathlib.Path(td) / "t4_p3.bin"
        fids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.uint32)
        tids = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.uint32)
        ok = np.ones(8, dtype=np.uint32)
        y = np.linspace(1.0, 8.0, 8, dtype=np.float64)
        X = np.ones((8, 1), dtype=np.float64)
        pack_raw_xtb2(p_bad, fids, tids, ok, y, X, G=2, T=4, P=3)

        with pytest.raises(ValueError):
            load_xtb2(p_bad)
        for bpath in (ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN):
            for mode in ("diff", "sys_collapse", "sweep"):
                assert subprocess.run([str(bpath), str(p_bad), mode], capture_output=True).returncode == 2

        # Boundary T == P + 2 (T=5, P=3) must be accepted cleanly without buffer overwrite
        rng = np.random.default_rng(42)
        G_ok, T_ok, P_ok = 25, 5, 3
        f_ok = np.repeat(np.arange(G_ok, dtype=np.uint32), T_ok)
        t_ok = np.tile(np.arange(T_ok, dtype=np.uint32), G_ok)
        e_ok = np.ones(G_ok * T_ok, dtype=np.uint32)
        y_ok = rng.normal(size=G_ok * T_ok)
        X_ok = rng.normal(size=(G_ok * T_ok, 1))
        p_ok = pathlib.Path(td) / "t5_p3.bin"
        pack_raw_xtb2(p_ok, f_ok, t_ok, e_ok, y_ok, X_ok, G=G_ok, T=T_ok, P=P_ok)

        py_ok = run_mode(p_ok, "sys_collapse")[0][0]
        for bpath in (ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN):
            out = subprocess.check_output([str(bpath), str(p_ok), "sys_collapse"], text=True)
            g = parse_output(out)["sys_collapse"]
            assert g["L"] == py_ok.L
            assert rel_err(float(g["B2_0"]), float(py_ok.b2[0])) < 1e-8


@pytest.mark.parametrize("bin_path", [ARM64_BIN, C_SCALAR_BIN, C_SIMD_BIN])
def test_malformed_corrupt_nan_and_singular_guards(bin_path: pathlib.Path) -> None:
    # 1) Invalid CLI args / mode -> exit 1
    assert subprocess.run([str(bin_path)], capture_output=True).returncode == 1
    assert subprocess.run([str(bin_path), str(ABDATA_BIN), "bogus_mode"], capture_output=True).returncode == 1

    # 2) Missing file -> exit 2
    assert subprocess.run([str(bin_path), "/nonexistent_xtb2_file.bin"], capture_output=True).returncode == 2

    d = load_xtb2(ABDATA_BIN)
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)

        # Truncated < 64B -> exit 2
        f_trunc = td_p / "trunc.bin"
        f_trunc.write_bytes(b"short")
        assert subprocess.run([str(bin_path), str(f_trunc)], capture_output=True).returncode == 2

        # Bad magic -> exit 2
        f_badm = td_p / "badmagic.bin"
        pack_raw_xtb2(
            f_badm, d.firm_id, d.time_idx, d.exog_ok, d.y_raw, d.X_exog, d.G, d.T, d.P, magic=0xDEADBEEF
        )
        assert subprocess.run([str(bin_path), str(f_badm)], capture_output=True).returncode == 2

        # Non-zero reserved -> exit 2
        f_res = td_p / "reserved.bin"
        pack_raw_xtb2(
            f_res, d.firm_id, d.time_idx, d.exog_ok, d.y_raw, d.X_exog, d.G, d.T, d.P, reserved=1
        )
        assert subprocess.run([str(bin_path), str(f_res)], capture_output=True).returncode == 2

        # Truncated payload -> exit 2
        f_tp = td_p / "trunc_payload.bin"
        f_tp.write_bytes(ABDATA_BIN.read_bytes()[:-16])
        assert subprocess.run([str(bin_path), str(f_tp)], capture_output=True).returncode == 2

        # Out-of-bounds firm_id >= G -> exit 3
        f_oob_g = td_p / "oob_g.bin"
        fids = d.firm_id.copy()
        fids[0] = d.G
        pack_raw_xtb2(f_oob_g, fids, d.time_idx, d.exog_ok, d.y_raw, d.X_exog, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_oob_g)], capture_output=True).returncode == 3

        # Out-of-bounds time_idx >= T -> exit 3
        f_oob_t = td_p / "oob_t.bin"
        tidxs = d.time_idx.copy()
        tidxs[0] = d.T
        pack_raw_xtb2(f_oob_t, d.firm_id, tidxs, d.exog_ok, d.y_raw, d.X_exog, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_oob_t)], capture_output=True).returncode == 3

        # Duplicate (firm_id, time_idx) -> exit 3
        f_dup = td_p / "dup.bin"
        tdup = d.time_idx.copy()
        tdup[1] = tdup[0]
        fdup = d.firm_id.copy()
        fdup[1] = fdup[0]
        pack_raw_xtb2(f_dup, fdup, tdup, d.exog_ok, d.y_raw, d.X_exog, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_dup)], capture_output=True).returncode == 3

        # NaN in y_raw -> exit 3
        f_nan = td_p / "nan_y.bin"
        ynan = d.y_raw.copy()
        ynan[5] = math.nan
        pack_raw_xtb2(f_nan, d.firm_id, d.time_idx, d.exog_ok, ynan, d.X_exog, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_nan)], capture_output=True).returncode == 3

        # +Inf in X_exog -> exit 3
        f_inf = td_p / "inf_x.bin"
        xinf = d.X_exog.copy()
        xinf[5, 0] = math.inf
        pack_raw_xtb2(f_inf, d.firm_id, d.time_idx, d.exog_ok, d.y_raw, xinf, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_inf)], capture_output=True).returncode == 3

        # Perfectly collinear exogenous columns -> singular B1 -> exit 4
        f_sing = td_p / "singular.bin"
        xsing = d.X_exog.copy()
        xsing[:, 1] = xsing[:, 0]  # exact collinearity
        pack_raw_xtb2(f_sing, d.firm_id, d.time_idx, d.exog_ok, d.y_raw, xsing, d.G, d.T, d.P)
        assert subprocess.run([str(bin_path), str(f_sing), "diff"], capture_output=True).returncode == 4
