"""Download and build primary-source dynamic panel fixtures for xtabond2-silicon.

Primary Sources:
  1. Arellano & Bond (1991, REStud) UK Manufacturing Firms (`abdata.dta`):
     1,031 firm-year observations across 140 firms, 1976-1984.
     URL: https://www.stata-press.com/data/r18/abdata.dta
  2. National Longitudinal Survey of Young Women (`nlswork.dta`):
     28,101 complete person-wave observations across 4,699 women, 15 waves (1968-1988).
     URL: https://www.stata-press.com/data/r18/nlswork.dta

Binary payload format (`XTB20001`, little-endian):
  Header (64 bytes = 8 x uint64):
    [0] magic    = 0x3130303032425458 ("XTB20001")
    [1] G        = number of panel units (firms/individuals), >= 2
    [2] T        = number of consecutive integer time periods (0..T-1), >= 4
    [3] P        = AR lag order of dependent variable y (1..4)
    [4] K_exog   = number of strictly exogenous level regressors (1..64)
    [5] N_obs    = total raw panel rows stored in payload (>= 2)
    [6] flags    = default mode bitmask (0=diff, 1=sys, 2=collapse, 4=sweep, bits 8..15=max_lag)
    [7] reserved = 0
  Payload (packed contiguous arrays, 8-byte aligned sections):
    firm_id[N_obs]     : uint32_t (0 <= firm_id[r] < G)
    time_idx[N_obs]    : uint32_t (0 <= time_idx[r] < T)
    exog_ok[N_obs]     : uint32_t (0 or 1; 1 iff all K_exog level columns are valid at (i, t))
    pad_u32            : uint32_t[N_obs % 2] (align y_raw to 8 bytes)
    y_raw[N_obs]       : float64 (strictly finite)
    X_exog[N_obs * K_exog] : float64 row-major (strictly finite; 0.0 where exog_ok == 0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import sys
import urllib.request

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

MAGIC_U64 = 0x3130303032425458  # "XTB20001" little-endian

SOURCES = {
    "abdata.dta": {
        "url": "https://www.stata-press.com/data/r18/abdata.dta",
        "size_bytes": 108002,
        "sha256": "9c8e04dac33d01a36ce14a7071637ef88b0d900880a798993a2464f48b96fe53",
    },
    "nlswork.dta": {
        "url": "https://www.stata-press.com/data/r18/nlswork.dta",
        "size_bytes": 958325,
        "sha256": "fa0c8a88dcc3283688b3cbb1197752bf3dc280087b89da36c755bcf98690b98b",
    },
}


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_downloaded(name: str) -> pathlib.Path:
    spec = SOURCES[name]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_DIR / name
    if not dst.is_file():
        print(f"Downloading {spec['url']} -> {dst} ...")
        urllib.request.urlretrieve(spec["url"], dst)
    actual_size = dst.stat().st_size
    if actual_size != spec["size_bytes"]:
        raise RuntimeError(
            f"Raw source size mismatch for {dst}: {actual_size} != {spec['size_bytes']}"
        )
    actual_sha = sha256_file(dst)
    if actual_sha != spec["sha256"]:
        raise RuntimeError(
            f"Raw source SHA-256 mismatch for {dst}: {actual_sha} != {spec['sha256']}"
        )
    return dst


def pack_xtb2_binary(
    out_path: pathlib.Path,
    firm_ids: np.ndarray,
    time_idxs: np.ndarray,
    exog_ok: np.ndarray,
    y_raw: np.ndarray,
    X_exog: np.ndarray,
    G: int,
    T: int,
    P: int,
    flags: int = 0,
) -> None:
    N_obs = len(firm_ids)
    K_exog = X_exog.shape[1]
    assert firm_ids.shape == (N_obs,)
    assert time_idxs.shape == (N_obs,)
    assert exog_ok.shape == (N_obs,)
    assert y_raw.shape == (N_obs,)
    assert X_exog.shape == (N_obs, K_exog)
    assert np.all(np.isfinite(y_raw)), "Non-finite y_raw"
    assert np.all(np.isfinite(X_exog)), "Non-finite X_exog"

    hdr = struct.pack("<8Q", MAGIC_U64, G, T, P, K_exog, N_obs, flags, 0)
    f_bytes = np.ascontiguousarray(firm_ids, dtype="<u4").tobytes()
    t_bytes = np.ascontiguousarray(time_idxs, dtype="<u4").tobytes()
    ok_bytes = np.ascontiguousarray(exog_ok, dtype="<u4").tobytes()
    pad_bytes = b"\x00\x00\x00\x00" if (3 * N_obs) % 2 == 1 else b""
    y_bytes = np.ascontiguousarray(y_raw, dtype="<f8").tobytes()
    x_bytes = np.ascontiguousarray(X_exog, dtype="<f8").tobytes()

    payload = hdr + f_bytes + t_bytes + ok_bytes + pad_bytes + y_bytes + x_bytes
    out_path.write_bytes(payload)


def build_abdata() -> dict:
    dta_path = ensure_downloaded("abdata.dta")
    df = pd.read_stata(dta_path)
    df = df.sort_values(["id", "year"]).reset_index(drop=True)

    # Write clean LF CSV with canonical columns (exact float64 representation of Stata float32)
    csv_cols = [
        "id",
        "year",
        "n",
        "w",
        "k",
        "ys",
        "yr1976",
        "yr1977",
        "yr1978",
        "yr1979",
        "yr1980",
        "yr1981",
        "yr1982",
        "yr1983",
        "yr1984",
    ]
    csv_df = df[csv_cols].copy()
    csv_df["id"] = csv_df["id"].astype(int)
    csv_df["year"] = csv_df["year"].astype(int)
    for yc in csv_cols[6:]:
        csv_df[yc] = csv_df[yc].astype(int)
    csv_path = DATA_DIR / "abdata.csv"
    csv_text = csv_df.to_csv(index=False, lineterminator="\n", float_format="%.17g")
    csv_path.write_bytes(csv_text.encode("utf-8"))

    # Build binary XTB20001 fixture:
    # P = 2 (L1.n, L2.n)
    # K_exog = 14: w, L1.w, k, L1.k, L2.k, ys, L1.ys, L2.ys, yr1979..yr1984
    ids = sorted(csv_df["id"].unique())
    years = sorted(csv_df["year"].unique())  # 1976..1984 -> 0..8
    id_map = {fid: i for i, fid in enumerate(ids)}
    yr_map = {yr: i for i, yr in enumerate(years)}
    G = len(ids)
    T = len(years)
    P = 2
    K_exog = 14

    # Construct dense lookup per firm for exact lagged exogenous regressors
    firm_grid: dict[int, dict[str, np.ndarray]] = {}
    for fid, grp in csv_df.groupby("id"):
        g = id_map[int(fid)]
        grid = {c: np.full(T, np.nan, dtype=np.float64) for c in ("n", "w", "k", "ys")}
        for _, row in grp.iterrows():
            ti = yr_map[int(row["year"])]
            for c in ("n", "w", "k", "ys"):
                grid[c][ti] = float(row[c])
        firm_grid[g] = grid

    N_obs = len(csv_df)
    firm_ids = np.zeros(N_obs, dtype=np.uint32)
    time_idxs = np.zeros(N_obs, dtype=np.uint32)
    exog_ok = np.zeros(N_obs, dtype=np.uint32)
    y_raw = np.zeros(N_obs, dtype=np.float64)
    X_exog = np.zeros((N_obs, K_exog), dtype=np.float64)

    for idx, row in csv_df.iterrows():
        g = id_map[int(row["id"])]
        t = yr_map[int(row["year"])]
        firm_ids[idx] = g
        time_idxs[idx] = t
        y_raw[idx] = float(row["n"])
        grid = firm_grid[g]
        # Level exogenous lags required at period t: w[t], w[t-1], k[t..t-2], ys[t..t-2]
        if t >= 2:
            vals = [
                grid["w"][t],
                grid["w"][t - 1],
                grid["k"][t],
                grid["k"][t - 1],
                grid["k"][t - 2],
                grid["ys"][t],
                grid["ys"][t - 1],
                grid["ys"][t - 2],
            ]
            if all(np.isfinite(vals)):
                exog_ok[idx] = 1
                X_exog[idx, 0:8] = vals
                for j, yr_t in enumerate((3, 4, 5, 6, 7, 8)):  # 1979..1984
                    X_exog[idx, 8 + j] = 1.0 if t == yr_t else 0.0

    bin_path = DATA_DIR / "abdata.bin"
    pack_xtb2_binary(bin_path, firm_ids, time_idxs, exog_ok, y_raw, X_exog, G=G, T=T, P=P, flags=0)

    return {
        "csv": {
            "file": "data/abdata.csv",
            "source_url": SOURCES["abdata.dta"]["url"],
            "citation": "Arellano & Bond (1991, REStud); Blundell & Bond (1998, JoE); Windmeijer (2005, JoE)",
            "rows": int(N_obs),
            "firms": int(G),
            "periods": int(T),
            "size_bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
            "committed_in_git": True,
        },
        "bin": {
            "file": "data/abdata.bin",
            "source_url": SOURCES["abdata.dta"]["url"],
            "format": "XTB20001",
            "G": int(G),
            "T": int(T),
            "P": int(P),
            "K_exog": int(K_exog),
            "N_obs": int(N_obs),
            "size_bytes": bin_path.stat().st_size,
            "sha256": sha256_file(bin_path),
            "committed_in_git": True,
        },
    }


def build_nlswork() -> dict:
    dta_path = ensure_downloaded("nlswork.dta")
    df = pd.read_stata(dta_path)
    sub = df[["idcode", "year", "ln_wage", "age", "ttl_exp", "tenure"]].dropna().copy()
    sub = sub.sort_values(["idcode", "year"]).reset_index(drop=True)

    ids = sorted(sub["idcode"].unique())
    years = sorted(sub["year"].unique())  # 15 survey waves -> 0..14
    id_map = {int(fid): i for i, fid in enumerate(ids)}
    yr_map = {int(yr): i for i, yr in enumerate(years)}

    G = len(ids)
    T = len(years)
    P = 1
    K_exog = 6  # age, agesq, ttl_exp, expsq, tenure, tensq
    N_obs = len(sub)

    firm_ids = np.array([id_map[int(v)] for v in sub["idcode"]], dtype=np.uint32)
    time_idxs = np.array([yr_map[int(v)] for v in sub["year"]], dtype=np.uint32)
    exog_ok = np.ones(N_obs, dtype=np.uint32)
    y_raw = sub["ln_wage"].to_numpy(dtype=np.float64)

    age = sub["age"].to_numpy(dtype=np.float64)
    exp = sub["ttl_exp"].to_numpy(dtype=np.float64)
    ten = sub["tenure"].to_numpy(dtype=np.float64)
    X_exog = np.column_stack([age, age * age, exp, exp * exp, ten, ten * ten]).astype(np.float64)

    bin_path = DATA_DIR / "nlswork.bin"
    pack_xtb2_binary(bin_path, firm_ids, time_idxs, exog_ok, y_raw, X_exog, G=G, T=T, P=P, flags=0)

    return {
        "bin": {
            "file": "data/nlswork.bin",
            "source_url": SOURCES["nlswork.dta"]["url"],
            "citation": (
                "National Longitudinal Survey of Young Women (NLSW 1968-1988, Stata Press public dataset)"
            ),
            "format": "XTB20001",
            "G": int(G),
            "T": int(T),
            "P": int(P),
            "K_exog": int(K_exog),
            "N_obs": int(N_obs),
            "size_bytes": bin_path.stat().st_size,
            "sha256": sha256_file(bin_path),
            "committed_in_git": True,
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build derived XTB20001 fixtures and verify against pinned data/manifest.json."
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Explicitly rewrite data/manifest.json instead of verifying against pinned hashes.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ab = build_abdata()
    nl = build_nlswork()

    built_files = [ab["csv"], ab["bin"], nl["bin"]]
    manifest_path = DATA_DIR / "manifest.json"

    if args.update_manifest:
        manifest = {
            "schema_version": 2,
            "format": "XTB20001",
            "raw_sources": [
                {
                    "file": f"data/raw/{name}",
                    "source_url": spec["url"],
                    "size_bytes": spec["size_bytes"],
                    "sha256": spec["sha256"],
                    "committed_in_git": False,
                }
                for name, spec in SOURCES.items()
            ],
            "files": built_files,
        }
        manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        for entry in built_files:
            print(f"Updated {entry['file']} ({entry['size_bytes']} B, sha256={entry['sha256'][:16]}...)")
        return

    if not manifest_path.is_file():
        print(f"ERROR: Missing pinned manifest {manifest_path}", file=sys.stderr)
        sys.exit(1)

    pinned = json.loads(manifest_path.read_text(encoding="utf-8"))
    pinned_by_file = {e["file"]: e for e in pinned["files"]}
    for entry in built_files:
        exp = pinned_by_file.get(entry["file"])
        if exp is None:
            print(f"ERROR: {entry['file']} not found in pinned manifest", file=sys.stderr)
            sys.exit(1)
        if entry["size_bytes"] != exp["size_bytes"] or entry["sha256"] != exp["sha256"]:
            print(
                f"ERROR: Derived fixture {entry['file']} differs from pinned manifest "
                f"(size {entry['size_bytes']} vs {exp['size_bytes']}, "
                f"sha256 {entry['sha256']} vs {exp['sha256']})",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Verified {entry['file']} ({entry['size_bytes']} B, sha256={entry['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
