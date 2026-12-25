"""Interleaved 4-way benchmark suite and publication chart generator for xtabond2-silicon.

Runs rotated interleaved trials (1 warm-up + 7 measured trials per engine) across:
  1. Raw ARM64 + NEON (`dist/xtabond2_arm64`, 32.4 KiB, zero libc/libm)
  2. Matched NEON-intrinsics C (`build/xtabond2_c_simd`, -O3 -mcpu=native)
  3. Scalar C (`build/xtabond2_c`, -O3 -mcpu=native)
  4. Python NumPy (`baselines/python/xtabond2_ref.py`)

Records compute-only median ms (hardware CNTVCT_EL0 / mach_absolute_time / perf_counter),
end-to-end wall-clock median ms, and peak RSS MiB (`/usr/bin/time -l`), saves
`benchmarks/results_apple_m5.json`, and generates `assets/xtabond2_benchmark.png`.
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = REPO_ROOT / "dist" / "xtabond2_arm64"
C_SCALAR_BIN = REPO_ROOT / "build" / "xtabond2_c"
C_SIMD_BIN = REPO_ROOT / "build" / "xtabond2_c_simd"
PY_REF = REPO_ROOT / "baselines" / "python" / "xtabond2_ref.py"

WORKLOADS = [
    ("abdata_diff", "data/abdata.bin", "diff"),
    ("abdata_sys", "data/abdata.bin", "sys"),
    ("abdata_sweep", "data/abdata.bin", "sweep"),
    ("nlswork_diff", "data/nlswork.bin", "diff"),
    ("nlswork_sys", "data/nlswork.bin", "sys"),
    ("nlswork_sweep", "data/nlswork.bin", "sweep"),
]

TRIALS = 7


def run_once(cmd: list[str]) -> tuple[float, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    comp_ms = float("nan")
    for ln in proc.stdout.splitlines():
        if ln.startswith("COMPUTE_MS="):
            comp_ms = float(ln.split("=", 1)[1].strip())
    return comp_ms, e2e_ms, proc.stdout


def measure_peak_rss_mib(cmd: list[str]) -> float:
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    if not m:
        return float("nan")
    return int(m.group(1)) / (1024.0 * 1024.0)


def parse_sweep_specs(stdout: str) -> list[dict]:
    specs: list[dict] = []
    cur: dict | None = None
    for ln in stdout.splitlines():
        if "=" not in ln or ln.startswith("COMPUTE_MS="):
            continue
        k, v = ln.split("=", 1)
        if k == "SPEC":
            cur = {"SPEC": v}
            specs.append(cur)
        elif cur is not None:
            int_keys = ("N_DIFF", "N_LEV", "N_FIRMS", "K", "L", "S1_RANK", "S2_RANK", "DF")
            try:
                cur[k] = int(v) if k in int_keys else float(v)
            except ValueError:
                cur[k] = v
    return specs


def generate_chart(m5_results: dict, m4_stata: dict, ab_specs: list[dict]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "grid.color": "#CBD5E1",
            "grid.linewidth": 0.6,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    fig.patch.set_facecolor("#FAF9F6")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")

    # ---- Panel A: Arellano-Bond vs Blundell-Bond Instrument Sensitivity Sweep on abdata ----
    labels = [
        f"Diff\nall (L={ab_specs[0]['L']})",
        f"Diff\nlag≤4 (L={ab_specs[1]['L']})",
        f"Diff\nlag≤3 (L={ab_specs[2]['L']})",
        f"Diff\ncollapse (L={ab_specs[3]['L']})",
        f"Sys\nall (L={ab_specs[4]['L']})",
        f"Sys\nlag≤4 (L={ab_specs[5]['L']})",
        f"Sys\nlag≤3 (L={ab_specs[6]['L']})",
        f"Sys\ncollapse (L={ab_specs[7]['L']})",
    ]
    y_pos = np.arange(len(ab_specs))
    b2 = np.array([s["B2_0"] for s in ab_specs])
    se_wc = np.array([s["SE2_WC_0"] for s in ab_specs])
    se_unc = np.array([s["SE2_UNC_0"] for s in ab_specs])

    # Shade Difference vs System GMM bands
    ax1.axhspan(-0.5, 3.5, color="#F0FDFA", alpha=0.65, zorder=0)
    ax1.axhspan(3.5, 7.5, color="#FEF3C7", alpha=0.45, zorder=0)
    ax1.axhline(3.5, color="#64748B", linestyle="--", linewidth=0.9, zorder=1)

    # Biased 2-step uncorrected 95% CI (thick bar) vs Windmeijer WC-robust 95% CI (capped whisker)
    for i in range(len(ab_specs)):
        col = "#0F6B5E" if i < 4 else "#B84A39"
        ax1.errorbar(
            b2[i],
            y_pos[i],
            xerr=1.96 * se_wc[i],
            fmt="none",
            ecolor=col,
            elinewidth=1.8,
            capsize=4.5,
            capthick=1.6,
            zorder=3,
            label="95% CI: Windmeijer (2005) WC-robust" if i == 0 else None,
        )
        ax1.plot(
            [b2[i] - 1.96 * se_unc[i], b2[i] + 1.96 * se_unc[i]],
            [y_pos[i], y_pos[i]],
            color="#94A3B8",
            linewidth=5.5,
            alpha=0.65,
            solid_capstyle="butt",
            zorder=2,
            label="95% CI: Uncorrected 2-step (biased)" if i == 0 else None,
        )
        ax1.scatter(
            b2[i],
            y_pos[i],
            color=col,
            edgecolor="#FFFFFF",
            linewidth=1.0,
            s=58,
            zorder=4,
        )
        # Annotate Hansen J and AR(2) z on right side cleanly
        hj = ab_specs[i]["HANSEN_J"]
        df = ab_specs[i]["DF"]
        ax1.text(
            b2[i] + 1.96 * se_wc[i] + 0.05,
            y_pos[i],
            f"J({df})={hj:.1f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#334155",
            fontweight="normal",
        )

    ax1.axvline(1.0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.75, zorder=1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.55, 3.15)
    ax1.set_ylim(7.7, -0.7)
    ax1.set_xlabel(
        r"2-Step Employment Persistence $\hat{\alpha}_1$ (L1.n on UK abdata, N = 140 firms)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_title(
        "A. Instrument Proliferation & Windmeijer SE Correction (abdata 8-Spec Sweep)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel B: Compute-Only Latency Across Engines (Log Scale, ms) ----
    wl_keys = ["abdata_diff", "abdata_sys", "abdata_sweep", "nlswork_diff", "nlswork_sys"]
    wl_labels = [
        "abdata\nDiff (L=41)",
        "abdata\nSys (L=49)",
        "abdata\n8-Spec Sweep*",
        "nlswork\nDiff (L=97)",
        "nlswork\nSys (L=111)",
    ]
    x = np.arange(len(wl_keys))
    w = 0.16

    arm_ms = [m5_results["workloads"][k]["arm64"]["compute_ms"] for k in wl_keys]
    simd_ms = [m5_results["workloads"][k]["c_simd"]["compute_ms"] for k in wl_keys]
    scal_ms = [m5_results["workloads"][k]["c_scalar"]["compute_ms"] for k in wl_keys]
    py_ms = [m5_results["workloads"][k]["python"]["compute_ms"] for k in wl_keys]
    stata_map = {
        "abdata_diff": m4_stata["stata_ms"]["abdata_diff_all"],
        "abdata_sys": m4_stata["stata_ms"]["abdata_sys_all"],
        "abdata_sweep": m4_stata["stata_ms"]["abdata_sweep6"],
        "nlswork_diff": m4_stata["stata_ms"]["nlswork_diff_all"],
        "nlswork_sys": m4_stata["stata_ms"]["nlswork_sys_all"],
    }
    st_ms = [stata_map[k] for k in wl_keys]

    bars = [
        (arm_ms, "Raw ARM64+NEON (32.4 KiB)", "#0F6B5E", -2 * w),
        (simd_ms, "Matched NEON C (-O3)", "#2B8A78", -1 * w),
        (scal_ms, "Scalar C (-O3)", "#C78B2B", 0 * w),
        (py_ms, "Python NumPy (Accelerate)", "#4C6A78", 1 * w),
        (st_ms, "StataNow 19.5 SE (M4)", "#B84A39", 2 * w),
    ]
    for vals, lbl, col, off in bars:
        rects = ax2.bar(
            x + off, vals, width=w, label=lbl, color=col, edgecolor="#FFFFFF", linewidth=0.5, zorder=3
        )
        if lbl.startswith("Raw ARM64"):
            for r, v in zip(rects, vals):
                ax2.text(
                    r.get_x() + r.get_width() / 2.0,
                    v * 1.15,
                    f"{v:.2f}" if v < 10 else f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#0F6B5E",
                )

    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 550.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(wl_labels, fontsize=8.8)
    ax2.set_ylabel(
        "Compute-Only Latency (ms, log scale; lower is faster)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax2.set_title(
        "B. Compute-Only Latency: Raw ARM64 vs C vs Python vs StataNow SE",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
        color="#0F172A",
    )
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.01,
        f"*abdata 8-Spec Sweep runs 8 specs (incl. Roodman collapse) in ARM64/C/Python vs 6 uncollapsed "
        f"specs in StataNow SE (M4). ARM64/C/Python measured on {m5_results['machine']} via "
        f"{m5_results['trials']} rotated interleaved trials.",
        ha="center",
        fontsize=8.2,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    out_png = REPO_ROOT / "assets" / "xtabond2_benchmark.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Wrote chart: {out_png} ({out_png.stat().st_size} bytes)")


def detect_machine_label() -> str:
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        brand = platform.machine()
    return f"{brand} (macOS {platform.machine()})"


def main() -> None:
    engines = [
        ("arm64", [str(ARM64_BIN)]),
        ("c_simd", [str(C_SIMD_BIN)]),
        ("c_scalar", [str(C_SCALAR_BIN)]),
        ("python", [sys.executable, str(PY_REF)]),
    ]

    results = {"machine": detect_machine_label(), "trials": TRIALS, "workloads": {}}
    ab_sweep_specs: list[dict] = []

    for wl_name, data_rel, mode in WORKLOADS:
        data_path = str(REPO_ROOT / data_rel)
        # Warm-up 1 run per engine
        for eng_name, base_cmd in engines:
            _, _, out = run_once([*base_cmd, data_path, mode])
            if wl_name == "abdata_sweep" and eng_name == "arm64":
                ab_sweep_specs = parse_sweep_specs(out)

        comp_samples = {e[0]: [] for e in engines}
        e2e_samples = {e[0]: [] for e in engines}

        # Rotated interleaved trials
        for t in range(TRIALS):
            rotated = engines[t % len(engines) :] + engines[: t % len(engines)]
            for eng_name, base_cmd in rotated:
                c_ms, w_ms, _ = run_once([*base_cmd, data_path, mode])
                comp_samples[eng_name].append(c_ms)
                e2e_samples[eng_name].append(w_ms)

        wl_entry = {}
        for eng_name, base_cmd in engines:
            rss_mib = measure_peak_rss_mib([*base_cmd, data_path, mode])
            wl_entry[eng_name] = {
                "compute_ms": round(statistics.median(comp_samples[eng_name]), 6),
                "e2e_ms": round(statistics.median(e2e_samples[eng_name]), 6),
                "rss_mib": round(rss_mib, 3),
            }
        results["workloads"][wl_name] = wl_entry
        print(
            f"{wl_name:14s} | ARM64={wl_entry['arm64']['compute_ms']:7.3f}ms "
            f"| SIMD_C={wl_entry['c_simd']['compute_ms']:7.3f}ms "
            f"| Scal_C={wl_entry['c_scalar']['compute_ms']:7.3f}ms "
            f"| Py={wl_entry['python']['compute_ms']:7.3f}ms"
        )

    out_json = REPO_ROOT / "benchmarks" / "results_apple_m5.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    m4_path = REPO_ROOT / "benchmarks" / "results_m4_stata.json"
    m4_stata = json.loads(m4_path.read_text(encoding="utf-8"))
    generate_chart(results, m4_stata, ab_sweep_specs)


if __name__ == "__main__":
    main()
