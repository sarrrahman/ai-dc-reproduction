"""Static single-pool baseline (fixed TP8 pool, clock and cooling), steady-state estimate.

Run from the repo root:  python src/eval_baseline.py
Every output is model-estimated. Do not compare with Table XII (a 1-hour hardware run).
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def gpu_power(f, u, p):                      # Eq. 10
    d = f - p["f_ref_mhz"]
    return p["a3_w_per_mhz"] * d * u + p["a2_w_per_mhz"] * d + p["a1_w"] * u + p["a0_w"]


def gpu_temp(power, inlet, t):               # Eq. 11 at steady state
    return inlet + (t["beta1_c_per_ws"] * power + t["gamma_c_per_s"]) / t["beta0_per_s"]


def fan_power(phi, p):                       # Eq. 8
    return p["delta0_w"] + p["delta1"] * phi + p["delta2"] * phi ** 2


def cop(theta, p):                           # Eq. 6
    return p["alpha0"] + p["alpha1"] * theta + p["alpha2"] * theta ** 2


def main():
    pp = yaml.safe_load((ROOT / "configs/paper_params.yaml").read_text())
    ex = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    cfg, hours = ex["static_baseline"], ex["bin_minutes"] / 60
    for phi, printed in {0.28: 92, 0.5: 451, 0.75: 1568, 1.0: 3438, 1.2: 5477}.items():
        assert abs(fan_power(phi, pp["rcu_fan_power_model"]) - printed) < 1, f"fan check at {phi}"

    df = pd.read_csv(ROOT / "data/processed/series_30min_v2.csv")
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], utc=True)
    start = pd.Timestamp(cfg["eval_day_start"])
    end = start + pd.Timedelta(hours=cfg["eval_hours"])
    df = df[(df.TIMESTAMP >= start) & (df.TIMESTAMP < end)].reset_index(drop=True)
    assert len(df) == round(cfg["eval_hours"] / hours), f"expected a full window, got {len(df)} bins"

    t4 = pd.read_csv(ROOT / "data/paper_tables/table_iv_tp_profiling.csv").sort_values("total_tokens")
    capacity = t4.total_tokens.max() * ex["bin_minutes"] / 5        # tokens per TP8 server per bin
    n = cfg["peak_servers"]
    u = ((df.ContextTokens + df.GeneratedTokens)
         / (df.ContextTokens + df.GeneratedTokens).max()).to_numpy()   # peak bin = all servers full
    gpus = n * cfg["gpus_per_server"]
    racks = math.ceil(n / cfg["servers_per_rack"])

    power = gpu_power(cfg["fixed_freq_mhz"], u, pp["gpu_power_model"])
    temp = gpu_temp(power, cfg["supply_temp_c"], pp["gpu_temp_model"])
    cooling_w = (power * gpus / cop(cfg["supply_temp_c"], pp["cooling_cop_model"])       # Eq. 7
                 + racks * fan_power(cfg["airflow_m3s"], pp["rcu_fan_power_model"]))     # Eq. 9
    out = df[["TIMESTAMP"]].assign(
        utilisation=u, gpu_power_w=power, gpu_temp_c=temp,
        latency_s=np.interp(u * capacity * 5 / ex["bin_minutes"], t4.total_tokens, t4.lat_tp8_s),
        comp_wh_per_gpu=power * hours, cool_wh_per_gpu=cooling_w * hours / gpus)

    summary = {"bins": len(out), "servers": n, "racks": racks,
               "comp_wh_per_gpu": round(out.comp_wh_per_gpu.sum(), 1),
               "cool_wh_per_gpu": round(out.cool_wh_per_gpu.sum(), 1),
               "mean_gpu_power_w": round(power.mean(), 1), "mean_gpu_temp_c": round(temp.mean(), 2),
               "max_gpu_temp_c": round(temp.max(), 2),
               "bins_over_limit_pct": round(100 * (temp > pp["control"]["theta_gpu_max_c"]).mean(), 1),
               "mean_latency_s": round(out.latency_s.mean(), 3)}

    tables, figures = ROOT / "results/tables", ROOT / "results/figures"
    tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(tables / "static_baseline_timeseries.csv", index=False)
    pd.DataFrame([summary]).to_csv(tables / "static_baseline_summary.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:               # e.g. a DLL blocked by Windows
        print("plot skipped:", err)
        return
    figures.mkdir(parents=True, exist_ok=True)
    cols = ["utilisation", "gpu_power_w", "gpu_temp_c", "cool_wh_per_gpu"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(9, 8), sharex=True)
    for ax, col in zip(axes, cols):
        ax.plot(np.arange(len(out)) * hours, out[col])
        ax.set_ylabel(col)
        ax.grid(alpha=0.3)
    axes[0].set_title("Static single-pool baseline (model-estimated)")
    axes[-1].set_xlabel("hour (UTC, 16 May 2024)")
    fig.tight_layout()
    fig.savefig(figures / "static_baseline_30m.png", dpi=150)


if __name__ == "__main__":
    main()
