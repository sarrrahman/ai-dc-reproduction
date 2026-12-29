"""Turn the LSTM result files into readable tables (CSV, Markdown, Excel).

Run from the repo root:  python src/export_results.py

Reads   results/lstm_metrics*.json  (written by train_lstm_3.py or the older train_lstm_2.py)
Writes  results/summary.csv         one row per run x series x model (mean, sd, ensemble, baselines)
        results/summary.md          the same as Markdown tables, one per series
        results/config.csv          settings, test window and best epochs of every run
        results/selection.csv       validation loss per batch size, to choose settings WITHOUT looking at test
        results/curves.csv          train and validation loss per epoch
        results/results_summary.xlsx  all of the above as sheets
The per-seed forecasts are already readable CSVs (results/lstm_pred_*.csv); model weights (.pt) are not needed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = ["MAPE", "NMAE", "NMSE", "NMSE_var"]
PAPER = "Paper (Sec. III-D): MAPE about 4%, NMAE 0.0353, NMSE 0.0392"
CONFIG_KEYS = ["batch_size", "loss", "target", "dropout", "weight_decay", "clip", "best_val", "split_mode",
               "epochs", "lr", "hidden", "layers", "lookback"]


def run_name(path):
    return path.stem[len("lstm_metrics"):].lstrip("_") or "default"


def metric_row(block):
    return {m: block.get(m) for m in METRICS} if block else None


def summary_rows(run, series, r):
    rows = []
    total = r["lstm"]["Total"]
    row = {"run": run, "series": series, "model": "LSTM (mean of seeds)"}
    for m in METRICS:
        if m in total:
            row[m], row[f"{m}_sd"] = total[m]["mean"], total[m]["std"]
    rows.append(row)
    if "ensemble" in r:
        rows.append({"run": run, "series": series, "model": "LSTM (seed ensemble)", **metric_row(r["ensemble"]["Total"])})
    base = r.get("baselines") or {"persistence": r.get("persistence")}
    for key, label in (("persistence", "persistence"), ("seasonal_naive", "seasonal-naive"), ("ridge", "ridge")):
        if base.get(key):
            rows.append({"run": run, "series": series, "model": label, **metric_row(base[key]["Total"])})
    return rows


def main():
    files = sorted(RESULTS.glob("lstm_metrics*.json"))
    if not files:
        raise SystemExit(f"No lstm_metrics*.json found in {RESULTS}")
    summary, config, curves = [], [], []
    for path in files:
        run, data = run_name(path), json.loads(path.read_text())
        for series, r in data.items():
            summary += summary_rows(run, series, r)
            cfg = r.get("config", {})
            vl = r.get("val_loss", [])
            config.append({"run": run, "series": series, **{k: cfg.get(k) for k in CONFIG_KEYS},
                           "seeds": r.get("seeds"), "test_bins": r.get("test_bins"),
                           "test_range": " to ".join(r.get("test_range", [])) if r.get("test_range") else None,
                           "test_weekdays": json.dumps(r.get("test_weekdays")) if r.get("test_weekdays") else None,
                           "best_epoch_per_seed": json.dumps(r.get("best_epoch")),
                           "val_loss_mean": float(np.mean(vl)) if vl else None,
                           "val_loss_sd": float(np.std(vl, ddof=1)) if len(vl) > 1 else None})
            for seed, h in enumerate(r.get("history", [])):
                for ep, (tl, vlo) in enumerate(zip(h["train_loss"], h["val_loss"]), 1):
                    curves.append({"run": run, "series": series, "seed": seed, "epoch": ep,
                                   "train_loss": tl, "val_loss": vlo})
    cols = ["run", "series", "model"] + [c for m in METRICS for c in (m, f"{m}_sd")]
    summary = pd.DataFrame(summary).reindex(columns=cols)
    config, curves = pd.DataFrame(config), pd.DataFrame(curves)

    # Validation-based selection table: only compare runs that use the same loss function
    lstm = summary[summary["model"] == "LSTM (mean of seeds)"][["run", "series", "MAPE"]].rename(columns={"MAPE": "test_MAPE"})
    selection = config.merge(lstm, on=["run", "series"])[
        ["series", "loss", "run", "batch_size", "split_mode", "val_loss_mean", "val_loss_sd", "test_MAPE"]]
    selection = selection.sort_values(["series", "loss", "val_loss_mean"]).reset_index(drop=True)

    summary.to_csv(RESULTS / "summary.csv", index=False)
    config.to_csv(RESULTS / "config.csv", index=False)
    selection.to_csv(RESULTS / "selection.csv", index=False)
    curves.to_csv(RESULTS / "curves.csv", index=False)

    lines = ["# LSTM forecaster results (Total = context + generated tokens, test split)", "", PAPER, ""]
    for series, g in summary.groupby("series", sort=False):
        lines += [f"## {series}", "", "| run | model | MAPE % | NMAE | NMSE (Eq. 17) | NMSE / variance |", "|---|---|---|---|---|---|"]
        for _, x in g.iterrows():
            def fmt(m, nd):
                if pd.isna(x[m]):
                    return "-"
                sd = x.get(f"{m}_sd")
                return f"{x[m]:.{nd}f}" + (f" ± {sd:.{nd}f}" if pd.notna(sd) else "")
            lines.append(f"| {x['run']} | {x['model']} | {fmt('MAPE', 1)} | {fmt('NMAE', 4)} | {fmt('NMSE', 4)} | {fmt('NMSE_var', 3)} |")
        lines.append("")
    lines += ["Choose settings from selection.csv (validation loss, same loss function only), not from the test columns.", ""]
    (RESULTS / "summary.md").write_text("\n".join(lines))

    with pd.ExcelWriter(RESULTS / "results_summary.xlsx") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        selection.to_excel(xw, sheet_name="Selection", index=False)
        config.to_excel(xw, sheet_name="Config", index=False)
        curves.to_excel(xw, sheet_name="Curves", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(40, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
            ws.freeze_panes = "A2"
    print(f"Read {len(files)} metric files: {', '.join(run_name(f) for f in files)}")
    print(f"Wrote summary.csv, summary.md, config.csv, selection.csv, curves.csv, results_summary.xlsx in {RESULTS}")
    print(selection.to_string(index=False))


if __name__ == "__main__":
    main()
