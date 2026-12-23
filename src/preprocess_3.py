"""Build the LSTM series and the classifier sample from the raw traces.

Inputs : data/raw/AzureLLMInferenceTrace_{code,conv}_1week.csv  (TIMESTAMP, ContextTokens, GeneratedTokens)
Outputs (data/processed, with --suffix appended; default '_v2'):
  series_30min{suffix}.csv       combined code + conversation series (5-day calendar overlap)
  series_30min_code{suffix}.csv  code-only series, own 80/10/10 split         (C2, C9)
  series_30min_conv{suffix}.csv  conversation-only series, own 80/10/10 split (C2, C9)
  requests_sample{suffix}.csv.gz request sample with Table VIII labels + chrono & stratified splits
  meta{suffix}.json              counts, scalers, class mixes and checks against the paper

Change tags (C1-C11) refer to the Code Log sheet in reference_tracker.xlsx.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
BIN, SEED = "30min", 42
DEFAULT_SAMPLE_FRAC = 0.005          # C5: command-line option
DEFAULT_SUFFIX = "_v2"               # Keep v1 outputs untouched by default
COLS = ["ContextTokens", "GeneratedTokens"]
CLASSES = ["small", "medium", "large"]
CONTEXT_EDGES = [256, 1024]          # Table VIII lower bounds of medium and large
GENERATED_EDGES = [100, 350]
OVER_CONTEXT = 8192                  # C6: Table VIII's Long range stops here
SPLITS = ["train", "val", "test"]
PAPER_TEST_MIX = {"small": 3.6, "medium": 39.2, "large": 57.2}   # Sec. IV-D, test set, percent
PAPER_FIG13_TEST_STEPS = 11          # C3: test steps visible in Fig. 13
PAPER_FIG13_TOKENS = (1e8, 3.5e8)    # C2: token range per 30-min step in Fig. 13 (figure reading)
MIN_TEST_PER_CLASS = 200             # C5: about +-7 points at 95% for a 50% accuracy


def read_trace(kind, sample_frac):
    """Return (30-min token sums, random request sample) for one trace."""
    sums, samples = [], []
    path = RAW / f"AzureLLMInferenceTrace_{kind}_1week.csv"
    for i, chunk in enumerate(pd.read_csv(path, usecols=["TIMESTAMP", *COLS], chunksize=1_000_000)):
        chunk["TIMESTAMP"] = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601")
        sums.append(chunk.groupby(chunk["TIMESTAMP"].dt.floor(BIN))[COLS].sum())
        samples.append(chunk.sample(frac=sample_frac, random_state=SEED + i))
    series = pd.concat(sums).groupby(level=0).sum().sort_index()
    print(f"{kind}: {series.index[0]} -> {series.index[-1]} ({len(series)} bins)")
    return series, pd.concat(samples).assign(trace=kind)


def split_bounds(index):
    """C9: chronological 80/10/10 boundaries computed on a series' own index."""
    n = len(index)
    return index[int(n * 0.8)], index[int(n * 0.9)]


def split_labels(times, train_end, val_end):
    return np.where(times < train_end, "train", np.where(times < val_end, "val", "test"))


def stratified_split(df, cols=("trace", "size_class"), seed=SEED):
    """C11: deterministic 80/10/10 split stratified by (trace, size_class) for DistilBERT checks."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(df), dtype=object)
    for _, idx in df.groupby(list(cols), sort=True).indices.items():
        idx = np.array(idx, copy=True)
        rng.shuffle(idx)
        n1, n2 = int(len(idx) * 0.8), int(len(idx) * 0.9)
        out[idx[:n1]] = "train"
        out[idx[n1:n2]] = "val"
        out[idx[n2:]] = "test"
    return out


def finish_series(df, train_end, val_end):
    """Add split labels and min-max columns fitted on the training bins only."""
    df = df[COLS].copy()
    df["split"] = split_labels(df.index, train_end, val_end)
    stats = df.loc[df["split"] == "train", COLS].agg(["min", "max"])
    for col in COLS:
        lo, hi = stats.loc["min", col], stats.loc["max", col]
        df[f"{col}_norm"] = (df[col] - lo) / (hi - lo) if hi > lo else 0.0
    return df, stats


# C4: the paper defines its error metrics on raw token counts (Eqs. 16-18), so scaled
# forecasts must be inverted before scoring.
def inverse_scale(x, lo, hi):
    return np.asarray(x) * (hi - lo) + lo


def forecast_metrics(actual, predicted):
    """MAPE, NMSE and NMAE as in Eqs. 16-18, on raw token counts."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    if a.size == 0 or np.any(a == 0):
        raise ValueError("actual must be non-empty and strictly non-zero for MAPE/NMSE/NMAE")
    return {"MAPE": float(100 / len(a) * np.sum(np.abs((a - p) / a))),
            "NMSE": float(np.sum((a - p) ** 2) / np.sum(a ** 2)),
            "NMAE": float(np.sum(np.abs(a - p)) / np.sum(np.abs(a)))}


def series_summary(df):
    """C2/C3/C4: sizes, token scale per bin and out-of-range scaled values."""
    total = df["ContextTokens"] + df["GeneratedTokens"]
    test = df["split"] == "test"
    outside = {c: int(((df.loc[df["split"] != "train", f"{c}_norm"] < 0)
                       | (df.loc[df["split"] != "train", f"{c}_norm"] > 1)).sum()) for c in COLS}
    return {"bins": len(df),
            "gaps": int((df.index.to_series().diff().dropna() != pd.Timedelta(BIN)).sum()),
            "split_bins": df["split"].value_counts().reindex(SPLITS, fill_value=0).to_dict(),
            "total_tokens_per_bin": {"min": float(total.min()), "mean": float(total.mean()),
                                     "max": float(total.max()), "test_mean": float(total[test].mean())},
            "val_test_bins_outside_0_1": outside}


def class_tables(req, split_col="split", exclude_over_8192=False):
    """C7/C11: class counts, class percentages, and row split shares per trace."""
    out = {}
    groups = [("combined", req)] + [(k, v) for k, v in req.groupby("trace")]
    for name, sub in groups:
        if exclude_over_8192:
            sub = sub[~sub["over_8192"]]
        counts = pd.crosstab(sub[split_col], sub["size_class"]).reindex(index=SPLITS, columns=CLASSES, fill_value=0)
        row_totals = counts.sum(axis=1)
        row_share = (100 * row_totals / max(int(row_totals.sum()), 1)).round(1)
        pct = (100 * counts.div(row_totals.replace(0, np.nan), axis=0)).round(1).fillna(0)
        out[name] = {"row_share_percent": row_share.to_dict(),
                     "counts": counts.to_dict(orient="index"),
                     "percent": pct.to_dict(orient="index")}
    return out


def _jsonable(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=DEFAULT_SAMPLE_FRAC,
                    help="fraction of requests kept for the classifier sample (C5)")
    ap.add_argument("--drop-over-8192", action="store_true",
                    help="drop requests with 8,192 or more context tokens instead of labelling them large (C6)")
    ap.add_argument("--suffix", default=DEFAULT_SUFFIX,
                    help="suffix appended to output filenames (e.g. _v2; pass '' for default names)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (code, code_s), (conv, conv_s) = read_trace("code", args.sample_frac), read_trace("conv", args.sample_frac)

    # Combined series: true calendar overlap of both services (5 days; code and conv are offset by 2 days)
    both = code.join(conv, how="inner", lsuffix="_code", rsuffix="_conv")
    for col in COLS:
        both[col] = both[f"{col}_code"] + both[f"{col}_conv"]
    both = both[COLS]

    # C2/C3/C9: each series gets its own chronological 80/10/10 cut and saved train_min_max scaler
    per_trace, split_boundaries, train_min_max = {}, {}, {}
    for name, raw in (("combined", both), ("code", code), ("conv", conv)):
        t_end, v_end = split_bounds(raw.index)
        df_out, stats = finish_series(raw, t_end, v_end)
        per_trace[name] = df_out
        split_boundaries[name] = {"start": raw.index[0], "train_end": t_end, "val_end": v_end, "end": raw.index[-1]}
        train_min_max[name] = stats.to_dict()
        base = "series_30min" if name == "combined" else f"series_30min_{name}"
        df_out.to_csv(OUT / f"{base}{args.suffix}.csv", index_label="TIMESTAMP")

    # C1: reset_index(drop=True) after deterministic timestamp sort on the combined overlap window
    req = pd.concat([code_s, conv_s]).sort_values("TIMESTAMP", kind="mergesort").reset_index(drop=True)
    req = req[req["TIMESTAMP"].dt.floor(BIN).isin(per_trace["combined"].index)].reset_index(drop=True)
    comb_b = split_boundaries["combined"]
    req["split"] = split_labels(req["TIMESTAMP"], comb_b["train_end"], comb_b["val_end"])
    req["total_tokens"] = req[COLS].sum(axis=1)

    # Table VIII: each length gets a class; a mismatch takes the higher one
    ctx = np.digitize(req["ContextTokens"], CONTEXT_EDGES)
    gen = np.digitize(req["GeneratedTokens"], GENERATED_EDGES)
    req["size_class"] = np.array(CLASSES)[np.maximum(ctx, gen)]
    req["over_8192"] = req["ContextTokens"] >= OVER_CONTEXT
    n_over = int(req["over_8192"].sum())

    if args.drop_over_8192:
        req = req[~req["over_8192"]].reset_index(drop=True)
    # C11: add stratified 80/10/10 split alongside chronological split
    req["split_stratified"] = stratified_split(req)
    req.to_csv(OUT / f"requests_sample{args.suffix}.csv.gz", index=False)

    tables_chrono = class_tables(req, split_col="split")
    tables_strat = class_tables(req, split_col="split_stratified")
    tables_no_8192 = class_tables(req, split_col="split", exclude_over_8192=True)

    # C7/C10: distance and sample-size warnings computed on the active exported dataset
    distance_chrono = {name: round(max(abs(t["percent"]["test"][c] - PAPER_TEST_MIX[c]) for c in CLASSES), 1)
                       for name, t in tables_chrono.items()}
    distance_strat = {name: round(max(abs(t["percent"]["test"][c] - PAPER_TEST_MIX[c]) for c in CLASSES), 1)
                      for name, t in tables_strat.items()}

    warnings = []
    for name, df in per_trace.items():
        if series_summary(df)["gaps"] > 0:
            warnings.append(f"series '{name}' has missing 30-min bin gaps; reindex before LSTM windowing")
    for name, t in tables_chrono.items():
        for c in CLASSES:
            k = t["counts"]["test"][c]
            if k < MIN_TEST_PER_CLASS:
                warnings.append(f"only {k} '{c}' requests in '{name}' chrono test split (want >= {MIN_TEST_PER_CLASS})")

    meta = {"series": {name: series_summary(df) for name, df in per_trace.items()},
            "paper_fig13_test_steps": PAPER_FIG13_TEST_STEPS,
            "paper_fig13_tokens_per_bin_figure_reading": list(PAPER_FIG13_TOKENS),
            "split_boundaries": split_boundaries,
            "train_min_max": train_min_max,
            "sample_frac": args.sample_frac, "request_rows": len(req),
            "context_8192_or_more": n_over, "dropped_over_8192": args.drop_over_8192,
            "class_tables_chrono": tables_chrono,
            "class_tables_stratified": tables_strat,
            "class_tables_chrono_excluding_over_8192": tables_no_8192,
            "paper_test_mix_percent": PAPER_TEST_MIX,
            "test_mix_max_gap_points": {"chrono": distance_chrono, "stratified": distance_strat},
            "warnings": warnings}
    (OUT / f"meta{args.suffix}.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    print(json.dumps({k: meta[k] for k in ("series", "split_boundaries", "test_mix_max_gap_points", "warnings")},
                     indent=2, default=_jsonable))


if __name__ == "__main__":
    main()