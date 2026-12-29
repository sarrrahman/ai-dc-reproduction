"""Build the LSTM series and the classifier sample from the raw traces.

Inputs : data/raw/AzureLLMInferenceTrace_{code,conv}_1week.csv  (TIMESTAMP, ContextTokens, GeneratedTokens)
Outputs (data/processed):
  series_30min.csv         combined code + conversation series (default LSTM input)
  series_30min_code.csv    code-only series                      (change C2)
  series_30min_conv.csv    conversation-only series              (change C2)
  requests_sample.csv.gz   request sample with Table VIII class labels
  meta.json                counts, class mixes and checks against the paper

Change tags (C1-C8) refer to the Code Log sheet in reference_tracker.xlsx.

C8 (no code change): the Azure traces contain token counts only, no prompt text, so the
classifier input can only be the context length (the paper's two descriptions, G32, cannot
both be reproduced from this data).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
BIN, SEED = "30min", 42
DEFAULT_SAMPLE_FRAC = 0.005          # C5: now a command-line option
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
    for i, chunk in enumerate(pd.read_csv(path, chunksize=1_000_000)):
        chunk["TIMESTAMP"] = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601")
        sums.append(chunk.groupby(chunk["TIMESTAMP"].dt.floor(BIN))[COLS].sum())
        samples.append(chunk.sample(frac=sample_frac, random_state=SEED + i))
    series = pd.concat(sums).groupby(level=0).sum().sort_index()
    print(f"{kind}: {series.index[0]} -> {series.index[-1]} ({len(series)} bins)")
    return series, pd.concat(samples).assign(trace=kind)


def split_labels(times, train_end, val_end):
    return np.where(times < train_end, "train", np.where(times < val_end, "val", "test"))


def finish_series(df, train_end, val_end):
    """Add split labels and min-max columns fitted on the training bins only."""
    df = df[COLS].copy()
    df["split"] = split_labels(df.index, train_end, val_end)
    stats = df.loc[df["split"] == "train", COLS].agg(["min", "max"])
    for col in COLS:
        lo, hi = stats[col]
        df[f"{col}_norm"] = (df[col] - lo) / (hi - lo)
    return df, stats


# C4: the paper defines its error metrics on raw token counts (Eqs. 16-18), so scaled
# forecasts must be inverted before scoring.
def inverse_scale(x, lo, hi):
    return np.asarray(x) * (hi - lo) + lo


def forecast_metrics(actual, predicted):
    """MAPE, NMSE and NMAE exactly as in Eqs. 16-18, on raw token counts."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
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
            "split_bins": df["split"].value_counts().to_dict(),
            "total_tokens_per_bin": {"min": float(total.min()), "mean": float(total.mean()),
                                     "max": float(total.max()), "test_mean": float(total[test].mean())},
            "val_test_bins_outside_0_1": outside}

def class_tables(req, exclude_over_8192=False):
    """C7: class counts and percent per split, for the combined sample and for each trace."""
    out = {}
    groups = [("combined", req)] + [(k, v) for k, v in req.groupby("trace")]
    for name, sub in groups:
        if exclude_over_8192:
            sub = sub[~sub["over_8192"]]
        counts = pd.crosstab(sub["split"], sub["size_class"]).reindex(index=SPLITS, columns=CLASSES, fill_value=0)
        pct = (100 * counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)).round(1).fillna(0)
        out[name] = {"counts": counts.to_dict(orient="index"), "percent": pct.to_dict(orient="index")}
    return out


def _jsonable(o):
    return o.item() if isinstance(o, np.generic) else str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=DEFAULT_SAMPLE_FRAC,
                    help="fraction of requests kept for the classifier sample (C5)")
    ap.add_argument("--drop-over-8192", action="store_true",
                    help="drop requests with 8,192 or more context tokens instead of labelling them large (C6)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (code, code_s), (conv, conv_s) = read_trace("code", args.sample_frac), read_trace("conv", args.sample_frac)

    # Combined series: both services summed per bin (an assumption; the paper says only "the Azure trace")
    both = code.join(conv, how="inner", lsuffix="_code", rsuffix="_conv")
    for col in COLS:
        both[col] = both[f"{col}_code"] + both[f"{col}_conv"]
    both = both[COLS]

    # C3: chronological 80/10/10 cut, boundaries taken from the combined series
    n = len(both)
    train_end, val_end = both.index[int(n * 0.8)], both.index[int(n * 0.9)]
    series, stats = finish_series(both, train_end, val_end)
    series.to_csv(OUT / "series_30min.csv", index_label="TIMESTAMP")
    # C2: the same cut applied to each service on its own
    per_trace = {"combined": series}
    for name, raw in (("code", code), ("conv", conv)):
        per_trace[name], _ = finish_series(raw, train_end, val_end)
        per_trace[name].to_csv(OUT / f"series_30min_{name}.csv", index_label="TIMESTAMP")

    # C1: reset_index(drop=True). The two samples keep their own row numbers, so without it the
    # combined frame has duplicate labels and the later crosstab fails.
    req = pd.concat([code_s, conv_s]).sort_values("TIMESTAMP").reset_index(drop=True)
    req = req[req["TIMESTAMP"].dt.floor(BIN).isin(series.index)].copy()
    req["split"] = split_labels(req["TIMESTAMP"], train_end, val_end)
    req["total_tokens"] = req[COLS].sum(axis=1)
    # Table VIII: each length gets a class; a mismatch takes the higher one
    ctx = np.digitize(req["ContextTokens"], CONTEXT_EDGES)
    gen = np.digitize(req["GeneratedTokens"], GENERATED_EDGES)
    req["size_class"] = np.array(CLASSES)[np.maximum(ctx, gen)]
    # C6: flag requests above Table VIII's range so either choice can be made later
    req["over_8192"] = req["ContextTokens"] >= OVER_CONTEXT
    n_over = int(req["over_8192"].sum())
    tables_with = class_tables(req)
    tables_without = class_tables(req, exclude_over_8192=True)
    if args.drop_over_8192:
        req = req[~req["over_8192"]].reset_index(drop=True)
    req.to_csv(OUT / "requests_sample.csv.gz", index=False)

    # C7: how close each trace's test mix is to the paper's 3.6 / 39.2 / 57.2%
    distance = {name: round(max(abs(t["percent"]["test"][c] - PAPER_TEST_MIX[c]) for c in CLASSES), 1)
                for name, t in tables_with.items()}
    # C5: enough test examples per class to judge per-class accuracy?
    warnings = []
    for c in CLASSES:
        k = tables_with["combined"]["counts"]["test"][c]
        if k < MIN_TEST_PER_CLASS:
            warnings.append(f"only {k} '{c}' requests in the test split (want at least {MIN_TEST_PER_CLASS}); "
                            f"raise --sample-frac")

    meta = {"series": {name: series_summary(df) for name, df in per_trace.items()},
            "paper_fig13_test_steps": PAPER_FIG13_TEST_STEPS,
            "paper_fig13_tokens_per_bin_figure_reading": list(PAPER_FIG13_TOKENS),
            "split_boundaries": {"train_end": train_end, "val_end": val_end},
            "train_min_max": stats.to_dict(),
            "sample_frac": args.sample_frac, "request_rows": len(req),
            "context_8192_or_more": n_over, "dropped_over_8192": args.drop_over_8192,
            "class_tables": tables_with, "class_tables_excluding_over_8192": tables_without,
            "paper_test_mix_percent": PAPER_TEST_MIX,
            "test_mix_max_gap_points": distance,
            "warnings": warnings}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=_jsonable))
    print(json.dumps({k: meta[k] for k in ("series", "context_8192_or_more", "test_mix_max_gap_points", "warnings")},
                     indent=2, default=_jsonable))


if __name__ == "__main__":
    main()