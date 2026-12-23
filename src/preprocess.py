"""Build the LSTM series and the classifier sample from the raw traces."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
BIN, SAMPLE_FRAC, SEED = "30min", 0.005, 42
COLS = ["ContextTokens", "GeneratedTokens"]


def read_trace(kind):
    """Return (30-min token sums, random request sample) for one trace."""
    sums, samples = [], []
    path = RAW / f"AzureLLMInferenceTrace_{kind}_1week.csv"
    for i, chunk in enumerate(pd.read_csv(path, chunksize=1_000_000)):
        chunk["TIMESTAMP"] = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601")
        sums.append(chunk.groupby(chunk["TIMESTAMP"].dt.floor(BIN))[COLS].sum())
        samples.append(chunk.sample(frac=SAMPLE_FRAC, random_state=SEED + i))
    series = pd.concat(sums).groupby(level=0).sum().sort_index()
    print(f"{kind}: {series.index[0]} -> {series.index[-1]} ({len(series)} bins)")
    return series, pd.concat(samples).assign(trace=kind)


def split_labels(times, train_end, val_end):
    return np.where(times < train_end, "train", np.where(times < val_end, "val", "test"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (code, code_s), (conv, conv_s) = read_trace("code"), read_trace("conv")

    series = code.join(conv, how="inner", lsuffix="_code", rsuffix="_conv")
    for col in COLS:
        series[col] = series[f"{col}_code"] + series[f"{col}_conv"]
    series = series[COLS]
    gaps = int((series.index.to_series().diff().dropna() != pd.Timedelta(BIN)).sum())

    n = len(series)
    train_end, val_end = series.index[int(n * 0.8)], series.index[int(n * 0.9)]
    series["split"] = split_labels(series.index, train_end, val_end)
    stats = series.loc[series["split"] == "train", COLS].agg(["min", "max"])
    for col in COLS:
        lo, hi = stats[col]
        series[f"{col}_norm"] = (series[col] - lo) / (hi - lo)
    series.to_csv(OUT / "series_30min.csv", index_label="TIMESTAMP")

    req = pd.concat([code_s, conv_s]).sort_values("TIMESTAMP")
    req = req[req["TIMESTAMP"].dt.floor(BIN).isin(series.index)].copy()
    req["split"] = split_labels(req["TIMESTAMP"], train_end, val_end)
    req["total_tokens"] = req[COLS].sum(axis=1)
    cuts = req.loc[req["split"] == "train", "total_tokens"].quantile([1 / 3, 2 / 3]).tolist()
    req["size_class"] = pd.cut(req["total_tokens"], [-np.inf, *cuts, np.inf],
                               labels=["small", "medium", "large"])
    req.to_csv(OUT / "requests_sample.csv.gz", index=False)

    meta = {"bins": n, "gaps": gaps, "class_cuts": cuts,
            "split_bins": series["split"].value_counts().to_dict(),
            "request_rows": len(req),
            "train_min_max": stats.to_dict()}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(json.dumps(meta, indent=2, default=float))


if __name__ == "__main__":
    main()
