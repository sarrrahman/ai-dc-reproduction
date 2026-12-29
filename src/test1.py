from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".")  # run from C:\project\ai-dc-reproduction
RAW = ROOT / "data" / "raw"
SAMPLE = ROOT / "data" / "processed" / "requests_sample_v2.csv.gz"
CLASSES = ["small", "medium", "large"]
CTX_EDGES, GEN_EDGES = [256, 1024], [100, 350]


def label(ctx, gen):
    c = np.digitize(ctx, CTX_EDGES)
    g = np.digitize(gen, GEN_EDGES)
    return np.maximum(c, g)


def mix_str(codes):
    vc = pd.Series(codes).value_counts(normalize=True).reindex([0, 1, 2], fill_value=0) * 100
    return f"S={vc[0]:.1f}%  M={vc[1]:.1f}%  L={vc[2]:.1f}%"


df = pd.read_csv(SAMPLE, parse_dates=["TIMESTAMP"])
codes = label(df["ContextTokens"], df["GeneratedTokens"])

print("=== 1. Breakdown & Zero/Tiny-Token Filtering (5-day sample) ===")
print("Baseline max(ctx, gen):", mix_str(codes))
print("Context only:         ", mix_str(np.digitize(df["ContextTokens"], CTX_EDGES)))
print("Generated only:       ", mix_str(np.digitize(df["GeneratedTokens"], GEN_EDGES)))

for desc, mask in [
    ("Context == 0", df["ContextTokens"] == 0),
    ("Generated == 0", df["GeneratedTokens"] == 0),
    ("Context == 0 or Gen == 0", (df["ContextTokens"] == 0) | (df["GeneratedTokens"] == 0)),
    ("Generated <= 1", df["GeneratedTokens"] <= 1),
    ("Context < 16", df["ContextTokens"] < 16),
]:
    print(f"Drop {desc:24s}: removed {mask.sum():6d} ({mask.mean()*100:5.2f}%) -> {mix_str(codes[~mask])}")

print("\n=== 2. Table VIII Quantiles vs. 3.6% / 42.8% ===")
print(f"Context < 256: {(df['ContextTokens'] < 256).mean()*100:.1f}%, < 1024: {(df['ContextTokens'] < 1024).mean()*100:.1f}%")
print(f"Gen     < 100: {(df['GeneratedTokens'] < 100).mean()*100:.1f}%, < 350 : {(df['GeneratedTokens'] < 350).mean()*100:.1f}%")
print("Context P3.6 / P42.8:", np.quantile(df["ContextTokens"], [0.036, 0.428]).round(1))
print("Gen     P3.6 / P42.8:", np.quantile(df["GeneratedTokens"], [0.036, 0.428]).round(1))
print("Total   P3.6 / P42.8:", np.quantile(df["total_tokens"], [0.036, 0.428]).round(1))

print("\n=== 3. Rolling Window 'small' % Range (5-day combined sample) ===")
hourly = (
    pd.crosstab(df["TIMESTAMP"].dt.floor("1h"), pd.Series(codes).map(dict(enumerate(CLASSES))))
    .reindex(columns=CLASSES, fill_value=0)
    .resample("1h").sum()
)
for hrs in (1, 12, 24):
    r = hourly.rolling(hrs).sum().dropna()
    s_pct = 100 * r["small"] / r.sum(axis=1)
    print(f"{hrs:2d}h window small%: min={s_pct.min():.2f}% ({s_pct.idxmin()}), max={s_pct.max():.2f}% ({s_pct.idxmax()})")

print("\n=== 4. Full 7-Day Daily Mix (including excluded edge days) ===")
for kind in ("code", "conv"):
    path = RAW / f"AzureLLMInferenceTrace_{kind}_1week.csv"
    totals = None
    for chunk in pd.read_csv(path, usecols=["TIMESTAMP", "ContextTokens", "GeneratedTokens"], chunksize=1_000_000):
        day = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601").dt.date
        lbl = pd.Series(label(chunk["ContextTokens"], chunk["GeneratedTokens"])).map(dict(enumerate(CLASSES)))
        ct = pd.crosstab(day, lbl).reindex(columns=CLASSES, fill_value=0)
        totals = ct if totals is None else totals.add(ct, fill_value=0)
    pct = (100 * totals.div(totals.sum(axis=1), axis=0)).round(1)
    pct["rows"] = totals.sum(axis=1).astype(int)
    print(f"\n-- {kind} (full 7 days) --")
    print(pct)