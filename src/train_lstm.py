"""LSTM token forecaster (Table V): 4 bins in (2 h), next 30-min bin out.

Run from the repo root:  python src/train_lstm.py
From the paper: 2 layers, 128 units, Adam, lr 0.001, 8 epochs, 80/10/10, Eqs. 16-18.
Our choices (paper does not say): MSE loss, batch size 16, linear output, seeds 0-4.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from preprocess_3 import COLS, forecast_metrics, inverse_scale

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data" / "processed", ROOT / "results"
LOOKBACK, HIDDEN, LAYERS, LR, EPOCHS, BATCH = 4, 128, 2, 1e-3, 8, 16


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(COLS), HIDDEN, LAYERS, batch_first=True)
        self.out = nn.Linear(HIDDEN, len(COLS))   # linear, so peaks above train max are allowed

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


def windows(df):
    """Each sample is assigned to the split of its TARGET bin."""
    v = df[[f"{c}_norm" for c in COLS]].to_numpy("float32")
    x = np.stack([v[i - LOOKBACK:i] for i in range(LOOKBACK, len(v))])
    return torch.from_numpy(x), torch.from_numpy(v[LOOKBACK:]), df["split"].to_numpy()[LOOKBACK:]


def score(actual, pred):
    out = {c: forecast_metrics(actual[:, i], pred[:, i]) for i, c in enumerate(COLS)}
    out["Total"] = forecast_metrics(actual.sum(1), pred.sum(1))
    return out


def train(x, y, split, seed, epochs):
    torch.manual_seed(seed)
    model, loss_fn = Forecaster(), nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    idx = torch.from_numpy(np.flatnonzero(split == "train"))
    val = torch.from_numpy(split == "val")
    for epoch in range(epochs):
        model.train()
        for b in idx[torch.randperm(len(idx))].split(BATCH):
            opt.zero_grad()
            loss_fn(model(x[b]), y[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x[val]), y[val]).item()
    return model, val_loss


def run(name, seeds, epochs):
    suffix = "" if name == "combined" else f"_{name}"
    df = pd.read_csv(DATA / f"series_30min{suffix}_v2.csv")
    meta = json.loads((DATA / "meta_v2.json").read_text())["train_min_max"][name]
    lo = np.array([meta[c]["min"] for c in COLS], float)
    hi = np.array([meta[c]["max"] for c in COLS], float)
    x, y, split = windows(df)
    test = split == "test"
    actual = df[COLS].to_numpy(float)[LOOKBACK:][test]
    previous = df[COLS].to_numpy(float)[LOOKBACK - 1:-1][test]   # persistence baseline

    scores, val_losses = [], []
    for seed in range(seeds):
        model, val_loss = train(x, y, split, seed, epochs)
        with torch.no_grad():
            pred = inverse_scale(model(x[torch.from_numpy(test)]).numpy(), lo, hi)
        scores.append(score(actual, pred))
        val_losses.append(val_loss)
        times = df["TIMESTAMP"][LOOKBACK:][test]
        pd.DataFrame(np.c_[actual, pred], index=times,
                     columns=[f"actual_{c}" for c in COLS] + [f"pred_{c}" for c in COLS]
                     ).to_csv(RESULTS / f"lstm_pred_{name}_seed{seed}.csv")
        torch.save(model.state_dict(), RESULTS / f"lstm_{name}_seed{seed}.pt")

    summary = {t: {m: {"mean": float(np.mean([s[t][m] for s in scores])),
                       "std": float(np.std([s[t][m] for s in scores]))}
                   for m in ("MAPE", "NMSE", "NMAE")} for t in scores[0]}
    return {"test_bins": int(test.sum()), "seeds": seeds, "epochs": epochs,
            "val_mse": val_losses, "lstm": summary, "persistence": score(actual, previous)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    results = {n: run(n, args.seeds, args.epochs) for n in ("combined", "code", "conv")}
    (RESULTS / "lstm_metrics.json").write_text(json.dumps(results, indent=2))
    for n, r in results.items():
        t, p = r["lstm"]["Total"], r["persistence"]["Total"]
        print(f"{n:9s} Total MAPE {t['MAPE']['mean']:.1f}% (sd {t['MAPE']['std']:.1f}), "
              f"NMAE {t['NMAE']['mean']:.4f}, NMSE {t['NMSE']['mean']:.4f} | "
              f"persistence MAPE {p['MAPE']:.1f}%, NMAE {p['NMAE']:.4f}")
