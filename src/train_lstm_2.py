"""LSTM token forecaster (Table V): 4 bins in (2 h), next 30-min bin out.

Run from the repo root:  python src/train_lstm.py
From the paper: 2 layers, 128 units, Adam, lr 0.001, 8 epochs, 80/10/10, Eqs. 16-18.
Our choices (paper does not say): MSE loss, batch size 16, linear output, seeds 0-4.
Optional flags: --seeds, --epochs, --batch-size, --lr, --loss, --best-val, --suffix.
"""
import argparse
import copy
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


def train(x, y, split, seed, epochs, batch_size, lr, loss_name, best_val):
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    torch.manual_seed(seed)
    model = Forecaster()
    losses = {"mse": nn.MSELoss(), "l1": nn.L1Loss(), "huber": nn.SmoothL1Loss()}
    loss_fn = losses[loss_name]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx = torch.from_numpy(np.flatnonzero(split == "train"))
    val = torch.from_numpy(split == "val")

    history = {"train_loss": [], "val_loss": []}
    best_loss, best_epoch, best_state = float("inf"), epochs, None

    for epoch in range(epochs):
        model.train()
        train_sum, n_train = 0.0, 0
        for b in idx[torch.randperm(len(idx))].split(batch_size):
            opt.zero_grad()
            loss = loss_fn(model(x[b]), y[b])
            loss.backward()
            opt.step()
            train_sum += loss.item() * len(b)
            n_train += len(b)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x[val]), y[val]).item()

        history["train_loss"].append(train_sum / n_train)
        history["val_loss"].append(val_loss)
        if best_val and val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())

    if best_val and best_state is not None:
        model.load_state_dict(best_state)
    final_val = best_loss if best_val else history["val_loss"][-1]
    return model, final_val, best_epoch, history


def run(name, seeds, epochs, batch_size, lr, loss_name, best_val, out_suffix):
    suffix = "" if name == "combined" else f"_{name}"
    df = pd.read_csv(DATA / f"series_30min{suffix}_v2.csv")
    meta = json.loads((DATA / "meta_v2.json").read_text())["train_min_max"][name]
    lo = np.array([meta[c]["min"] for c in COLS], float)
    hi = np.array([meta[c]["max"] for c in COLS], float)
    x, y, split = windows(df)
    test = split == "test"
    actual = df[COLS].to_numpy(float)[LOOKBACK:][test]
    previous = df[COLS].to_numpy(float)[LOOKBACK - 1:-1][test]   # persistence baseline

    scores, val_losses, best_epochs, histories = [], [], [], []
    for seed in range(seeds):
        model, val_loss, best_epoch, history = train(
            x, y, split, seed, epochs, batch_size, lr, loss_name, best_val
        )
        model.eval()
        with torch.no_grad():
            pred = inverse_scale(model(x[torch.from_numpy(test)]).numpy(), lo, hi)
        scores.append(score(actual, pred))
        val_losses.append(val_loss)
        best_epochs.append(best_epoch)
        histories.append(history)
        times = df["TIMESTAMP"][LOOKBACK:][test]
        pd.DataFrame(
            np.c_[actual, pred], index=times,
            columns=[f"actual_{c}" for c in COLS] + [f"pred_{c}" for c in COLS],
        ).to_csv(RESULTS / f"lstm_pred_{name}{out_suffix}_seed{seed}.csv")
        torch.save(model.state_dict(), RESULTS / f"lstm_{name}{out_suffix}_seed{seed}.pt")

    summary = {
        t: {
            m: {
                "mean": float(np.mean([s[t][m] for s in scores])),
                "std": float(np.std([s[t][m] for s in scores], ddof=1 if len(scores) > 1 else 0)),
            }
            for m in ("MAPE", "NMSE", "NMAE")
        }
        for t in scores[0]
    }
    return {
        "test_bins": int(test.sum()),
        "seeds": seeds,
        "config": {
            "lookback": LOOKBACK,
            "hidden": HIDDEN,
            "layers": LAYERS,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "loss": loss_name,
            "best_val": best_val,
        },
        "best_epoch": best_epochs,
        "val_loss": val_losses,
        "history": histories,
        "lstm": summary,
        "persistence": score(actual, previous),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--loss", choices=("mse", "l1", "huber"), default="mse")
    ap.add_argument("--best-val", action="store_true")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {
        n: run(n, args.seeds, args.epochs, args.batch_size, args.lr,
               args.loss, args.best_val, args.suffix)
        for n in ("combined", "code", "conv")
    }
    (RESULTS / f"lstm_metrics{args.suffix}.json").write_text(json.dumps(results, indent=2))
    for n, r in results.items():
        t, p = r["lstm"]["Total"], r["persistence"]["Total"]
        print(f"{n:9s} Total MAPE {t['MAPE']['mean']:.1f}% (sd {t['MAPE']['std']:.1f}), "
              f"NMAE {t['NMAE']['mean']:.4f}, NMSE {t['NMSE']['mean']:.4f} "
              f"| pers MAPE {p['MAPE']:.1f}%, NMAE {p['NMAE']:.4f} "
              f"| best_ep {r['best_epoch']}")