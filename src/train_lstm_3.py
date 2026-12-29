"""LSTM token forecaster (Table V): 4 bins in (2 h), next 30-min bin out.

Run from the repo root:  python src/train_lstm_3.py
Paper-faithful comparison run:  python src/train_lstm_3.py --paper-faithful

FIXED, because the paper specifies them (do not change):
  2 LSTM layers, 128 hidden units, Adam, learning rate 0.001 (constant), 8 epochs,
  2-hour lookback (4 bins) on [n_t, g_t], next 30-min bin out, 80/10/10 split,
  metrics MAPE / NMSE / NMAE on raw token counts (Eqs. 16-18).

CHANGED, because the paper does not specify them (each is switchable, see --help):
  [U1] target representation : log-ratio to the last bin, prediction = last bin * exp(output)
  [U2] output head           : zero-initialised, so training starts from the persistence forecast
  [U3] loss                  : L1 on the log-ratio (close to the relative error that MAPE measures)
  [U4] batch size            : 4 (more updates inside the fixed 8 epochs)
  [U5] regularisation        : dropout 0.2 between the two LSTM layers, Adam weight decay 1e-5,
                               gradient clipping at 1.0
  [U6] seeds                 : 0-4, plus the average of the 5 seeds' forecasts as an ensemble row
  [U7] extra baselines       : seasonal-naive (same bin yesterday) and ridge regression on the 4 lags
  [U8] diagnostics           : weekdays covered by the test bins

--paper-faithful restores the previous settings (absolute target, MSE, batch 16, no dropout,
no weight decay, no clipping) so the two can be compared on identical data.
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

# Fixed by the paper (Table V)
LOOKBACK, HIDDEN, LAYERS, LR, EPOCHS = 4, 128, 2, 1e-3, 8
# Not specified by the paper (defaults of the changed version)
BATCH, DROPOUT, WEIGHT_DECAY, CLIP = 4, 0.2, 1e-5, 1.0
SEASON = 48   # bins per day, for the seasonal-naive baseline


class Forecaster(nn.Module):
    def __init__(self, dropout, zero_init):
        super().__init__()
        self.lstm = nn.LSTM(len(COLS), HIDDEN, LAYERS, batch_first=True,
                            dropout=dropout if LAYERS > 1 else 0.0)
        self.out = nn.Linear(HIDDEN, len(COLS))   # linear, so peaks above train max are allowed
        if zero_init:                             # [U2] start from "next bin = last bin"
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


def windows(df):
    """Each sample is assigned to the split of its TARGET bin."""
    v = df[[f"{c}_norm" for c in COLS]].to_numpy("float32")
    raw = df[COLS].to_numpy(float)
    x = np.stack([v[i - LOOKBACK:i] for i in range(LOOKBACK, len(v))])
    return {"x": torch.from_numpy(x), "y_norm": v[LOOKBACK:],
            "raw_last": raw[LOOKBACK - 1:-1], "raw_next": raw[LOOKBACK:],
            "split": df["split"].to_numpy()[LOOKBACK:], "bin_index": np.arange(LOOKBACK, len(v)), "raw_all": raw}


def training_target(d, target):
    if target == "abs":                                   # previous behaviour: scaled next value
        return torch.from_numpy(d["y_norm"])
    ratio = np.maximum(d["raw_next"], 1.0) / np.maximum(d["raw_last"], 1.0)   # [U1]
    return torch.from_numpy(np.log(ratio).astype("float32"))


def predict(model, d, mask, target, lo, hi):
    model.eval()
    with torch.no_grad():
        out = model(d["x"][torch.from_numpy(mask)]).numpy()
    return inverse_scale(out, lo, hi) if target == "abs" else d["raw_last"][mask] * np.exp(out)


def score(actual, pred):
    out = {c: forecast_metrics(actual[:, i], pred[:, i]) for i, c in enumerate(COLS)}
    out["Total"] = forecast_metrics(actual.sum(1), pred.sum(1))
    return out


def train(d, y, seed, a):
    torch.manual_seed(seed)
    model = Forecaster(a.dropout, zero_init=(a.target == "logratio"))
    loss_fn = {"mse": nn.MSELoss(), "l1": nn.L1Loss(), "huber": nn.SmoothL1Loss()}[a.loss]
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=a.weight_decay)   # [U5] L2 term only
    x, split = d["x"], d["split"]
    idx = torch.from_numpy(np.flatnonzero(split == "train"))
    val = torch.from_numpy(split == "val")
    history = {"train_loss": [], "val_loss": []}
    best_loss, best_epoch, best_state = float("inf"), EPOCHS, None
    for epoch in range(EPOCHS):
        model.train()
        total, n = 0.0, 0
        for b in idx[torch.randperm(len(idx))].split(a.batch_size):
            opt.zero_grad()
            loss = loss_fn(model(x[b]), y[b])
            loss.backward()
            if a.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            total += loss.item() * len(b)
            n += len(b)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x[val]), y[val]).item()
        history["train_loss"].append(total / n)
        history["val_loss"].append(val_loss)
        if a.best_val and val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    if a.best_val and best_state is not None:
        model.load_state_dict(best_state)
    return model, (best_loss if a.best_val else history["val_loss"][-1]), best_epoch, history


def ridge_forecast(d, lo, hi, test):
    """[U7] ridge regression on the 4 lags; penalty chosen on the validation bins."""
    X = d["x"].numpy().astype(float).reshape(len(d["x"]), -1)
    X = np.c_[X, np.ones(len(X))]
    Y, tr, va = d["y_norm"].astype(float), d["split"] == "train", d["split"] == "val"
    best = None
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W = np.linalg.solve(X[tr].T @ X[tr] + alpha * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        pv = inverse_scale(X[va] @ W, lo, hi)
        m = forecast_metrics(d["raw_next"][va].sum(1), pv.sum(1))["MAPE"]
        if best is None or m < best[0]:
            best = (m, alpha, W)
    return inverse_scale(X[test] @ best[2], lo, hi), best[1]


def run(name, seeds, a):
    suffix = "" if name == "combined" else f"_{name}"
    df = pd.read_csv(DATA / f"series_30min{suffix}_v2.csv")
    meta = json.loads((DATA / "meta_v2.json").read_text())["train_min_max"][name]
    lo = np.array([meta[c]["min"] for c in COLS], float)
    hi = np.array([meta[c]["max"] for c in COLS], float)
    d = windows(df)
    y = training_target(d, a.target)
    test = d["split"] == "test"
    actual = d["raw_next"][test]
    times = pd.to_datetime(df["TIMESTAMP"].iloc[d["bin_index"][test]])

    scores, preds, val_losses, best_epochs, histories = [], [], [], [], []
    for seed in range(seeds):
        model, val_loss, best_epoch, history = train(d, y, seed, a)
        pred = predict(model, d, test, a.target, lo, hi)
        preds.append(pred)
        scores.append(score(actual, pred))
        val_losses.append(val_loss); best_epochs.append(best_epoch); histories.append(history)
        pd.DataFrame(np.c_[actual, pred], index=times.to_numpy(),
                     columns=[f"actual_{c}" for c in COLS] + [f"pred_{c}" for c in COLS]
                     ).to_csv(RESULTS / f"lstm_pred_{name}{a.suffix}_seed{seed}.csv")
        torch.save(model.state_dict(), RESULTS / f"lstm_{name}{a.suffix}_seed{seed}.pt")

    summary = {t: {m: {"mean": float(np.mean([s[t][m] for s in scores])),
                       "std": float(np.std([s[t][m] for s in scores], ddof=1 if len(scores) > 1 else 0))}
                   for m in ("MAPE", "NMSE", "NMAE")} for t in scores[0]}
    baselines = {"persistence": score(actual, d["raw_last"][test])}
    idx = d["bin_index"][test]
    if (idx >= SEASON).all():                                         # [U7] same bin yesterday
        baselines["seasonal_naive"] = score(actual, d["raw_all"][idx - SEASON])
    ridge_pred, alpha = ridge_forecast(d, lo, hi, test)
    baselines["ridge"] = score(actual, ridge_pred)
    baselines["ridge_alpha"] = alpha
    return {"test_bins": int(test.sum()),
            "test_range": [str(times.iloc[0]), str(times.iloc[-1])],
            "test_weekdays": times.dt.day_name().value_counts().to_dict(),      # [U8]
            "seeds": seeds,
            "config": {"lookback": LOOKBACK, "hidden": HIDDEN, "layers": LAYERS, "epochs": EPOCHS, "lr": LR,
                       "batch_size": a.batch_size, "loss": a.loss, "target": a.target, "dropout": a.dropout,
                       "weight_decay": a.weight_decay, "clip": a.clip, "best_val": a.best_val},
            "best_epoch": best_epochs, "val_loss": val_losses, "history": histories,
            "lstm": summary,
            "ensemble": score(actual, np.mean(preds, axis=0)),                 # [U6]
            "baselines": baselines}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--paper-faithful", action="store_true",
                    help="previous settings: absolute target, MSE, batch 16, no dropout/decay/clipping")
    ap.add_argument("--target", choices=("logratio", "abs"), default=None)
    ap.add_argument("--loss", choices=("mse", "l1", "huber"), default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--best-val", action="store_true", help="keep the best of the 8 epochs by validation loss")
    ap.add_argument("--suffix", default=None)
    a = ap.parse_args()
    base = ({"target": "abs", "loss": "mse", "batch_size": 16, "dropout": 0.0, "weight_decay": 0.0, "clip": 0.0}
            if a.paper_faithful else
            {"target": "logratio", "loss": "l1", "batch_size": BATCH, "dropout": DROPOUT,
             "weight_decay": WEIGHT_DECAY, "clip": CLIP})
    for k, v in base.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.suffix is None:
        a.suffix = "_paper" if a.paper_faithful else ""

    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {n: run(n, a.seeds, a) for n in ("combined", "code", "conv")}
    (RESULTS / f"lstm_metrics{a.suffix}.json").write_text(json.dumps(results, indent=2))
    for n, r in results.items():
        t, e, b = r["lstm"]["Total"], r["ensemble"]["Total"], r["baselines"]
        print(f"{n:9s} Total MAPE {t['MAPE']['mean']:.1f}% (sd {t['MAPE']['std']:.1f}), NMAE {t['NMAE']['mean']:.4f}, "
              f"NMSE {t['NMSE']['mean']:.4f} | ensemble MAPE {e['MAPE']:.1f}% NMAE {e['NMAE']:.4f}")
        line = f"{'':9s} baselines MAPE: persistence {b['persistence']['Total']['MAPE']:.1f}%"
        if "seasonal_naive" in b:
            line += f", seasonal-naive {b['seasonal_naive']['Total']['MAPE']:.1f}%"
        print(line + f", ridge {b['ridge']['Total']['MAPE']:.1f}% | test {r['test_bins']} bins, {r['test_weekdays']}")