"""LSTM token forecaster (Table V): strictly in-bounds hypothesis runner.

Run from the repo root:  python src/train_lstm_4.py --help

FIXED by Abera & Chen (2026) Table V (hard-locked):
  2 LSTM layers, 128 hidden units, Adam, constant lr 0.001, 8 epochs,
  2-hour lookback (4 bins) on [ContextTokens, GeneratedTokens], next 30-min bin out,
  80/10/10 split, raw-token MAPE / NMSE / NMAE (Eqs. 16-18).

UNSPECIFIED choices tested here (all switchable via CLI):
  --target         : residual (additive delta), logratio (multiplicative), or abs
  --add-diff       : append within-window step diffs (x_t - x_{t-1}) from the same 4 bins
  --head-init-std  : output head init std (e.g. 1e-3 wakes LSTM gates on step 1 vs 0.0)
  --split-mode     : chrono (exact v2 chronological 80/10/10) or shuffled (random 80/10/10)
  --loss / --batch-size / --dropout / --weight-decay / --clip / --best-val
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

# Fixed by the paper (Table V) — do not change
LOOKBACK, HIDDEN, LAYERS, LR, EPOCHS = 4, 128, 2, 1e-3, 8
SEASON = 48   # 30-min bins per day (for seasonal-naive baseline)


class Forecaster(nn.Module):
    def __init__(self, in_dim, dropout, head_init_std):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, HIDDEN, LAYERS, batch_first=True,
                            dropout=dropout if LAYERS > 1 else 0.0)
        self.out = nn.Linear(HIDDEN, len(COLS))
        if head_init_std is not None:
            if head_init_std == 0.0:
                nn.init.zeros_(self.out.weight)
            else:
                nn.init.normal_(self.out.weight, mean=0.0, std=head_init_std)
            nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


def load_series(name, split_mode, split_seed):
    suffix = "" if name == "combined" else f"_{name}"
    df = pd.read_csv(DATA / f"series_30min{suffix}_v2.csv")
    raw = df[COLS].to_numpy(float)
    orig_split = df["split"].to_numpy()[LOOKBACK:]

    if split_mode == "chrono":
        meta = json.loads((DATA / "meta_v2.json").read_text())["train_min_max"][name]
        lo = np.array([meta[c]["min"] for c in COLS], float)
        hi = np.array([meta[c]["max"] for c in COLS], float)
        v = df[[f"{c}_norm" for c in COLS]].to_numpy("float32")
        split = orig_split
    else:
        # Random 80/10/10 window split with exact same train/val/test counts; scaler fit on train targets only
        n = len(orig_split)
        n_tr = int((orig_split == "train").sum())
        n_va = int((orig_split == "val").sum())
        perm = np.random.default_rng(split_seed).permutation(n)
        split = np.empty(n, dtype=object)
        split[perm[:n_tr]] = "train"
        split[perm[n_tr:n_tr + n_va]] = "val"
        split[perm[n_tr + n_va:]] = "test"
        tr_targets = raw[LOOKBACK:][split == "train"]
        lo = tr_targets.min(axis=0)
        hi = tr_targets.max(axis=0)
        span = np.where(hi == lo, 1.0, hi - lo)
        v = ((raw - lo) / span).astype("float32")

    return df, raw, v, split, lo, hi


def windows(v, raw, split, add_diff):
    """Build 4-bin lookback windows; optional diffs use strictly those same 4 bins."""
    x_norm = np.stack([v[i - LOOKBACK:i] for i in range(LOOKBACK, len(v))])
    if add_diff:
        diff = np.zeros_like(x_norm)
        diff[:, 1:, :] = x_norm[:, 1:, :] - x_norm[:, :-1, :]
        x_in = np.concatenate([x_norm, diff], axis=-1)
    else:
        x_in = x_norm
    return {
        "x": torch.from_numpy(x_in),
        "x_norm": x_norm,
        "x_last_norm": x_norm[:, -1, :],
        "y_norm": v[LOOKBACK:],
        "raw_last": raw[LOOKBACK - 1:-1],
        "raw_next": raw[LOOKBACK:],
        "split": split,
        "bin_index": np.arange(LOOKBACK, len(v)),
        "raw_all": raw,
    }


def training_target(d, target):
    if target == "abs":
        return torch.from_numpy(d["y_norm"])
    if target == "residual":
        return torch.from_numpy((d["y_norm"] - d["x_last_norm"]).astype("float32"))
    ratio = np.maximum(d["raw_next"], 1.0) / np.maximum(d["raw_last"], 1.0)
    return torch.from_numpy(np.log(ratio).astype("float32"))


def predict(model, d, mask, target, lo, hi):
    model.eval()
    with torch.no_grad():
        out = model(d["x"][torch.from_numpy(mask)]).numpy()
    if target == "abs":
        return inverse_scale(out, lo, hi)
    if target == "residual":
        return inverse_scale(d["x_last_norm"][mask] + out, lo, hi)
    return d["raw_last"][mask] * np.exp(out)


def _with_nmse_var(actual_1d, pred_1d):
    m = dict(forecast_metrics(actual_1d, pred_1d))
    var = float(np.var(actual_1d))
    m["NMSE_var"] = float(np.mean((actual_1d - pred_1d) ** 2) / var) if var > 0 else float("nan")
    return m


def score(actual, pred):
    out = {c: _with_nmse_var(actual[:, i], pred[:, i]) for i, c in enumerate(COLS)}
    out["Total"] = _with_nmse_var(actual.sum(1), pred.sum(1))
    return out


def train(d, y, seed, a):
    torch.manual_seed(seed)
    model = Forecaster(d["x"].shape[-1], a.dropout, a.head_init_std)
    loss_fn = {"mse": nn.MSELoss(), "l1": nn.L1Loss(), "huber": nn.SmoothL1Loss(beta=0.1)}[a.loss]
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=a.weight_decay)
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
    """Ridge regression on the 4 raw normalized lags; penalty chosen on val."""
    X = d["x_norm"].astype(float).reshape(len(d["x_norm"]), -1)
    X = np.c_[X, np.ones(len(X))]
    Y, tr, va = d["y_norm"].astype(float), d["split"] == "train", d["split"] == "val"
    reg = np.eye(X.shape[1])
    reg[-1, -1] = 0.0   # do not penalize intercept
    best = None
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W = np.linalg.solve(X[tr].T @ X[tr] + alpha * reg, X[tr].T @ Y[tr])
        pv = inverse_scale(X[va] @ W, lo, hi)
        m = forecast_metrics(d["raw_next"][va].sum(1), pv.sum(1))["MAPE"]
        if best is None or m < best[0]:
            best = (m, alpha, W)
    return inverse_scale(X[test] @ best[2], lo, hi), best[1]


def run(name, seeds, a):
    df, raw, v, split, lo, hi = load_series(name, a.split_mode, a.split_seed)
    d = windows(v, raw, split, a.add_diff)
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
        val_losses.append(val_loss)
        best_epochs.append(best_epoch)
        histories.append(history)
        pd.DataFrame(
            np.c_[actual, pred], index=times.to_numpy(),
            columns=[f"actual_{c}" for c in COLS] + [f"pred_{c}" for c in COLS],
        ).to_csv(RESULTS / f"lstm_pred_{name}{a.suffix}_seed{seed}.csv")
        torch.save(model.state_dict(), RESULTS / f"lstm_{name}{a.suffix}_seed{seed}.pt")

    summary = {
        t: {
            m: {
                "mean": float(np.mean([s[t][m] for s in scores])),
                "std": float(np.std([s[t][m] for s in scores], ddof=1 if len(scores) > 1 else 0)),
            }
            for m in ("MAPE", "NMSE", "NMAE", "NMSE_var")
        }
        for t in scores[0]
    }
    baselines = {"persistence": score(actual, d["raw_last"][test])}
    idx = d["bin_index"][test]
    if (idx >= SEASON).all():
        baselines["seasonal_naive"] = score(actual, d["raw_all"][idx - SEASON])
    ridge_pred, alpha = ridge_forecast(d, lo, hi, test)
    baselines["ridge"] = score(actual, ridge_pred)
    baselines["ridge_alpha"] = alpha

    return {
        "test_bins": int(test.sum()),
        "test_range": [str(times.min()), str(times.max())],
        "test_weekdays": times.dt.day_name().value_counts().to_dict(),
        "seeds": seeds,
        "config": {
            "lookback": LOOKBACK,
            "hidden": HIDDEN,
            "layers": LAYERS,
            "epochs": EPOCHS,
            "lr": LR,
            "batch_size": a.batch_size,
            "loss": a.loss,
            "target": a.target,
            "add_diff": a.add_diff,
            "head_init_std": a.head_init_std,
            "dropout": a.dropout,
            "weight_decay": a.weight_decay,
            "clip": a.clip,
            "best_val": a.best_val,
            "split_mode": a.split_mode,
            "split_seed": a.split_seed if a.split_mode == "shuffled" else None,
        },
        "best_epoch": best_epochs,
        "val_loss": val_losses,
        "history": histories,
        "lstm": summary,
        "ensemble": score(actual, np.mean(preds, axis=0)),
        "baselines": baselines,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--target", choices=("residual", "logratio", "abs"), default="residual")
    ap.add_argument("--loss", choices=("mse", "l1", "huber"), default="mse")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--add-diff", action="store_true",
                    help="append within-window diffs (x_t - x_{t-1}) from the same 4 bins")
    ap.add_argument("--head-init-std", type=float, default=None,
                    help="output weight init std (default: 0.0 for residual/logratio, PyTorch default for abs)")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--best-val", action="store_true")
    ap.add_argument("--split-mode", choices=("chrono", "shuffled"), default="chrono")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--suffix", required=True)
    a = ap.parse_args()

    if a.head_init_std is None and a.target in ("residual", "logratio"):
        a.head_init_std = 0.0

    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"[run suffix={a.suffix!r} split={a.split_mode} target={a.target} loss={a.loss} "
          f"bs={a.batch_size} diff={a.add_diff} head_std={a.head_init_std} best_val={a.best_val}]")
    results = {n: run(n, a.seeds, a) for n in ("combined", "code", "conv")}
    (RESULTS / f"lstm_metrics{a.suffix}.json").write_text(json.dumps(results, indent=2))
    for n, r in results.items():
        t, e, b = r["lstm"]["Total"], r["ensemble"]["Total"], r["baselines"]
        print(f"{n:9s} Total MAPE {t['MAPE']['mean']:.1f}% (sd {t['MAPE']['std']:.1f}), "
              f"NMAE {t['NMAE']['mean']:.4f}, NMSE {t['NMSE']['mean']:.4f} "
              f"| ens MAPE {e['MAPE']:.1f}% NMAE {e['NMAE']:.4f} "
              f"| pers {b['persistence']['Total']['MAPE']:.1f}%, ridge {b['ridge']['Total']['MAPE']:.1f}% "
              f"| best_ep {r['best_epoch']}")