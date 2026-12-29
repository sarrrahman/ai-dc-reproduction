"""Verify the v2 request sample, write the split files, S5 cap check, daily class mix, baselines.

Run after preprocess_3.py:  python src/make_split.py
"""
import json

import numpy as np
import pandas as pd

from preprocess_3 import (CLASSES, COLS, CONTEXT_EDGES, GENERATED_EDGES, OUT, PAPER_TEST_MIX,
                          RAW, ROOT, SPLITS)

WINDOW = 4096   # Llama-2 context window (Setup Mapping S5)
TABLES = ROOT / "results" / "tables"


def label(ctx, gen):
    """Table VIII; if the two lengths disagree, the higher class wins."""
    return np.maximum(np.digitize(ctx, CONTEXT_EDGES), np.digitize(gen, GENERATED_EDGES))


def mix_row(counts, **keys):
    n = int(counts.sum())
    pct = 100 * counts / n
    return {**keys, "rows": n,
            **{c: int(counts[i]) for i, c in enumerate(CLASSES)},
            **{f"{c}_pct": round(float(pct[i]), 2) for i, c in enumerate(CLASSES)},
            "max_gap_vs_paper": round(max(abs(pct[i] - PAPER_TEST_MIX[c])
                                          for i, c in enumerate(CLASSES)), 2)}


def check_and_save(req):
    assert req[["TIMESTAMP", *COLS, "trace", "split", "split_stratified"]].notna().all().all()
    mismatch = int((np.array(CLASSES)[label(req.ContextTokens, req.GeneratedTokens)]
                    != req.size_class).sum())
    assert mismatch == 0, f"{mismatch} labels do not match Table VIII"
    req["row_id"] = np.arange(len(req))
    ids = {}
    for s in SPLITS:
        part = req[req.split_stratified == s]
        part.to_csv(OUT / f"classifier_{s}.csv.gz", index=False)
        ids[s] = set(part.row_id)
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    assert sum(map(len, ids.values())) == len(req)
    return {"rows": len(req), "label_mismatches": mismatch,
            "split_rows": {s: len(v) for s, v in ids.items()},
            "identical_timestamp_and_token_rows": int(req.duplicated(["TIMESTAMP", "trace", *COLS]).sum())}


def cap_table(req):
    """Capping the input at 4,096 cannot change a label (both sides are Long); dropping can."""
    variants = {"uncapped": req,
                "dropped_context_gt_4096": req[req.ContextTokens <= WINDOW],
                "dropped_prompt_plus_output_gt_4096": req[req.ContextTokens + req.GeneratedTokens <= WINDOW],
                "clamped_at_4096": req.assign(ContextTokens=req.ContextTokens.clip(upper=WINDOW))}
    rows = []
    for name, d in variants.items():
        lab = label(d.ContextTokens, d.GeneratedTokens)
        for mode, col in (("stratified", "split_stratified"), ("chrono", "split")):
            for trace in ("combined", "code", "conv"):
                for subset in ("overall", *SPLITS):
                    m = np.ones(len(d), bool)
                    if trace != "combined":
                        m &= (d.trace == trace).to_numpy()
                    if subset != "overall":
                        m &= (d[col] == subset).to_numpy()
                    rows.append(mix_row(np.bincount(lab[m], minlength=3), variant=name, split_mode=mode,
                                        trace=trace, subset=subset,
                                        removed_pct=round(100 * (1 - len(d) / len(req)), 2)))
    pd.DataFrame(rows).to_csv(TABLES / "class_mix.csv", index=False)


def daily_table():
    """Every request of all 7 days per trace (not the sample)."""
    rows = []
    for trace in ("code", "conv"):
        days = {}
        path = RAW / f"AzureLLMInferenceTrace_{trace}_1week.csv"
        for ch in pd.read_csv(path, chunksize=1_000_000):
            lab = label(ch.ContextTokens, ch.GeneratedTokens)
            day = ch.TIMESTAMP.str[:10].to_numpy()
            for d in np.unique(day):
                days[d] = days.get(d, 0) + np.bincount(lab[day == d], minlength=3)
        rows += [mix_row(c, trace=trace, day=d) for d, c in sorted(days.items())]
        rows.append(mix_row(sum(days.values()), trace=trace, day="all_7_days"))
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "class_mix_daily.csv", index=False)
    return out


def fit_logreg(x, y, steps=50):
    """Multinomial logistic regression by Newton's method, L2 weight 1 on slopes only.

    Same objective as scikit-learn's default (C=1), written in NumPy so no extra DLLs are needed.
    """
    mean, std = x.mean(), x.std()
    a = np.column_stack([(x - mean) / std, np.ones(len(x))])   # slope, intercept
    onehot = np.eye(3)[y]
    penalty = np.diag([1.0, 0.0] * 3)

    def loss(w):
        z = a @ w.reshape(3, 2).T
        return (np.logaddexp.reduce(z, axis=1) - (z * onehot).sum(1)).sum() + 0.5 * w @ penalty @ w

    w = np.zeros(6)
    for _ in range(steps):
        z = a @ w.reshape(3, 2).T
        p = np.exp(z - np.logaddexp.reduce(z, axis=1, keepdims=True))
        grad = ((p - onehot).T @ a).ravel() + penalty @ w
        hess = penalty + np.block([[(a * (p[:, i] * ((i == j) - p[:, j]))[:, None]).T @ a
                                    for j in range(3)] for i in range(3)])
        step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        size = 1.0
        while loss(w - size * step) > loss(w) and size > 1e-6:
            size /= 2
        w = w - size * step
        if np.abs(size * step).max() < 1e-8:
            break
    return lambda new: (np.column_stack([(new - mean) / std, np.ones(len(new))]) @ w.reshape(3, 2).T).argmax(1)


def evaluate(true, pred):
    cm = np.bincount(3 * true + pred, minlength=9).reshape(3, 3)
    hit = np.diag(cm)
    recall = 100 * hit / np.maximum(cm.sum(1), 1)
    precision = 100 * hit / np.maximum(cm.sum(0), 1)
    return {"accuracy": round(float(100 * hit.sum() / cm.sum()), 2),
            "recall": dict(zip(CLASSES, recall.round(1).tolist())),
            "precision": dict(zip(CLASSES, precision.round(1).tolist())),
            "confusion_true_by_pred": cm.tolist()}


def baselines(req):
    y = label(req.ContextTokens, req.GeneratedTokens)
    tr, te = (req.split_stratified == "train").to_numpy(), (req.split_stratified == "test").to_numpy()
    x = np.log1p(req.ContextTokens.to_numpy(float))
    logreg = fit_logreg(x[tr], y[tr])
    preds = {"majority": np.full(te.sum(), np.bincount(y[tr]).argmax()),
             "context_threshold": np.digitize(req.ContextTokens[te], CONTEXT_EDGES),
             "logistic_regression": logreg(x[te])}
    return {name: evaluate(y[te], p) for name, p in preds.items()}


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    req = pd.read_csv(OUT / "requests_sample_v2.csv.gz")
    report = check_and_save(req)
    report["context_gt_4096"] = int((req.ContextTokens > WINDOW).sum())
    report["prompt_plus_output_gt_4096"] = int((req.ContextTokens + req.GeneratedTokens > WINDOW).sum())
    cap_table(req)
    daily = daily_table()
    report["baselines_test"] = baselines(req)
    (TABLES / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(daily.to_string(index=False))


if __name__ == "__main__":
    main()
