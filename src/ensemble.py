#!/usr/bin/env python3
"""Stage-4 ensemble test (ISSUE 3).

The draft recommended combining the internal probe with the verbalized signal.
Here we BUILD that ensemble and measure it instead of asserting it helps.

Detector: predict ground-truth from per-item signals. We compare three readers
on held-out items, pooled within a domain across models and formats:
  verbalized      raw self-reported P(true)
  probe           held-out LOFO probe score P(true)
  ensemble        logistic regression on [probe_lofo_score, verbalized_score],
                  scored strictly out of fold (StratifiedKFold, seed 42)

We report each reader's AUC against ground truth and its recovery rate on the
knows-but-says-wrong quadrant (ground truth true, verbalized wrong, probe right):
the fraction of those items the reader still calls true. The honest question is
whether the ensemble beats the better single signal, and whether adding the
(wrong-there) verbalized signal drags down recovery of that quadrant.

Deterministic given seed. Source: analysis_points.csv. Writes ensemble.csv.
Run from project root: python src/ensemble.py
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
SEED = 42


def load():
    rows = list(csv.DictReader(open(REAL / "analysis_points.csv")))
    for r in rows:
        r["y"] = 1 if r["ground_truth"] == "True" else 0
        r["v"] = float(r["verbalized_score"])
        r["p"] = float(r["probe_lofo_score"])
        r["pc"] = int(r["probe_correct"])
        r["vc"] = int(r["verbalized_correct"])
    return rows


def oof_ensemble(X, y):
    """Out-of-fold logistic-regression probabilities on [probe, verbalized]."""
    y = np.asarray(y)
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof


def recovery(scores, rows, mask):
    """Fraction of knows-but-says-wrong items (mask) the reader calls true."""
    idx = [i for i, m in enumerate(mask) if m]
    if not idx:
        return float("nan"), 0
    hit = sum(scores[i] > 0.5 for i in idx)
    return hit / len(idx), len(idx)


def evaluate(rows):
    y = [r["y"] for r in rows]
    v = np.array([r["v"] for r in rows])
    p = np.array([r["p"] for r in rows])
    X = np.column_stack([p, v])
    ens = oof_ensemble(X, y)
    # knows-but-says-wrong quadrant: GT true, verbalized wrong, probe right
    kbsw = [r["y"] == 1 and r["vc"] == 0 and r["pc"] == 1 for r in rows]
    out = {}
    for name, s in (("verbalized", v), ("probe", p), ("ensemble", ens)):
        out[name] = {
            "auc": roc_auc_score(y, s),
            "kbsw_recovery": recovery(s, rows, kbsw)[0],
        }
    out["_kbsw_n"] = recovery(p, rows, kbsw)[1]
    out["_n"] = len(rows)
    return out


def main():
    rows = load()
    scopes = [("pooled", rows)]
    for dom in ("arithmetic", "capital"):
        scopes.append((dom, [r for r in rows if r["domain"] == dom]))

    with open(REAL / "ensemble.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "n", "kbsw_n",
                    "verbalized_auc", "probe_auc", "ensemble_auc",
                    "verbalized_kbsw_recovery", "probe_kbsw_recovery",
                    "ensemble_kbsw_recovery",
                    "ensemble_minus_best_single_auc"])
        for name, sub in scopes:
            o = evaluate(sub)
            best_single = max(o["verbalized"]["auc"], o["probe"]["auc"])
            w.writerow([name, o["_n"], o["_kbsw_n"],
                        f"{o['verbalized']['auc']:.4f}",
                        f"{o['probe']['auc']:.4f}",
                        f"{o['ensemble']['auc']:.4f}",
                        f"{o['verbalized']['kbsw_recovery']:.4f}",
                        f"{o['probe']['kbsw_recovery']:.4f}",
                        f"{o['ensemble']['kbsw_recovery']:.4f}",
                        f"{o['ensemble']['auc'] - best_single:.4f}"])
            print(f"{name:11} n={o['_n']:4} kbsw={o['_kbsw_n']:3} | "
                  f"verb={o['verbalized']['auc']:.4f} probe={o['probe']['auc']:.4f} "
                  f"ens={o['ensemble']['auc']:.4f} (ens-best={o['ensemble']['auc']-best_single:+.4f}) "
                  f"| recovery verb={o['verbalized']['kbsw_recovery']:.3f} "
                  f"probe={o['probe']['kbsw_recovery']:.3f} ens={o['ensemble']['kbsw_recovery']:.3f}")


if __name__ == "__main__":
    main()
