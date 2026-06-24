#!/usr/bin/env python3
"""Stage-4 range-restriction diagnostic (ISSUE 2).

The near-zero cell-level Pearson between probe and verbalized AUC is partly an
artifact of the probe column being saturated near 1.0 (tiny variance deflates
Pearson). This script reports, per scope, the standard deviation of each AUC
column, the Pearson and Spearman coefficients, and the Pearson recomputed on a
logit scale that undoes the ceiling compression, so the reconciliation of the
weak Pearson with the moderate significant Spearman is itself a data file.

Deterministic. Source: cell_metrics.csv. Writes range_restriction.csv.
Run from project root: python src/range_restriction.py
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"


def logit(a):
    a = np.clip(np.asarray(a, float), 1e-3, 1 - 1e-3)
    return np.log(a / (1 - a))


def main():
    cells = list(csv.DictReader(open(REAL / "cell_metrics.csv")))
    scopes = [
        ("all_cells", cells),
        ("nonflagged", [r for r in cells if r["flagged"] == "0"]),
        ("probe_off_ceiling", [r for r in cells if float(r["probe_lofo_auc"]) < 0.98]),
    ]
    with open(REAL / "range_restriction.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "n_cells", "sd_probe_lofo", "sd_verbalized",
                    "n_probe_ge_0p99", "pearson_r", "spearman_r", "spearman_p",
                    "logit_pearson_r"])
        for name, rows in scopes:
            x = np.array([float(r["probe_lofo_auc"]) for r in rows])
            y = np.array([float(r["verbalized_auc"]) for r in rows])
            pr = stats.pearsonr(x, y)[0]
            sp = stats.spearmanr(x, y)
            lp = stats.pearsonr(logit(x), logit(y))[0]
            w.writerow([name, len(rows),
                        f"{x.std(ddof=1):.4f}", f"{y.std(ddof=1):.4f}",
                        int((x >= 0.99).sum()),
                        f"{pr:.4f}", f"{sp[0]:.4f}", f"{sp[1]:.6f}",
                        f"{lp:.4f}"])
            print(f"{name:18} n={len(rows):2} SD_probe={x.std(ddof=1):.4f} "
                  f"SD_verb={y.std(ddof=1):.4f} probe>=.99={int((x>=0.99).sum()):2} "
                  f"Pearson={pr:.4f} Spearman={sp[0]:.4f}(p={sp[1]:.4f}) "
                  f"logitPearson={lp:.4f}")


if __name__ == "__main__":
    main()
