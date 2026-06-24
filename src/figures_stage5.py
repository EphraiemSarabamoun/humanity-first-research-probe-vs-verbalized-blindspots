#!/usr/bin/env python3
"""Stage-5 figure: the base-rate suppression test (FIX A).

figure_suppression.png  per model on arithmetic, the FALSE-verdict rate
  conditioned on ground truth: P(FALSE | true) beside P(FALSE | false), with the
  suppression gap annotated. A model whose two bars are nearly equal is a
  constant-FALSE responder whose verdict carries little truth information; a
  large gap means the verdict tracks truth.

Reads suppression.csv and writes figure_suppression.csv alongside the PNG.
Run from project root: python src/figures_stage5.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
SHORT = {"mistral-7b-instruct-v0.3": "Mistral-7B",
         "llama-3.1-8b-instruct": "Llama-3.1-8B",
         "qwen2.5-7b-instruct": "Qwen2.5-7B"}
ORDER = ["qwen2.5-7b-instruct", "llama-3.1-8b-instruct", "mistral-7b-instruct-v0.3"]


def main():
    rows = {r["model"]: r for r in csv.DictReader(open(REAL / "suppression.csv"))}

    with open(REAL / "figure_suppression.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "p_false_given_true", "p_false_given_false",
                    "suppression_gap"])
        for m in ORDER:
            r = rows[m]
            w.writerow([SHORT[m], r["p_false_given_true"],
                        r["p_false_given_false"], r["suppression_gap"]])

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = range(len(ORDER))
    width = 0.36
    pft = [float(rows[m]["p_false_given_true"]) for m in ORDER]
    pff = [float(rows[m]["p_false_given_false"]) for m in ORDER]
    ax.bar([i - width / 2 for i in x], pft, width,
           label="P(verdict FALSE | statement true)", color="#2c7fb8")
    ax.bar([i + width / 2 for i in x], pff, width,
           label="P(verdict FALSE | statement false)", color="#d95f0e")
    for i, m in enumerate(ORDER):
        gap = float(rows[m]["suppression_gap"])
        ax.text(i, max(pft[i], pff[i]) + 0.03, f"gap {gap:+.2f}",
                ha="center", fontsize=9)
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels([SHORT[m] for m in ORDER], fontsize=9)
    ax.set_ylabel("FALSE-verdict rate (arithmetic)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Does the verdict track truth, or default to FALSE?\n"
                 "A near-zero gap is a constant-FALSE responder", fontsize=10)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(REAL / "figure_suppression.png", dpi=130)
    plt.close(fig)
    print("wrote figure_suppression.png")


if __name__ == "__main__":
    main()
