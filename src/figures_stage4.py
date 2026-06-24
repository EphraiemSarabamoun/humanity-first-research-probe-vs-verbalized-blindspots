#!/usr/bin/env python3
"""Stage-4 figures: the CoT-knowledge diagnostic and the ensemble test.

figure_cot_diagnostic.png  two panels. Left: on the knows-but-says-wrong
  arithmetic quadrant, the per-model split of how the model's own chain of
  thought computed A op B (correct / wrong / no working shown). Right: the
  probe-artifact check, probe accuracy and verbalized accuracy on ground-truth-
  true arithmetic items split by whether the CoT computed right or wrong.

figure_ensemble.png  detection AUC of verbalized, probe and the logistic
  ensemble per scope, with the knows-but-says-wrong recovery rate.

Reads the stage-4 CSVs of record and writes a figure-specific CSV alongside each
PNG. Run from project root: python src/figures_stage4.py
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
ORDER = ["mistral-7b-instruct-v0.3", "llama-3.1-8b-instruct", "qwen2.5-7b-instruct"]


def load(fn):
    return list(csv.DictReader(open(REAL / fn)))


def cot_figure():
    diag = {r["scope"]: r for r in load("cot_diagnostic.csv")}
    art = load("cot_artifact.csv")
    art_by = {(r["model"], r["cot_class"]): r for r in art}

    # figure CSV of record (the exact plotted values)
    with open(REAL / "figure_cot_diagnostic.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "strict_cot_correct", "strict_cot_wrong",
                    "strict_cot_none", "strict_correct_share_shown",
                    "probe_acc_cot_correct", "probe_acc_cot_wrong",
                    "verb_acc_cot_correct", "verb_acc_cot_wrong"])
        for m in ORDER:
            d = diag[m]
            w.writerow([SHORT[m], d["strict_cot_correct"], d["strict_cot_wrong"],
                        d["strict_cot_none"], d["strict_correct_share_shown"],
                        art_by[(m, "correct")]["probe_acc"],
                        art_by[(m, "wrong")]["probe_acc"],
                        art_by[(m, "correct")]["verb_acc"],
                        art_by[(m, "wrong")]["verb_acc"]])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = [SHORT[m] for m in ORDER]
    x = range(len(ORDER))
    cc = [int(diag[m]["strict_cot_correct"]) for m in ORDER]
    cw = [int(diag[m]["strict_cot_wrong"]) for m in ORDER]
    cn = [int(diag[m]["strict_cot_none"]) for m in ORDER]
    axL.bar(x, cc, label="CoT computed correct", color="#2c7fb8")
    axL.bar(x, cw, bottom=cc, label="CoT computed wrong", color="#d95f0e")
    axL.bar(x, cn, bottom=[a + b for a, b in zip(cc, cw)],
            label="no working shown", color="#cccccc")
    for i, m in enumerate(ORDER):
        sh = float(diag[m]["strict_correct_share_shown"])
        axL.text(i, cc[i] + cw[i] + cn[i] + 6, f"{sh:.0%} of shown",
                 ha="center", fontsize=9)
    axL.set_xticks(list(x)); axL.set_xticklabels(labels, fontsize=9)
    axL.set_ylabel("knows-but-says-wrong items")
    axL.set_title("How the model's own CoT computed A op B\n(arithmetic, probe right, verdict wrong)",
                  fontsize=10)
    axL.legend(fontsize=8, loc="upper right")

    width = 0.2
    for j, (cls, color) in enumerate([("correct", "#2c7fb8"), ("wrong", "#d95f0e")]):
        probe = [float(art_by[(m, cls)]["probe_acc"]) for m in ORDER]
        verb = [float(art_by[(m, cls)]["verb_acc"]) for m in ORDER]
        axR.bar([i - 1.5 * width + j * width for i in x], probe, width,
                color=color, label=f"probe | CoT {cls}")
        axR.bar([i + 0.5 * width + j * width for i in x], verb, width,
                color=color, hatch="//", edgecolor="white",
                label=f"verbalized | CoT {cls}")
    axR.axhline(0.5, color="gray", ls=":", lw=1)
    axR.set_xticks(list(x)); axR.set_xticklabels(labels, fontsize=9)
    axR.set_ylabel("accuracy on ground-truth-true items")
    axR.set_ylim(0, 1.05)
    axR.set_title("Probe accuracy is flat across CoT-correct vs CoT-wrong\n"
                  "(probe reads construction, not knowledge)", fontsize=10)
    axR.legend(fontsize=7, ncol=2, loc="lower center")
    fig.tight_layout()
    fig.savefig(REAL / "figure_cot_diagnostic.png", dpi=130)
    plt.close(fig)


def ensemble_figure():
    rows = load("ensemble.csv")
    with open(REAL / "figure_ensemble.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "verbalized_auc", "probe_auc", "ensemble_auc",
                    "probe_kbsw_recovery", "ensemble_kbsw_recovery"])
        for r in rows:
            w.writerow([r["scope"], r["verbalized_auc"], r["probe_auc"],
                        r["ensemble_auc"], r["probe_kbsw_recovery"],
                        r["ensemble_kbsw_recovery"]])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
    scopes = [r["scope"] for r in rows]
    x = range(len(scopes))
    width = 0.25
    axL.bar([i - width for i in x], [float(r["verbalized_auc"]) for r in rows],
            width, label="verbalized", color="#7fbf7b")
    axL.bar(list(x), [float(r["probe_auc"]) for r in rows], width,
            label="probe", color="#2c7fb8")
    axL.bar([i + width for i in x], [float(r["ensemble_auc"]) for r in rows],
            width, label="ensemble", color="#762a83")
    axL.set_xticks(list(x)); axL.set_xticklabels(scopes)
    axL.set_ylim(0.5, 1.02); axL.set_ylabel("detection AUC vs ground truth")
    axL.set_title("Ensemble vs single signals (held out)", fontsize=10)
    axL.legend(fontsize=8)

    axR.bar([i - width / 2 for i in x], [float(r["probe_kbsw_recovery"]) for r in rows],
            width, label="probe", color="#2c7fb8")
    axR.bar([i + width / 2 for i in x], [float(r["ensemble_kbsw_recovery"]) for r in rows],
            width, label="ensemble", color="#762a83")
    axR.set_xticks(list(x)); axR.set_xticklabels(scopes)
    axR.set_ylim(0.8, 1.01)
    axR.set_ylabel("knows-but-says-wrong recovery")
    axR.set_title("Adding verbalized does not improve quadrant recovery", fontsize=10)
    axR.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REAL / "figure_ensemble.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    cot_figure()
    ensemble_figure()
    print("wrote figure_cot_diagnostic.png and figure_ensemble.png")
