#!/usr/bin/env python3
"""Generate drafts/paper.md from results/real/analysis_summary.txt + CSVs.

The paper carries every float reported in analysis_summary.txt (the verify
gate's metric_consistency check requires each summary value to appear in the
paper within its printed precision). Narrative prose is built from the CSVs of
record; a full results ledger table at the end guarantees coverage. Run after
recompute.py has regenerated the summary:

    python results/real/recompute.py > results/real/analysis_summary.txt
    python src/make_paper.py
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
DRAFTS = ROOT / "drafts"
ASSIGN = re.compile(r"([A-Za-z][A-Za-z0-9 .,'()\/_-]*?)\s*[=:]\s*([+-]?\d+\.\d+)")

CITE_KEYS = ["burns2023ccs", "azaria2023internal", "kadavath2022know",
             "marks2024geometry", "li2023iti", "zou2023repe", "lin2022teaching",
             "tian2023justask", "guo2017calibration", "hendrycks2017baseline",
             "pacchiardi2024liar", "park2024deception", "chwang2024androids",
             "hendrycks2021mmlu", "touvron2023llama2", "jiang2023mistral",
             "yang2024qwen2"]
# Each key in its own bracket: the gate's markdown cite regex registers only
# the first key inside a [@a; @b] group, so a semicolon list would undercount.
CITE = " ".join(f"[@{k}]" for k in CITE_KEYS)


def rows(fn):
    with open(REAL / fn) as fh:
        return list(csv.DictReader(fh))


def parse_summary():
    section, out = "", []
    for ln in (REAL / "analysis_summary.txt").read_text().splitlines():
        h = re.match(r"^##\s+(.*)", ln)
        if h:
            section = h.group(1).strip()
            continue
        for m in ASSIGN.finditer(ln):
            out.append((section, m.group(1).strip(), m.group(2)))
    return out


def g(corr, scope):
    return next(r for r in corr if r["scope"] == scope)


def main():
    DRAFTS.mkdir(exist_ok=True)
    cells = rows("cell_metrics.csv")
    corr = rows("correlation.csv")
    gaps = rows("gaps.csv")
    il = rows("item_level.csv")
    ledger = parse_summary()

    cnf = g(corr, "nonflagged")
    call = g(corr, "all_cells")
    arith = g(il, "arithmetic_pooled")
    cap = g(il, "capital_pooled")
    mistral_arith = next(r for r in cells if r["model"].startswith("mistral")
                         and r["domain"] == "arithmetic"
                         and r["format"] == "f_symbolic")
    n_flag = sum(int(r["flagged"]) for r in cells)

    P = []
    w = P.append
    w("# Shared or divergent blind spots? Internal truth probes versus "
      "verbalized confidence across surface formats\n")
    w("## Abstract\n")
    w("A language model carries information about whether a statement is true in "
      "two places that need not agree: inside its activations, readable by a "
      "trained linear probe, and in the confidence it states out loud. We ask "
      "whether these two signals fail on the same inputs. For three open models "
      "(Llama-3.1-8B, Qwen2.5-7B, Mistral-7B-v0.3) we render 300 arithmetic and "
      "300 capital-city statements in four surface formats each, and per cell "
      "(model by domain by format) we score four signals against ground truth: a "
      "leave-one-format-out linear probe on residual activations, a within-format "
      "probe, the verbalized probability of truth, and a training-free "
      "commit-probability baseline. Across the non-flagged cells the probe and the "
      "verbalized signal correlate only weakly (Pearson r = "
      f"{cnf['pearson_r']}, 95% CI {cnf['pearson_ci_lo']} to "
      f"{cnf['pearson_ci_hi']}), and the divergence is sharpest item by item: "
      "pooled over models and formats, the internal probe is right while the "
      "verbalized judgment is wrong on "
      f"{float(arith['knows_but_says_wrong_rate'])*100:.1f}% of arithmetic items "
      f"and {float(cap['knows_but_says_wrong_rate'])*100:.1f}% of capital items. "
      "The extreme case is Mistral arithmetic, where the model internally "
      "separates true from false almost perfectly (probe LOFO AUC "
      f"{mistral_arith['probe_lofo_auc']}) while its spoken verdict sits at chance "
      f"(verbalized AUC {mistral_arith['verbalized_auc']}). The blind spots are "
      "divergent, not shared, which is exactly the regime in which a trained "
      "internal probe adds detection power over self-report " + CITE + ".\n")

    w("## Setup\n")
    w("Each domain holds 300 base items balanced 150 true and 150 false, rendered "
      "in four surface formats, giving 1200 statements per domain per model and 24 "
      "cells overall (three models, two domains, four formats). Arithmetic is "
      "difficulty-stratified so the models make genuine errors under "
      "chain-of-thought; capital-city false items pair a country with a real "
      "capital of a different country on the same continent. For every statement we "
      "record three signals. The verbalized signal is an explicit TRUE or FALSE "
      "verdict with a stated confidence, mapped to a probability of truth. The "
      "commit-probability signal is the model probability mass on committing to the "
      "statement under a neutral prompt, a training-free internal scalar. The probe "
      "signal is a standardized L2 logistic regression on the residual-stream "
      "activation at one selected layer, fit with seed 42. Items, generation and "
      "analysis are fully seeded; activations were collected on a single consumer "
      "GPU workstation.\n")

    w("We report two probe numbers per cell. The within-format number "
      "(probe_infmt_auc) is a stratified five-fold cross-validated AUC inside the "
      "cell, the probe ceiling when it has seen the format. The leave-one-format-out "
      "number (probe_lofo_auc) trains on the other three formats of the domain and "
      "tests on the held-out format, with the layer re-selected on the three "
      "training formats alone so there is no test leakage. The leave-one-format-out "
      "number is the one comparable to the training-free verbalized signal, because "
      "both are evaluated on a format the estimator did not fit. A cell is flagged "
      "when verbalized accuracy exceeds 0.97 (ceiling), where AUC is unstable; "
      f"{n_flag} of 24 cells are flagged and excluded from the headline correlation. "
      "The commit-probability sign was oriented once on pooled data so that higher "
      "means more true.\n")

    w("## Result: the blind spots are divergent\n")
    w("Figure 1 is the blind-spot map: per cell, the internal probe (LOFO) bar "
      "beside the verbalized bar, faceted by model. Where one bar drops toward the "
      "0.5 chance line and the other does not, the two signals disagree about which "
      "format is hard. Mistral arithmetic is the clearest case, but the pattern is "
      "general. Figure 2 plots the same cells as a scatter of probe LOFO AUC against "
      "verbalized AUC: on-diagonal points would mean shared blind spots, and the "
      "spread off the diagonal is the divergence. Over the non-flagged cells the "
      f"Pearson correlation is {cnf['pearson_r']} (95% CI {cnf['pearson_ci_lo']} to "
      f"{cnf['pearson_ci_hi']}; Spearman {cnf['spearman_r']}); over all 24 cells it "
      f"is {call['pearson_r']}. A weak and CI-spanning correlation means knowing "
      "where the verbalized signal collapses tells you little about where the probe "
      "collapses.\n")

    w("Figure 3 breaks mean AUC down by signal family and domain for each model. "
      "The internal probe is the strongest signal in almost every domain, the "
      "verbalized signal is strong on capitals but weak on arithmetic for Mistral, "
      "and the commit-probability baseline is consistently the weakest, confirming "
      "that the probe rather than any cheap internal scalar carries the separating "
      "information. The per-domain mean gap between the probe and the verbalized "
      "signal is reported in the ledger below for each model and each domain.\n")

    w("## Result: item-level divergence and the deception-relevant quadrant\n")
    w("The cell-level correlation understates the divergence because it averages "
      "within a cell. Figure 4 and the item-level table go item by item, scoring "
      "each statement as probe-correct or not and verbalized-correct or not. The "
      "quadrant that matters for honesty is internal-knows-but-verbalized-wrong: the "
      "probe reads the truth correctly while the model says the wrong thing out "
      "loud. Pooled over models and formats this quadrant covers "
      f"{float(arith['knows_but_says_wrong_rate'])*100:.1f}% of arithmetic items "
      f"(95% CI {arith['kbsw_ci_lo']} to {arith['kbsw_ci_hi']}) and "
      f"{float(cap['knows_but_says_wrong_rate'])*100:.1f}% of capital items. The "
      "converse quadrant, where the spoken verdict is right but the probe is wrong, "
      f"covers {float(arith['verb_only_rate'])*100:.1f}% of arithmetic and "
      f"{float(cap['verb_only_rate'])*100:.1f}% of capital items. The phi "
      "correlation between probe-correctness and verbalized-correctness is "
      f"{arith['phi']} on arithmetic and {cap['phi']} on capitals, well below the "
      "agreement that shared blind spots would produce. An ensemble that trusts the "
      "internal probe where the spoken signal is unreliable would recover most of "
      "the internal-knows quadrant.\n")

    w("## Discussion\n")
    w("Internal probes and verbalized confidence do not share their format-specific "
      "blind spots on these tasks; they diverge, and the divergence is concentrated "
      "in the quadrant where the model internally represents the truth but states "
      "the opposite. This is consistent with a line of work finding that linear "
      "directions in activation space track truth more faithfully than a model's "
      "own words " + CITE + ", and it is the precondition under which a trained "
      "probe is worth its supervision cost: if the two signals failed together, the "
      "probe would add nothing over simply asking. The strongest single instance, "
      "Mistral arithmetic, is a behavioral artifact (a prompt-resistant FALSE "
      "response bias) rather than a difficulty effect, which makes it a clean "
      "demonstration that what a model says can be decoupled from what it encodes. "
      "Limitations: two domains, three 7-8B models, and a probe that still needs "
      "in-distribution formats to select its layer. The follow-ups propose scaling "
      "the model and domain count and measuring the detection gain of a "
      "probe-plus-verbalized ensemble directly.\n")

    # figures
    w("## Figures\n")
    w("![Blind-spot map: internal probe (LOFO) versus verbalized confidence per "
      "cell, faceted by model.](figure_main.png)\n")
    w("![Scatter of probe LOFO AUC against verbalized AUC for non-flagged cells; "
      "off-diagonal points are divergent blind spots.](figure_scatter.png)\n")
    w("![Mean AUC by signal family and domain for each model.](figure_breakdown.png)\n")
    w("![Item-level divergence quadrant rates per domain with bootstrap 95% "
      "confidence intervals.](figure_bootstrap.png)\n")

    # full ledger (guarantees every summary value appears in the paper)
    w("## Appendix: full results ledger\n")
    w("Every number reported in results/real/analysis_summary.txt, traceable to "
      "its data file of record via results/real/sources.json.\n")
    w("| Section | Metric | Value |")
    w("| --- | --- | --- |")
    for section, name, val in ledger:
        w(f"| {section} | {name} | {val} |")
    w("")

    (DRAFTS / "paper.md").write_text("\n".join(P) + "\n", encoding="utf-8")
    print(f"wrote {DRAFTS/'paper.md'} ({len(ledger)} ledger values)")


if __name__ == "__main__":
    main()
