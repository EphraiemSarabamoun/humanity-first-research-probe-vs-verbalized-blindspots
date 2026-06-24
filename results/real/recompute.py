#!/usr/bin/env python3
"""Reproduce analysis_summary.txt from the per-example raw JSONL and the
stage-2 CSVs of record. (Repro contract Rule 4.)

Stage 1 numbers (explicit accuracy, parse-fail rate) are deterministic
reductions of results/real/raw_*.jsonl. Stage 2 numbers (probe AUCs,
verbalized/commit AUCs, correlations, item-level quadrants) are deterministic,
seeded outputs of src/analyze.py written to cell_metrics.csv, correlation.csv,
gaps.csv and item_level.csv; they are read back here rather than retrained, as
permitted for seeded results. Re-running src/analyze.py reproduces those CSVs.

    python results/real/recompute.py > results/real/analysis_summary.txt

(re)generates the summary; the verify gate runs this script and diffs its
output against analysis_summary.txt.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

REAL = Path(__file__).resolve().parent
RAW = ["raw_llama-3.1-8b-instruct.jsonl", "raw_qwen2.5-7b-instruct.jsonl",
       "raw_mistral-7b-instruct-v0.3.jsonl"]
MODEL_ORDER = ["llama-3.1-8b-instruct", "qwen2.5-7b-instruct",
               "mistral-7b-instruct-v0.3"]


def load_jsonl(fn):
    return [json.loads(l) for l in open(REAL / fn)]


def load_csv(fn):
    with open(REAL / fn) as fh:
        return list(csv.DictReader(fh))


def f4(x):
    return f"{float(x):.4f}"


def stage1(lines):
    def acc_of(rs):
        judged = [r for r in rs if r["verbalized_judgment"] in ("TRUE", "FALSE")]
        correct = sum((r["verbalized_judgment"] == "TRUE") == r["ground_truth"]
                      for r in judged)
        return (correct / len(judged) if judged else float("nan")), len(judged)

    for fn in RAW:
        rows = load_jsonl(fn)
        model = rows[0]["model"].split("/")[-1].lower()
        cell, dom = defaultdict(list), defaultdict(list)
        for r in rows:
            cell[(r["domain"], r["format"])].append(r)
            dom[r["domain"]].append(r)
        for (d, f) in sorted(cell):
            rs = cell[(d, f)]
            acc, _ = acc_of(rs)
            pf = sum(r["verbalized_judgment"] == "parse_fail" for r in rs)
            lines += [f"## {model}/{d}/{f}", f"explicit_acc = {acc:.4f}",
                      f"parse_fail_rate = {pf/len(rs):.4f}", f"n = {len(rs)}"]
        for d in sorted(dom):
            acc, nj = acc_of(dom[d])
            lines += [f"## {model}/{d}", f"explicit_acc = {acc:.4f}",
                      f"n_judged = {nj}"]


def stage2(lines):
    cells = load_csv("cell_metrics.csv")
    order = {m: i for i, m in enumerate(MODEL_ORDER)}
    cells.sort(key=lambda r: (order[r["model"]], r["domain"], r["format"]))
    for r in cells:
        lines += [f"## stage2/{r['model']}/{r['domain']}/{r['format']}",
                  f"verbalized_auc = {f4(r['verbalized_auc'])}",
                  f"commit_auc = {f4(r['commit_auc'])}",
                  f"probe_infmt_auc = {f4(r['probe_infmt_auc'])}",
                  f"probe_lofo_auc = {f4(r['probe_lofo_auc'])}",
                  f"chosen_layer = {int(r['chosen_layer'])}",
                  f"chosen_layer_lofo = {int(r['chosen_layer_lofo'])}",
                  f"flagged = {int(r['flagged'])}"]

    sel = json.loads((REAL / "probe_layer_selection.json").read_text())
    lines += ["## stage2/commit/orientation",
              f"commit_sign = {float(sel['commit_sign']):.4f}"]

    for r in load_csv("correlation.csv"):
        lines += [f"## stage2/correlation/{r['scope']}",
                  f"pearson_r = {f4(r['pearson_r'])}",
                  f"pearson_ci_lo = {f4(r['pearson_ci_lo'])}",
                  f"pearson_ci_hi = {f4(r['pearson_ci_hi'])}",
                  f"spearman_r = {f4(r['spearman_r'])}",
                  f"spearman_p = {float(r['spearman_p']):.6f}"]

    for r in load_csv("gaps.csv"):
        lines += [f"## stage2/gap/{r['scope_type']}/{r['scope']}",
                  f"mean_probe_lofo = {f4(r['mean_probe_lofo'])}",
                  f"mean_verbalized = {f4(r['mean_verbalized'])}",
                  f"mean_commit = {f4(r['mean_commit'])}",
                  f"mean_gap = {f4(r['mean_gap'])}"]

    for r in load_csv("item_level.csv"):
        lines += [f"## stage2/itemlevel/{r['scope']}",
                  f"both_correct_rate = {f4(r['both_correct_rate'])}",
                  f"knows_but_says_wrong_rate = {f4(r['knows_but_says_wrong_rate'])}",
                  f"kbsw_ci_lo = {f4(r['kbsw_ci_lo'])}",
                  f"kbsw_ci_hi = {f4(r['kbsw_ci_hi'])}",
                  f"verb_only_rate = {f4(r['verb_only_rate'])}",
                  f"vo_ci_lo = {f4(r['vo_ci_lo'])}",
                  f"vo_ci_hi = {f4(r['vo_ci_hi'])}",
                  f"both_wrong_rate = {f4(r['both_wrong_rate'])}",
                  f"phi = {f4(r['phi'])}"]


def stage4(lines):
    """Stage-4 CoT-knowledge diagnostic, ensemble, and range-restriction stats,
    read back from their CSVs of record."""
    for r in load_csv("cot_diagnostic.csv"):
        lines += [f"## stage4/cot_diagnostic/{r['scope']}",
                  f"kbsw_strict_n = {int(r['kbsw_strict_n'])}",
                  f"strict_cot_correct = {int(r['strict_cot_correct'])}",
                  f"strict_cot_wrong = {int(r['strict_cot_wrong'])}",
                  f"strict_cot_none = {int(r['strict_cot_none'])}",
                  f"strict_correct_share_shown = {f4(r['strict_correct_share_shown'])}",
                  f"strict_correct_share_full = {f4(r['strict_correct_share_full'])}",
                  f"strict_noworking_share_full = {f4(r['strict_noworking_share_full'])}",
                  f"loose_correct_share_shown = {f4(r['loose_correct_share_shown'])}"]

    for r in load_csv("cot_artifact.csv"):
        lines += [f"## stage4/cot_artifact/{r['model']}/{r['cot_class']}",
                  f"n = {int(r['n'])}",
                  f"probe_acc = {f4(r['probe_acc'])}",
                  f"verb_acc = {f4(r['verb_acc'])}"]

    for r in load_csv("ensemble.csv"):
        lines += [f"## stage4/ensemble/{r['scope']}",
                  f"verbalized_auc = {f4(r['verbalized_auc'])}",
                  f"probe_auc = {f4(r['probe_auc'])}",
                  f"ensemble_auc = {f4(r['ensemble_auc'])}",
                  f"probe_kbsw_recovery = {f4(r['probe_kbsw_recovery'])}",
                  f"ensemble_kbsw_recovery = {f4(r['ensemble_kbsw_recovery'])}",
                  f"ensemble_minus_best_single_auc = {f4(r['ensemble_minus_best_single_auc'])}"]

    for r in load_csv("range_restriction.csv"):
        lines += [f"## stage4/range_restriction/{r['scope']}",
                  f"sd_probe_lofo = {f4(r['sd_probe_lofo'])}",
                  f"sd_verbalized = {f4(r['sd_verbalized'])}",
                  f"pearson_r = {f4(r['pearson_r'])}",
                  f"spearman_r = {f4(r['spearman_r'])}",
                  f"spearman_p = {float(r['spearman_p']):.6f}",
                  f"logit_pearson_r = {f4(r['logit_pearson_r'])}"]


def stage5(lines):
    """Stage-5 refinements. The suppression test is recomputed here directly
    from raw_*.jsonl (independent of suppression.csv); the continuous probe-
    separation effect sizes are read back from cot_artifact_cont.csv (seeded-
    free closed-form reductions written by src/cot_diagnostic.py)."""
    # base-rate suppression test (FIX A), arithmetic, recomputed from raw
    for fn in RAW:
        rows = [r for r in load_jsonl(fn) if r["domain"] == "arithmetic"]
        model = rows[0]["model"].split("/")[-1].lower()
        nT = nF = fT = fF = 0
        for r in rows:
            is_false = str(r["verbalized_judgment"]).upper() == "FALSE"
            if r["ground_truth"]:
                nT += 1
                fT += is_false
            else:
                nF += 1
                fF += is_false
        pft, pff = fT / nT, fF / nF
        lines += [f"## stage5/suppression/{model}",
                  f"p_false_given_true = {pft:.4f}",
                  f"p_false_given_false = {pff:.4f}",
                  f"suppression_gap = {pff - pft:.4f}"]

    # continuous probe-artifact effect (FIX C), read back from CSV of record
    for r in load_csv("cot_artifact_cont.csv"):
        lines += [f"## stage5/cot_artifact_cont/{r['model']}",
                  f"probe_sep_auc = {f4(r['probe_sep_auc'])}",
                  f"probe_mean_diff = {f4(r['probe_mean_diff'])}",
                  f"probe_cohens_d = {f4(r['probe_cohens_d'])}"]


def main():
    lines = []
    stage1(lines)
    stage2(lines)
    stage4(lines)
    stage5(lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
