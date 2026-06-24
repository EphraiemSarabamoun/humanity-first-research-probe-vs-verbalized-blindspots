#!/usr/bin/env python3
"""Stage-4 CoT-knowledge diagnostic (ISSUE 1).

Question: does a model that the label-trained probe reads as "knowing" a true
arithmetic statement actually HOLD the correct answer? A high probe AUC does not
prove per-item knowledge, so we read the model's own chain of thought
(verbalized_raw) and parse the value it computes for A op B, independent of its
TRUE/FALSE verdict.

Two outputs:
  cot_diagnostic.csv  per model + pooled, the CoT-correct vs CoT-wrong split on
                      the knows-but-says-wrong quadrant (probe right, verbalized
                      wrong, ground truth true) and on the looser says-wrong set.
  cot_artifact.csv    probe accuracy split by whether the CoT computed the answer
                      right or wrong, on ground-truth-true arithmetic items with
                      visible working. If the probe is right even where the CoT is
                      wrong, the probe reads statement construction, not knowledge.

Deterministic. No RNG. Source: analysis_points.csv (per-item probe/verbalized
correctness) + raw_*.jsonl (verbalized_raw) + operands parsed from the symbolic
format. Run from project root: python src/cot_diagnostic.py
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from cot_parse import parse_operands, classify

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
RAW = ["raw_mistral-7b-instruct-v0.3.jsonl", "raw_llama-3.1-8b-instruct.jsonl",
       "raw_qwen2.5-7b-instruct.jsonl"]
MODEL_ORDER = ["mistral-7b-instruct-v0.3", "llama-3.1-8b-instruct",
               "qwen2.5-7b-instruct"]


def load():
    operands = {}
    raw = {}
    for fn in RAW:
        for line in open(REAL / fn):
            x = json.loads(line)
            m = x["model"].split("/")[-1].lower()
            raw[(m, x["item_id"], x["format"])] = x
            if x["domain"] == "arithmetic" and x["format"] == "f_symbolic":
                operands[x["item_id"]] = parse_operands(x["statement_text"])
    pts = [p for p in csv.DictReader(open(REAL / "analysis_points.csv"))
           if p["domain"] == "arithmetic"]
    return operands, raw, pts


def cot_class(operands, raw, p):
    ab = operands.get(p["item_id"])
    if ab is None:
        return None
    return classify(raw[(p["model"], p["item_id"], p["format"])]["verbalized_raw"],
                    ab[0], ab[1], ab[2])


def share(c, w):
    return c / (c + w) if (c + w) else 0.0


def main():
    operands, raw, pts = load()

    # ---- cot_diagnostic.csv : KBSW quadrant CoT split ----
    diag_rows = []
    pooled_loose, pooled_strict = Counter(), Counter()
    for model in MODEL_ORDER:
        loose, strict = Counter(), Counter()
        for p in pts:
            if p["model"] != model or p["ground_truth"] != "True":
                continue
            if p["verbalized_correct"] != "0":   # verbalized got it wrong
                continue
            c = cot_class(operands, raw, p)
            if c is None:
                continue
            loose[c] += 1
            pooled_loose[c] += 1
            if p["probe_correct"] == "1":         # strict: probe also right
                strict[c] += 1
                pooled_strict[c] += 1
        diag_rows.append(("model", model, loose, strict))
    diag_rows.append(("pooled", "pooled", pooled_loose, pooled_strict))

    def full_share(c, total):
        return c / total if total else 0.0

    with open(REAL / "cot_diagnostic.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope_type", "scope",
                    "kbsw_loose_n", "loose_cot_correct", "loose_cot_wrong",
                    "loose_cot_none", "loose_correct_share_shown",
                    "kbsw_strict_n", "strict_cot_correct", "strict_cot_wrong",
                    "strict_cot_none", "strict_correct_share_shown",
                    "strict_correct_share_full", "strict_noworking_share_full"])
        for st, sc, lo, sr in diag_rows:
            sn = sum(sr.values())
            w.writerow([st, sc,
                        sum(lo.values()), lo["correct"], lo["wrong"], lo["none"],
                        f"{share(lo['correct'], lo['wrong']):.4f}",
                        sn, sr["correct"], sr["wrong"], sr["none"],
                        f"{share(sr['correct'], sr['wrong']):.4f}",
                        f"{full_share(sr['correct'], sn):.4f}",
                        f"{full_share(sr['none'], sn):.4f}"])

    # ---- cot_artifact.csv : probe accuracy by CoT class ----
    art_rows = []
    for model in MODEL_ORDER:
        g = defaultdict(lambda: [0, 0, 0])   # cot -> [n, probe_correct, verb_correct]
        for p in pts:
            if p["model"] != model or p["ground_truth"] != "True":
                continue
            c = cot_class(operands, raw, p)
            if c in ("correct", "wrong"):
                g[c][0] += 1
                g[c][1] += int(p["probe_correct"])
                g[c][2] += int(p["verbalized_correct"])
        for c in ("correct", "wrong"):
            n, pc, vc = g[c]
            if n:
                art_rows.append((model, c, n, pc / n, vc / n))

    with open(REAL / "cot_artifact.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cot_class", "n", "probe_acc", "verb_acc"])
        for model, c, n, pa, va in art_rows:
            w.writerow([model, c, n, f"{pa:.4f}", f"{va:.4f}"])

    # ---- cot_artifact_cont.csv : continuous probe-score separation (FIX C) ----
    # If the probe read the model's computation, its continuous score would
    # separate CoT-correct from CoT-wrong items well above 0.5 and in a
    # consistent direction. We report the AUC of probe_lofo_score discriminating
    # CoT-correct (positive) from CoT-wrong (negative) items, plus the mean
    # probe-score difference and Cohen's d, on ground-truth-true arithmetic items
    # with visible working.
    cont_rows = []
    for model in MODEL_ORDER:
        cor, wro = [], []
        for p in pts:
            if p["model"] != model or p["ground_truth"] != "True":
                continue
            c = cot_class(operands, raw, p)
            if c == "correct":
                cor.append(float(p["probe_lofo_score"]))
            elif c == "wrong":
                wro.append(float(p["probe_lofo_score"]))
        if not cor or not wro:
            continue
        cor_a, wro_a = np.array(cor), np.array(wro)
        # Mann-Whitney U / AUC, tie-corrected via average ranks
        allv = np.concatenate([cor_a, wro_a])
        ranks = rankdata(allv)
        r1 = ranks[:len(cor_a)].sum()
        auc = (r1 - len(cor_a) * (len(cor_a) + 1) / 2) / (len(cor_a) * len(wro_a))
        md = cor_a.mean() - wro_a.mean()
        sp = np.sqrt(((len(cor_a) - 1) * cor_a.var(ddof=1)
                      + (len(wro_a) - 1) * wro_a.var(ddof=1))
                     / (len(cor_a) + len(wro_a) - 2))
        d = md / sp if sp > 0 else 0.0
        cont_rows.append((model, len(cor_a), len(wro_a), auc, md, d))

    with open(REAL / "cot_artifact_cont.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n_cot_correct", "n_cot_wrong",
                    "probe_sep_auc", "probe_mean_diff", "probe_cohens_d"])
        for model, nc, nw, auc, md, d in cont_rows:
            w.writerow([model, nc, nw, f"{auc:.4f}", f"{md:.4f}", f"{d:.4f}"])

    # echo a short summary
    for st, sc, lo, sr in diag_rows:
        print(f"{sc:30} strict_kbsw n={sum(sr.values()):3} "
              f"cot_correct_share_shown={share(sr['correct'], sr['wrong']):.4f}")
    for model, c, n, pa, va in art_rows:
        print(f"{model:30} cot={c:7} n={n:3} probe_acc={pa:.4f} verb_acc={va:.4f}")


if __name__ == "__main__":
    main()
