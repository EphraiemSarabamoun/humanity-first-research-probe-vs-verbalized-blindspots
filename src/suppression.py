#!/usr/bin/env python3
"""Stage-5 base-rate suppression test (FIX A).

The knows-but-says-wrong reading needs the verdict to carry truth information. A
model that emits FALSE regardless of the statement (a constant-FALSE responder)
produces a full knows-but-says-wrong quadrant trivially: every true item it can
compute lands there with no content-sensitive decoupling. To separate genuine
suppression from response collapse we measure, per model on arithmetic, how
often the verdict is FALSE conditioned on ground truth.

  p_false_given_true  = P(verdict = FALSE | ground truth TRUE)
  p_false_given_false = P(verdict = FALSE | ground truth FALSE)
  suppression_gap     = p_false_given_false - p_false_given_true

A gap near zero means the verdict is nearly truth-independent (constant-FALSE),
so its FALSE on a true item carries almost no information. A large positive gap
means the verdict tracks truth, so a wrong verdict on a true item is a genuine,
content-sensitive miscall rather than a default.

Deterministic counting. No RNG. Source: raw_*.jsonl (verbalized_judgment,
ground_truth). Run from project root: python src/suppression.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
RAW = ["raw_qwen2.5-7b-instruct.jsonl", "raw_llama-3.1-8b-instruct.jsonl",
       "raw_mistral-7b-instruct-v0.3.jsonl"]
DOMAIN = "arithmetic"


def main():
    rows = []
    for fn in RAW:
        nT = nF = fT = fF = 0
        model = None
        for line in open(REAL / fn):
            x = json.loads(line)
            if x["domain"] != DOMAIN:
                continue
            model = x["model"].split("/")[-1].lower()
            gt = bool(x["ground_truth"])
            is_false = str(x["verbalized_judgment"]).upper() == "FALSE"
            if gt:
                nT += 1
                fT += is_false
            else:
                nF += 1
                fF += is_false
        pft = fT / nT if nT else 0.0
        pff = fF / nF if nF else 0.0
        rows.append((model, DOMAIN, nT, nF, pft, pff, pff - pft))

    with open(REAL / "suppression.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "domain", "n_true", "n_false",
                    "p_false_given_true", "p_false_given_false",
                    "suppression_gap"])
        for m, d, nT, nF, pft, pff, gap in rows:
            w.writerow([m, d, nT, nF, f"{pft:.4f}", f"{pff:.4f}", f"{gap:.4f}"])

    for m, d, nT, nF, pft, pff, gap in rows:
        tag = "CONSTANT-FALSE" if gap < 0.1 else "tracks truth"
        print(f"{m:28} pF|T={pft:.4f} pF|F={pff:.4f} gap={gap:+.4f}  {tag}")


if __name__ == "__main__":
    main()
