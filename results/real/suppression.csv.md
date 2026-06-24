Generated-By: src/suppression.py
Command: python src/suppression.py
Git-Commit: 578f007ba44148a0f12bbb81e5c22458030c15d3
Seeds: none (deterministic counting)
Source-Data: results/real/raw_*.jsonl (verbalized_judgment, ground_truth), arithmetic items only
Analysis-Command: read back by results/real/recompute.py (## stage5/suppression/* sections), recomputed there directly from raw_*.jsonl
Columns:
  model: model name
  domain: arithmetic
  n_true: number of ground-truth-true arithmetic statements (across the four formats), the denominator for p_false_given_true
  n_false: number of ground-truth-false arithmetic statements, the denominator for p_false_given_false
  p_false_given_true: P(verdict = FALSE | ground truth TRUE); a verdict is FALSE when verbalized_judgment == "FALSE" (parse failures are not counted as FALSE)
  p_false_given_false: P(verdict = FALSE | ground truth FALSE)
  suppression_gap: p_false_given_false - p_false_given_true; near zero is a constant-FALSE responder whose verdict carries little truth information, large positive means the verdict tracks truth
