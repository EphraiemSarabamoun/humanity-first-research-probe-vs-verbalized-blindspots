Generated-By: src/cot_diagnostic.py
Command: python src/cot_diagnostic.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: none
Source-Data: results/real/analysis_points.csv + results/real/raw_*.jsonl (verbalized_raw); operands parsed from the f_symbolic statement per item via src/cot_parse.py
Analysis-Command: read back by results/real/recompute.py (## stage4/cot_diagnostic/* sections)
Columns:
  scope_type: model | pooled
  scope: model name or "pooled"
  kbsw_loose_n: count of ground-truth-true arithmetic items the verbalized verdict got wrong (says-wrong-on-true), with parseable operands
  loose_cot_correct: of those, count whose chain of thought computed the correct value for A op B
  loose_cot_wrong: count whose chain of thought computed a different (wrong) value, or rejected the true value
  loose_cot_none: count showing no operand-anchored numeric computation
  loose_correct_share_shown: loose_cot_correct / (loose_cot_correct + loose_cot_wrong)
  kbsw_strict_n: same set additionally requiring the probe to be correct on the item (the knows-but-says-wrong quadrant)
  strict_cot_correct, strict_cot_wrong, strict_cot_none: CoT split on the strict quadrant
  strict_correct_share_shown: strict_cot_correct / (strict_cot_correct + strict_cot_wrong), conditioned on items that showed working
  strict_correct_share_full: strict_cot_correct / kbsw_strict_n, the computed-correct share over the FULL quadrant (no-working items counted in the denominator), so no number is subset-inflated
  strict_noworking_share_full: strict_cot_none / kbsw_strict_n, the share of the full quadrant that showed no operand-anchored working
