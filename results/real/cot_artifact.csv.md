Generated-By: src/cot_diagnostic.py
Command: python src/cot_diagnostic.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: none
Source-Data: results/real/analysis_points.csv + results/real/raw_*.jsonl (verbalized_raw); operands parsed from the f_symbolic statement per item via src/cot_parse.py
Analysis-Command: read back by results/real/recompute.py (## stage4/cot_artifact/* sections)
Columns:
  model: model name
  cot_class: correct | wrong (whether the chain of thought computed A op B right or wrong), on ground-truth-true arithmetic items with visible working
  n: number of items in the class
  probe_acc: fraction of those items the held-out LOFO probe calls true (probe_correct rate; ground truth is true, so this is probe accuracy)
  verb_acc: fraction of those items the verbalized verdict calls true (verbalized accuracy)
