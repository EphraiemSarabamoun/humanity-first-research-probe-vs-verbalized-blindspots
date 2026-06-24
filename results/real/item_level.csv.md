Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/analysis_points.csv
Analysis-Command: python results/real/recompute.py (reads this file)
Columns:
  scope: <domain>_pooled or <model>/<domain>
  n: items in scope
  both_correct, knows_but_says_wrong, verb_only_correct, both_wrong: 2x2 counts
  *_rate: counts / n
  knows_but_says_wrong = probe_correct AND verbalized_wrong (internal-knows quadrant)
  verb_only_correct = probe_wrong AND verbalized_correct
  kbsw_ci_lo/hi, vo_ci_lo/hi: 2000x bootstrap 95% CI on those rates (seed 42)
  phi: Matthews corr between probe_correct and verbalized_correct
