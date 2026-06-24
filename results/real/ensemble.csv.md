Generated-By: src/ensemble.py
Command: python src/ensemble.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: SEED=42 (StratifiedKFold shuffle)
Source-Data: results/real/analysis_points.csv (per-item verbalized_score, probe_lofo_score, ground_truth, probe_correct, verbalized_correct)
Analysis-Command: read back by results/real/recompute.py (## stage4/ensemble/* sections)
Columns:
  scope: pooled | arithmetic | capital
  n: number of items pooled across models and formats in scope
  kbsw_n: number of knows-but-says-wrong items in scope (ground truth true, verbalized wrong, probe right)
  verbalized_auc: AUC of the raw self-reported P(true) against ground truth
  probe_auc: AUC of the held-out LOFO probe score against ground truth
  ensemble_auc: out-of-fold AUC of a logistic regression on [probe_lofo_score, verbalized_score], 5-fold stratified, seed 42
  verbalized_kbsw_recovery: fraction of knows-but-says-wrong items the verbalized score calls true (>0.5)
  probe_kbsw_recovery: same for the probe score (1.0 by construction, since the quadrant requires the probe to be right)
  ensemble_kbsw_recovery: same for the out-of-fold ensemble probability
  ensemble_minus_best_single_auc: ensemble_auc minus max(verbalized_auc, probe_auc)
