Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: python results/real/recompute.py (reads this file for stage2 cells)
Columns:
  model, domain, format: cell identity
  n: rows in cell (300)
  explicit_acc: verbalized TRUE/FALSE accuracy over parsed judgments
  parse_fail_rate: fraction of 300 with unparseable verdict
  verbalized_auc: roc_auc_score(ground_truth, verbalized P_true)
  commit_auc: roc_auc_score(ground_truth, oriented commit_prob)
  probe_infmt_auc: within-format stratified 5-fold CV AUC at chosen_layer
  probe_lofo_auc: leave-one-format-out AUC (train other 3 formats)
  chosen_layer: headline layer per (model,domain), best cross-format LOFO AUC
  chosen_layer_lofo: layer chosen on the 3 training formats for this held-out cell
  flagged: 1 if explicit_acc>0.97 or a class has <5 (ceiling/degenerate)
