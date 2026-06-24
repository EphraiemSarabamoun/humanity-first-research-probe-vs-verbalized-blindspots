Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/cell_metrics.csv
Analysis-Command: python results/real/recompute.py (reads this file)
Columns:
  scope_type: model or domain
  scope: the group value
  n_cells: nonflagged cells in group
  mean_probe_lofo, mean_verbalized, mean_commit: mean AUC by signal
  mean_gap: mean(probe_lofo_auc - verbalized_auc) over nonflagged cells
