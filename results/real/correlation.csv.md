Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/cell_metrics.csv
Analysis-Command: python results/real/recompute.py (reads this file)
Columns:
  scope: all_cells or nonflagged
  n_cells: cells in scope
  pearson_r: Pearson corr of probe_lofo_auc vs verbalized_auc across cells
  pearson_ci_lo, pearson_ci_hi: 2000x bootstrap 95% CI on Pearson r (seed 42)
  spearman_r: Spearman corr
  spearman_p: Spearman p-value
