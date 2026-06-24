Generated-By: src/range_restriction.py
Command: python src/range_restriction.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: none
Source-Data: results/real/cell_metrics.csv (per-cell probe_lofo_auc, verbalized_auc, flagged)
Analysis-Command: read back by results/real/recompute.py (## stage4/range_restriction/* sections)
Columns:
  scope: all_cells | nonflagged | probe_off_ceiling (cells with probe_lofo_auc < 0.98)
  n_cells: number of cells in scope
  sd_probe_lofo: sample standard deviation of probe_lofo_auc across the cells
  sd_verbalized: sample standard deviation of verbalized_auc across the cells
  n_probe_ge_0p99: count of cells with probe_lofo_auc >= 0.99 (ceiling clustering)
  pearson_r: Pearson correlation of probe_lofo_auc vs verbalized_auc
  spearman_r: Spearman rank correlation of the same
  spearman_p: two-sided p-value of the Spearman correlation
  logit_pearson_r: Pearson correlation after a logit transform of both AUC columns (undoes ceiling compression)
