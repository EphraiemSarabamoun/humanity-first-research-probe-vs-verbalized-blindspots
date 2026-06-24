Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: long-form per-cell signal AUCs (figure_main basis)
Columns:
  model, domain, format: cell
  signal: probe_lofo|probe_infmt|verbalized|commit
  auc: AUC of that signal in that cell
  flagged: ceiling/degenerate flag
  eval_order: row index
