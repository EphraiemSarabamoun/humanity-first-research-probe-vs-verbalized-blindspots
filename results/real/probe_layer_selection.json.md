Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/activations/acts_*.npz + raw_*.jsonl
Analysis-Command: read by results/real/recompute.py for commit_sign (stage2/commit/orientation)
Columns:
  commit_sign: global orientation (+1 keep, -1 flip) so higher commit_prob means more true
  layer_lofo_auc_by_model_domain: per (model,domain) map of layer -> pooled leave-one-format-out AUC used for layer selection
