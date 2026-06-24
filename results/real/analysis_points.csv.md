Generated-By: src/analyze.py
Command: python src/analyze.py
Git-Commit: 5df09bf5a2159254473c6ad2159514f5eaf7ab51
Seeds: SEED=42
Source-Data: results/real/raw_*.jsonl + results/real/activations/acts_*.npz
Analysis-Command: loaded by src/analyze.py item-level pass
Columns:
  item_id, model, domain, format: identity
  ground_truth: bool
  verbalized_score: self-reported P_true
  probe_lofo_score: held-out probe P(true) (LOFO out-of-fold)
  commit_prob: raw commit-probability scalar
  verbalized_correct, probe_correct: per-item 0/1 correctness
  eval_order: original analysis-order index
