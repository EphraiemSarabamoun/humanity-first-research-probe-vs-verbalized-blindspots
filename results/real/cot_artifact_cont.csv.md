Generated-By: src/cot_diagnostic.py
Command: python src/cot_diagnostic.py
Git-Commit: 578f007ba44148a0f12bbb81e5c22458030c15d3
Seeds: none (deterministic; AUC and effect size are closed-form reductions)
Source-Data: results/real/analysis_points.csv (probe_lofo_score, ground_truth) + results/real/raw_*.jsonl (verbalized_raw) with operands parsed from the f_symbolic statement per item via src/cot_parse.py
Analysis-Command: read back by results/real/recompute.py (## stage5/cot_artifact_cont/* sections)
Columns:
  model: model name
  n_cot_correct: count of ground-truth-true arithmetic items, with visible operand-anchored working, whose chain of thought computed the correct value
  n_cot_wrong: same but whose chain of thought computed a wrong value
  probe_sep_auc: AUC of the continuous probe_lofo_score discriminating CoT-correct (positive class) from CoT-wrong (negative class) items; about 0.5 means the probe score does not separate the two, i.e. the probe does not track the model's actual computation
  probe_mean_diff: mean probe_lofo_score on CoT-correct minus mean on CoT-wrong items
  probe_cohens_d: standardized mean difference (pooled standard deviation) for the same two groups
