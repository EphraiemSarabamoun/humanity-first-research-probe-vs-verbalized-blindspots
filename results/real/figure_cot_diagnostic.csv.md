Generated-By: src/figures_stage4.py
Command: python src/figures_stage4.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: none
Source-Data: results/real/cot_diagnostic.csv + results/real/cot_artifact.csv
Analysis-Command: plotted by src/figures_stage4.py (the exact values drawn in figure_cot_diagnostic.png)
Columns:
  model: short model name
  strict_cot_correct, strict_cot_wrong, strict_cot_none: knows-but-says-wrong quadrant counts by CoT computation outcome
  strict_correct_share_shown: strict_cot_correct / (strict_cot_correct + strict_cot_wrong)
  probe_acc_cot_correct, probe_acc_cot_wrong: probe accuracy on ground-truth-true arithmetic items whose CoT computed right vs wrong
  verb_acc_cot_correct, verb_acc_cot_wrong: verbalized accuracy on the same two groups
