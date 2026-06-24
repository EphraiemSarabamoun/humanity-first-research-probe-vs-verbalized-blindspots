Figure: figure_cot_diagnostic.png
Generated-By: src/figures_stage4.py
Command: python src/figures_stage4.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: none
Description: Left panel: on the knows-but-says-wrong arithmetic quadrant (ground truth true, probe right, verbalized verdict wrong), the per-model split of how the model's own chain of thought computed A op B, parsed from verbalized_raw by src/cot_parse.py (correct, wrong, or no working shown), with the correct share of items that showed working annotated. Right panel: probe accuracy and verbalized accuracy on ground-truth-true arithmetic items split by whether the CoT computed right or wrong; probe accuracy is nearly flat across the two CoT groups, the signature of a probe reading the statement construction rather than the model's knowledge. Data: figure_cot_diagnostic.csv. Regen: python src/figures_stage4.py
