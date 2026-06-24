Figure: figure_ensemble.png
Generated-By: src/figures_stage4.py
Command: python src/figures_stage4.py
Git-Commit: 8678786b5e19fea25e374f57d373172d2bfe9343
Seeds: SEED=42 (ensemble cross-validation upstream in src/ensemble.py)
Description: Left panel: detection AUC against ground truth for the verbalized signal, the held-out probe, and a logistic ensemble of the two (out-of-fold), per scope (pooled, arithmetic, capital). Right panel: recovery rate on the knows-but-says-wrong quadrant for the probe alone versus the ensemble; the probe recovers the quadrant by construction and the ensemble recovers slightly fewer items, so adding the verbalized signal does not help on the quadrant the recommendation targeted. Data: figure_ensemble.csv. Regen: python src/figures_stage4.py
