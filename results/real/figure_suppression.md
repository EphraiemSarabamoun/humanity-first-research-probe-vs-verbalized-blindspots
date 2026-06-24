Figure: figure_suppression.png
Generated-By: src/figures_stage5.py
Command: python src/figures_stage5.py
Git-Commit: 578f007ba44148a0f12bbb81e5c22458030c15d3
Seeds: none (deterministic counts from suppression.csv)
Description: Per model on arithmetic, the FALSE-verdict rate conditioned on ground truth. The blue bar is P(verdict FALSE | statement true) and the orange bar is P(verdict FALSE | statement false); the annotated suppression gap is the orange minus the blue. Qwen and Llama show a large positive gap (about 0.77 and 0.75), so their verdict tracks truth and a wrong verdict on a true statement is a content-sensitive miscall. Mistral's two bars are nearly equal (gap about 0.03), the signature of a constant-FALSE responder whose verdict carries almost no truth information, so Mistral's knows-but-says-wrong quadrant is response collapse rather than genuine suppression. Data: figure_suppression.csv. Regen: python src/figures_stage5.py
