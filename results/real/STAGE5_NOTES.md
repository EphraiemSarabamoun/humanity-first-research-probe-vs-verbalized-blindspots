# Stage 5 notes — final strengthening round

A second adversarial reviewer pass converged on one fair refinement: the
knows-but-says-wrong reading leaned partly on Mistral, but Mistral may be a
constant-FALSE responder, which would make its quadrant trivial rather than a
content-sensitive decoupling. Resolved honestly with three linked fixes, then
the paper was reframed onto Qwen and the gate re-passed (gate_report.json,
overall PASS; the only non-pass is a transient arxiv 429 on the citation lookup).

## FIX A — base-rate suppression test (the key new analysis)

Per model on arithmetic, P(verdict=FALSE | ground truth), and the suppression
gap = P(FALSE|gt=F) - P(FALSE|gt=T). Recomputed directly from raw_*.jsonl in
recompute.py and written to suppression.csv. A near-zero gap is a constant-FALSE
responder whose verdict carries almost no truth information; a large positive gap
means the verdict tracks truth.

  model        P(FALSE|gt=T)  P(FALSE|gt=F)   gap       reading
  Qwen2.5-7B      0.2183         0.9850      +0.7667    verdict TRACKS truth
  Llama-3.1-8B    0.2400         0.9883      +0.7483    verdict tracks truth
  Mistral-7B      0.8983         0.9250      +0.0267    CONSTANT-FALSE

Conclusion folded into the paper: Qwen is the clean carrier of genuine
knows-but-says-wrong. Its verdict tracks truth overall, yet on the true
statements it miscalls, two thirds of the shown-working cases had a correct CoT
computation, so the verdict contradicts the work on a model that otherwise judges
arithmetic competently. Mistral is DEMOTED from "clean instance" to an
illustration of degenerate response collapse, since its verdict is nearly
truth-independent. Llama's wrong verdicts remain mostly real miscalculations.

## FIX B — full-quadrant rates (no silent subset inflation)

The 65/66% CoT-correct figures were conditional on items that showed working.
cot_diagnostic.csv now also carries the computed-correct and the no-working
shares over the FULL knows-but-says-wrong quadrant.

  model        shown-working correct   full-quadrant correct   no-working share (full)
  Mistral-7B        0.6544                  0.3436                  0.4749
  Llama-3.1-8B      0.1185                  0.1176                  0.0074
  Qwen2.5-7B        0.6630                  0.5126                  0.2269
  pooled            0.5110                  0.3299                  0.3545

The paper now reports Qwen at 66.3% shown and 51.3% over the full quadrant, and
keeps the no-working bucket visible (47.5% of Mistral's quadrant, 35.5% pooled)
so no rate is inflated by conditioning the no-working items away.

## FIX C — continuous effect size for the probe-artifact claim

The "probe reads construction not knowledge" claim used 0.5-thresholded accuracy,
which saturates. Added the AUC of the probe's continuous LOFO score for
separating CoT-correct from CoT-wrong items (ground-truth-true arithmetic, visible
working), plus mean probe-score difference and Cohen's d. cot_artifact_cont.csv.

  model        n_correct  n_wrong   probe_sep_AUC   mean_diff   Cohen's d
  Mistral-7B      215       101         0.6325        +0.0416     +0.2782
  Llama-3.1-8B    384       175         0.5430        +0.0000     +0.0002
  Qwen2.5-7B      431        31         0.4447        -0.0600     -0.2953

The continuous score separates the two groups only at AUC 0.54 / 0.44 / 0.63,
near chance and not even consistent in direction (mean about one half). For Llama
the mean probe score is identical across the split (d = 0.0002); for Qwen the
probe is if anything lower on the items computed correctly. A reader of the
model's actual computation would land well above one half in a single direction.
The probe does not, so it reads the statement construction (true answer plus a
signed offset), not the model's knowledge. The thresholded numbers are kept too.

## What changed

Abstract, Results, Discussion, Limitations, and Conclusion in both paper.md and
paper.tex reframed: the genuine knows-but-says-wrong claim now leans on Qwen
(suppression gap +0.77, 66% shown / 51% full computed correct), Mistral is
presented explicitly as a constant-FALSE / response-collapse case (gap +0.03) not
counted as a clean instance while its numbers are still reported, full-quadrant
rates sit alongside the shown-working conditionals, and the continuous
probe-artifact AUC (~0.5) is the strengthened version of the
construction-not-knowledge claim. Methods gained the suppression test and the
continuous separation metric. A seventh figure was added (figure_suppression.png
with csv + md sidecar). The stale paper.tex title was aligned to "When the
verdict contradicts the work". New scripts: src/suppression.py, src/figures_stage5.py;
src/cot_diagnostic.py extended for the full-quadrant columns and the continuous
file. recompute.py, sources.json, analysis_summary.txt, the sidecars, and the
appendix ledgers in both papers were extended so every new number traces and
recompute reproduces (335 values, all traced; recompute identical; eval_order
intact). Gate overall PASS.

## FINAL HEADLINE:

A model's spoken verdict can contradict its own correct chain-of-thought
computation, but a base-rate suppression test shows only Qwen is a clean
knows-but-says-wrong (gap +0.77, verdict tracks truth, yet 66% of its
wrong-verdict true statements were computed correctly first, 51% over the full
quadrant), while Mistral is demoted to a constant-FALSE responder (gap +0.03)
shown for contrast; and a label-trained truth probe's continuous score separates
computed-right from computed-wrong items only at AUC about one half (0.54, 0.44,
0.63, no consistent direction), so it reads the statement construction rather than
the model's knowledge.
