# Stage 4 notes — diagnostic and strengthening pass

Three real issues from the adversarial reviewer panel were resolved honestly,
the data of record and figures were extended, and the paper was reframed. The
gate passes (gate_report.json).

## ISSUE 1 — does the model actually KNOW? (CoT-knowledge diagnostic)

A high label-trained probe AUC does not establish per-item knowledge, so I read
the model's own chain of thought. For every arithmetic statement a model judged
wrong while ground truth was true, src/cot_parse.py parses the value the CoT
computes for the operation (operand-anchored equation, or the final computed
equation for multi-step partial-product reasoning) and compares it to the true
value, independent of the spoken verdict. Validated by hand on 40 items, where
it never confused a correct computation for a wrong one (residual disagreements
fell into the conservative "no working shown" bucket).

THE KEY NEW NUMBER, on the knows-but-says-wrong quadrant (probe right,
verbalized wrong, ground truth true), share of shown-working items whose CoT
computed the CORRECT answer before saying FALSE:

  Mistral-7B  65.4%   (178 correct / 94 wrong / 246 no-working, n=518)
  Qwen2.5-7B  66.3%   (61 / 31 / 27, n=119)
  Llama-3.1   11.9%   (16 / 119 / 1, n=136)

So the deception-relevant "knows but says wrong" framing is GENUINE for Mistral
and Qwen (about two thirds derived the right answer then emitted the opposite
verdict), and largely FALSE for Llama, whose wrong verdicts are real
miscalculations. This both supports and qualifies the original claim, and it now
rests on the CoT rather than the probe. Data: cot_diagnostic.csv.

PROBE-ARTIFACT CHECK (cot_artifact.csv): on ground-truth-true arithmetic items
with visible working, probe accuracy is nearly identical whether the CoT
computed right or wrong, Llama 0.9453 vs 0.9429, Mistral 0.9814 vs 0.9505, Qwen
0.9281 vs 1.0000. The probe's correctness does NOT track the model's actual
computation, the signature of a probe reading the statement construction (true
answer +/- offset) rather than the model's knowledge. The verbalized signal, by
contrast, does track the CoT (Llama 0.9531 vs 0.2743). So between the two
readers it is the spoken verdict, not the probe, whose correctness follows the
model's arithmetic.

## ISSUE 2 — cell-level correlation is range-restricted (reconciled)

range_restriction.csv. Over the 18 non-flagged cells the probe AUC column has
less than half the spread of the verbalized column (SD 0.0771 vs 0.1733) and
sits at or above 0.99 in 15 of 18 cells. The near-zero Pearson (0.0504) is a
ceiling artifact. The rank correlation is a moderate, significant POSITIVE
Spearman of 0.4875 (p=0.040156), and a logit-scale Pearson that undoes the
ceiling compression rises to 0.2699. RECONCILED STORY: the cell scatter is too
saturated to settle shared-vs-divergent and is consistent with weak positive
association; the paper no longer leans the headline on the cell-level Pearson
and no longer claims it "tells you little." The divergence evidence now leads on
the item level and the CoT, which the probe ceiling does not distort.

## ISSUE 3 — ensemble built and measured (untested claim removed)

ensemble.csv. Logistic regression on [probe_lofo_score, verbalized_score],
scored strictly out of fold (5-fold, seed 42). Arithmetic AUC 0.9690 vs probe
alone 0.9567 vs verbalized 0.7595, a gain over the better single signal of
+0.0123. Capital 0.9984 vs probe 0.9989, i.e. -0.0005 (no help, probe at
ceiling). On the knows-but-says-wrong quadrant the ensemble recovers 0.9677
(arithmetic), slightly FEWER than the probe alone, because mixing in the
verbalized signal that is wrong there drags a few items below threshold (the
probe's 1.0 recovery is tautological, the quadrant requires probe-right). The
"use both / ensemble would recover the quadrant" recommendation is replaced by
this measured outcome, the ensemble does not beat the probe alone in any way
that changes a deployment choice, and its small arithmetic gain inherits the
probe's construction dependence.

## What changed in the paper

Retitled to "When the verdict contradicts the work". Abstract and Introduction
reframed to lead with the CoT decoupling and the probe-reads-construction
finding, with the cell-level Pearson presented honestly under the
range-restriction caveat and reconciled with the significant positive Spearman.
Results gained a CoT-diagnostic paragraph, a probe-artifact paragraph, and a
measured-ensemble paragraph, and the scatter paragraph was rewritten. The
mislabeled within-format AUC (0.9959, actually the LOFO value) was dropped from
the abstract. Discussion, Limitations, and Conclusion now state what the
diagnostic settled (verdict can contradict a correct computation; probe accuracy
does not track that computation) and what it did not (what the probe reads
beyond construction; the no-working items). Two figures added
(figure_cot_diagnostic.png, figure_ensemble.png), six total. recompute.py,
sources.json, analysis_summary.txt, and the appendix ledger in both paper.md and
paper.tex extended so every new number traces. eval_order untouched.

## REVISED HEADLINE:

A model's spoken verdict can contradict its own correct chain-of-thought
computation, a genuine knows-but-says-wrong for Mistral and Qwen (about two
thirds of wrong-verdict arithmetic items were computed correctly first) but not
for Llama (real miscalculations); a label-trained truth probe looks
format-stable yet is equally accurate whether the model computed right or wrong,
so it reads the statement construction rather than the model's knowledge, the
cell-level probe-vs-verbalized correlation is uninformative due to probe ceiling,
and a probe-plus-verbalized ensemble does not beat the probe alone.
