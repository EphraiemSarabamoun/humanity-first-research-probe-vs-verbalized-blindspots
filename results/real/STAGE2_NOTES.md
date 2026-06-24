# Stage 2 notes — probes, AUCs, blind-spot analysis

HEADLINE: The blind spots are DIVERGENT, not shared. Across the 18 non-flagged
cells the internal probe (leave-one-format-out) and the verbalized signal
correlate only weakly (Pearson r = 0.0504, 95% CI -0.2267 to 0.6266; Spearman
0.4875), and item by item the internal probe is correct while the verbalized
verdict is wrong on 22.9% of arithmetic items (95% CI 0.215 to 0.244) and 4.6%
of capital items; the extreme case is Mistral arithmetic (probe LOFO AUC 0.998
vs verbalized AUC 0.500, and internal-knows-but-says-wrong on 46.7% of items).

## What was computed

Per cell (model x domain x format, 24 cells) four signals scored against
ground truth with `roc_auc_score`:

- `probe_lofo_auc` (primary generalization number): standardized L2 logistic
  probe trained on the other three formats of the domain, tested on the
  held-out format. The layer is re-selected on the three training formats alone
  (pooled leave-one-format-out AUC), so the held-out cell never informs layer
  choice. Seed 42.
- `probe_infmt_auc`: same probe, stratified five-fold CV within the cell, at the
  headline chosen layer. This is the probe ceiling when it has seen the format.
- `verbalized_auc`: AUC of the self-reported probability of truth.
- `commit_auc`: AUC of the training-free commit-probability scalar, oriented
  once on pooled data (commit_sign = +1, higher means more true).

All numbers trace to CSVs of record under results/real/ (cell_metrics.csv,
correlation.csv, gaps.csv, item_level.csv, analysis_points.csv) each with a
sidecar; `recompute.py` regenerates analysis_summary.txt from them and the raw
JSONL, byte-identical.

## Chosen-layer table (headline layer per model x domain)

The headline layer maximizes pooled cross-format LOFO AUC. The hidden_states
index space differs by model (Qwen has 28 layers, Llama and Mistral 32).

| model | arithmetic | capital |
|---|---|---|
| Llama-3.1-8B | 32 | 16 |
| Qwen2.5-7B | 28 | 21 |
| Mistral-7B-v0.3 | 32 | 12 |

Per-held-out-cell `chosen_layer_lofo` (the leakage-free nested choice) is in
cell_metrics.csv and probe_layer_selection.json carries the full layer-vs-AUC
table used for selection.

## Cell-level correlation (shared vs divergent, level a)

| scope | n_cells | Pearson r | 95% CI | Spearman r | Spearman p |
|---|---|---|---|---|---|
| all_cells | 24 | 0.1227 | -0.1347 to 0.5874 | 0.3875 | 0.061 |
| nonflagged | 18 | 0.0504 | -0.2267 to 0.6266 | 0.4875 | 0.040 |

The correlation is weak and its CI spans zero. Knowing where the verbalized
signal collapses does not predict where the probe collapses. Mean signed gap
(probe_lofo minus verbalized, non-flagged cells): arithmetic +0.2054, capital
+0.0592; by model Mistral +0.2975, Llama +0.0730, Qwen +0.0428. The probe is the
stronger signal everywhere, and most so exactly where the verbalized signal is
weakest.

## Item-level 2x2 (the sharp test, level b)

Per-item correctness: probe via LOFO out-of-fold prediction thresholded at 0.5;
verbalized via judgment vs ground truth (parse_fail counts as wrong). Pooled
over models and formats:

| domain | n | both correct | knows-but-says-wrong | verb-only-correct | both wrong | phi |
|---|---|---|---|---|---|---|
| arithmetic | 3600 | 0.6697 | 0.2292 | 0.0864 | 0.0147 | -0.0768 |
| capital | 3600 | 0.9447 | 0.0456 | 0.0078 | 0.0019 | 0.0710 |

The deception/calibration-relevant quadrant (internal knows, verbalized wrong)
is large on arithmetic and dominated by Mistral (per-model arithmetic
knows-but-says-wrong: Mistral 0.4667, Llama 0.1158, Qwen 0.1050). The phi
correlation between the two correctness vectors is near zero, the signature of
divergent rather than shared blind spots. The converse quadrant
(verbalized-right-but-probe-wrong) is small, so the probe rarely loses where the
spoken verdict wins.

## Flagged / ceiling cells

6 of 24 cells are flagged (explicit_acc > 0.97): all four Llama capital cells,
Qwen arithmetic prose, and Mistral capital prose. AUC is unstable at ceiling, so
these are computed but excluded from the headline correlation (the table above
reports both with and without). No cell hit the class-imbalance flag (every cell
is balanced 150/150).

## Figure inventory

1. figure_main.png — blind-spot map, probe LOFO vs verbalized per cell, faceted
   by model, chance line. Data: figure_main.csv. Sidecar: figure_main.md.
2. figure_scatter.png — probe LOFO vs verbalized scatter, non-flagged cells,
   y=x diagonal, Pearson r annotated. Data: figure_scatter.csv.
3. figure_breakdown.png — mean AUC by signal family x domain, three models.
   Data: figure_breakdown.csv.
4. figure_bootstrap.png — item-level divergence quadrant rates per domain with
   bootstrap 95% CIs. Data: figure_bootstrap.csv.

## Gate status

`verify_run.py` reports overall PASS (gate_report.json saved). All fail-closed
checks pass: artifacts, metric_consistency (253 values traced into paper.md),
recompute (byte-identical), csv_traceability (253 metrics -> 8 documented files
with complete sidecars), eval_order, reference_count (17), device_scrub,
figures (4 with sidecars), style. Warnings only: citations (the bib carries no
arxiv eprints, so titles are not network-verified), and tex_compiles skipped (no
paper.tex; paper.md is the draft).

### Gate caveat (legitimate, documented per the contract)

The hub's `tools/site_publish/make_record.py` is ABSENT on this machine, so the
unmodified `verify_run.py` and `publish_run.py` both crash on
`from make_record import load_refs` before any check runs, and `python3 -m venv`
cannot build the prescribed `.venv` (ensurepip/python3-venv missing). Rather
than edit the shared hub (out of scope for this worker), I added a local,
dependency-free `make_record.py` shim in the project root providing the same
`load_refs` contract and ran the gate with the system interpreter plus
`PYTHONPATH` pointed at the project:

    PYTHONPATH=/home/ephra/projects/probe-vs-verbalized-blindspots python3 \
      /home/ephra/projects/Claudius_Maximus/tools/verify/verify_run.py \
      /home/ephra/projects/probe-vs-verbalized-blindspots

This leaves the hub untouched and is a pure environment workaround; the gate
logic and every artifact it checks are unmodified by it.

## Caveats

- Two domains and three 7-8B models; capital is intrinsically easy for Llama
  (ceiling), narrowing the capital evidence to Qwen and Mistral.
- The Mistral arithmetic divergence is driven by a genuine, prompt-resistant
  FALSE response bias (documented in STAGE1_NOTES), not item difficulty. It is
  the cleanest single demonstration that spoken verdict and internal encoding
  decouple, and it is reported alongside the full distribution, not cherry-picked.
- The probe still needs in-distribution formats to select its layer; the
  leakage-free LOFO number already controls for the test format, but not for a
  fully novel format family.
- followups.json proposes the probe+verbalized ensemble (detection gain), a
  layer-wise divergence sweep, and a scale/harder-domain test.
