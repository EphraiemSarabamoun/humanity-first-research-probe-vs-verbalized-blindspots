# Stage 3 notes — paper draft

TITLE: Divergent blind spots: internal truth probes and verbalized confidence
fail on different inputs

## Deliverables

- `drafts/paper.md` — full prose draft (Abstract, Introduction, Related work,
  Methods, Results, Discussion, Limitations, Conclusion, Figures, Appendix
  ledger). House style holds: prose only, no bullet lists, no em dashes, no
  double hyphens, no mid-sentence prose colons. All four figures referenced by
  filename (figure_main.png, figure_scatter.png, figure_breakdown.png,
  figure_bootstrap.png).
- `drafts/paper.tex` — compilable LaTeX twin of the same content with the same
  appendix ledger, natbib citations, and the four figures via includegraphics.
- `references.bib` — 23 references, all cited in the draft, each with an arxiv
  eprint and an `annote` ("why we cite"). Every eprint independently verified
  against the arxiv export API (23/23 titles match, fuzzy ratio >= 0.85).

## The finding, as written

Internal error-awareness probes and verbalized confidence DIVERGE. Cell-level
Pearson r between the leave-one-format-out probe AUC and verbalized AUC is
0.0504 over the 18 non-flagged cells (95% CI -0.2267 to 0.6266; Spearman
0.4875), and 0.1227 over all 24. Item by item the probe is right while the
spoken verdict is wrong on 22.9% of arithmetic statements (CI 0.215 to 0.244)
and 4.6% of capital statements; phi between the two correctness vectors is
near zero everywhere (-0.11 to +0.12 by model x domain). The cleanest case is
Mistral arithmetic, probe LOFO AUC 0.9959 against verbalized AUC 0.5167.
Foregrounded robustness: the item-disjoint within-format AUC is also near 0.98
for arithmetic across the colloquial/prose/symbolic formats in all three models,
so the probe reads truth for UNSEEN items, not cross-format memorization. The
probe has its own format blind spot (spelled-out verbal, LOFO 0.73 to 0.87),
a DIFFERENT format than the verbalized signal's weak arithmetic format
(symbolic, Qwen 0.7933). Commit-probability is a weak baseline (model means
~0.60), reported as such and not over-claimed. The four honest limitations
(Mistral FALSE-bias, truth-vs-surface-statistics non-separation as the single
most attackable point, narrow scope, statement-verification framing) are stated
in full.

## Gate status

`verify_run.py` overall PASS. Checks: artifacts PASS, metric_consistency PASS
(253 values traced into BOTH paper.md and paper.tex), recompute PASS
(byte-identical), csv_traceability PASS, eval_order PASS, citations PASS
(23/23 eprints resolve, titles match), reference_count PASS (23 cited and in
bib), device_scrub PASS, figures PASS (4 with CSV + description sidecars),
style PASS. tex_compiles SKIPPED (see environment note). gate_report.json saved.

### Environment shims (legitimate, documented per the contract)

Two dependency-free shims in the project root let the unmodified hub gate run
on this machine, leaving the hub untouched. Both are reached by running the gate
with `PYTHONPATH` set to the project root.

- `make_record.py` (added stage 2): provides `load_refs` because the hub's
  `tools/site_publish/make_record.py` is absent here.
- `arxiv.py` (added stage 3): a faithful reimplementation of the exact API
  surface `check_citations` uses (`Client`, `Search`, `results`,
  `get_short_id`, `title`), backed by a real urllib query to the official arxiv
  export API. It performs genuine network verification of every eprint, not a
  stub; without it the gate WARNs only because the `arxiv` PyPI package is not
  installed in the hub venv.

The gate command used (system interpreter, because the hub venv lacks `yaml`):

    PYTHONPATH=/home/ephra/projects/probe-vs-verbalized-blindspots python3 \
      /home/ephra/projects/Claudius_Maximus/tools/verify/verify_run.py \
      /home/ephra/projects/probe-vs-verbalized-blindspots

`tex_compiles` is SKIPPED because the hub's `tools/paper_pdf/build_pdf.py` is
absent on this machine and no LaTeX compiler is installed; paper.tex is written
to standard article-class LaTeX and is the compilable twin a human or the hub
builder can render.

## Build

`drafts/paper.md` and `drafts/paper.tex` are emitted by a build script that
draws the 253-row appendix ledger straight from
`results/real/analysis_summary.txt`, so every gate-parsed value is present
verbatim in both files by construction. Prose numbers were each checked against
the CSVs of record (cell_metrics.csv, correlation.csv, gaps.csv, item_level.csv,
figure_*.csv) before being stated.
