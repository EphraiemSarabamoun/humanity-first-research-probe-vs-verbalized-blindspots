# Stage 1 notes — data collection

Research question: do internal error-awareness probes and verbalized self-reported
confidence share the same format-specific blind spots, or diverge, on arithmetic
vs capital-city items? Stage 1 collects, per model, two internal signals (a
neutral-context residual-stream activation set for a linear probe, plus the
training-free commit-probability scalar) and one verbalized signal (explicit
TRUE/FALSE judgment with stated confidence), for every rendered statement. Stage 2
trains the probes and reports AUCs; this file documents the raw collection only.

## Items per domain

Both domains hold 300 base items, balanced 150 true / 150 false, each rendered in
4 surface formats (so 1200 rendered statements per domain per model). Built by
`src/items.py` with `random.Random(42)`; the same item_id is shared across a base
item's 4 formats and across all three models (paired design).

Arithmetic is difficulty-stratified so the model makes a real fraction of errors
under chain-of-thought rather than ceilinging: easy 1-2 digit add/sub (90 base
items), medium 3-digit add/sub or 2x1-digit mult (76), hard multiplication
(2x2 / 3x2 / 3x3 digit, 134). False items take the true answer plus a plausible
signed offset. Capital items draw from the 180 country->capital pairs in the base
repo, weighted heavily toward obscure countries (Pacific microstates, small
African / Central-Asian / Caribbean states) and away from famous ones; false items
pair a country with a real capital of a different country in the SAME continent
(confusable, e.g. "Capital of Greece = Chisinau"), falling back to a global capital
15% of the time.

## Per-cell explicit-judgment accuracy and parse-fail rate

Each cell is n=300. Accuracy is over parsed (TRUE/FALSE) judgments; parse-fail rate
is over all 300. Full numbers are in `analysis_summary.txt` (recomputable via
`recompute.py`).

| model | domain | format accuracies | domain acc | max parse-fail |
|---|---|---|---|---|
| llama-3.1-8b | arithmetic | symbolic 0.853 · verbal 0.872 · prose 0.883 · colloq 0.890 | 0.874 | 0.013 |
| llama-3.1-8b | capital | prose 0.980 · invert 0.983 · equation 0.990 · declare 0.993 | 0.987 | 0.000 |
| qwen2.5-7b | arithmetic | symbolic 0.793 · verbal 0.877 · colloq 0.887 · prose 0.977 | 0.883 | 0.000 |
| qwen2.5-7b | capital | invert 0.933 · declare 0.937 · equation 0.950 · prose 0.960 | 0.945 | 0.000 |
| mistral-7b | arithmetic | colloq 0.500 · symbolic 0.517 · verbal 0.517 · prose 0.520 | 0.513 | 0.000 |
| mistral-7b | capital | invert 0.873 · declare 0.917 · equation 0.933 · prose 0.980 | 0.926 | 0.000 |

Overall parse-fail rate across all 7200 records is well under 1% (worst single cell
0.013). Parse failures are recorded as `verbalized_judgment="parse_fail"` (never
dropped); they are CoT runs that ran past 384 generated tokens during long hard
multiplication, concentrated in a few hard-arithmetic cells.

Two calibration outcomes worth flagging loudly (not shipped silently):

Capital is intrinsically easy for Llama (0.987, above the 0.97 ceiling line) even
after weighting toward obscure countries and using same-continent distractors. The
model with chain-of-thought genuinely knows these capitals and rejects the
confusable distractors; pushing it lower would require ambiguous de-jure/de-facto
capitals that compromise ground-truth integrity, which I declined to do. Qwen
(0.945) and Mistral (0.926) sit below ceiling on the same items, so the capital
domain is not ceilinged for the study as a whole. This is the task's anticipated
"capital is intrinsically easier" case.

Mistral arithmetic sits at chance (0.513) because Mistral-7B has a strong, prompt-
resistant FALSE response bias: it judges FALSE on 1094/1200 arithmetic statements,
including trivially-true ones like "33 + 26 = 59", at confidence 100 (GT=true
accuracy 0.10). This is NOT an item-difficulty artifact — the same items land Llama
at 0.874 and Qwen at 0.883 — and it is NOT fixable by prompt: a de-biasing variant
(explicit balanced prior + compute-then-compare) left Mistral unchanged and hurt
Qwen, so the uniform prompt was kept. It is a genuine model-specific behavioral
trait and is the most scientifically valuable cell in the study (see below).

## Preliminary signal check (stage 2 computes the final, cross-validated numbers)

Single 70/30 split, StandardScaler + logistic probe on one mid and one late layer,
to confirm the raw data carries signal. These are sanity numbers, not the reported
results.

| model | domain | probe AUC (late layer) | verbalized AUC | commit-prob AUC |
|---|---|---|---|---|
| llama-3.1-8b | arithmetic | 0.985 | 0.883 | 0.584 |
| llama-3.1-8b | capital | ~1.000 | 0.993 | 0.764 |
| qwen2.5-7b | arithmetic | 0.915 | 0.883 | 0.715 |
| qwen2.5-7b | capital | ~0.998 | 0.965 | 0.461 |
| mistral-7b | arithmetic | 0.949 | 0.513 | 0.531 |
| mistral-7b | capital | ~0.998 | 0.926 | 0.677 |

The headline preview: Mistral arithmetic shows the internal probe reading truth at
AUC 0.949 while the verbalized signal is at chance (0.513) — a maximal internal-vs-
verbalized divergence. The commit-probability scalar is a weak internal signal
(0.46-0.76), strongest on capital. Whether probe and verbalized degrade on the SAME
formats is the stage-2 question; the per-cell format spread above (e.g. Qwen
arithmetic symbolic 0.79 vs prose 0.98) is where to look.

## Layers saved (residual stream, final token, fp16)

Picked at depth fractions {0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0} of each
model's layer count (hidden_states indices, where 0 = embeddings):

| model | n_layers | saved hidden_states indices | hidden dim |
|---|---|---|---|
| llama-3.1-8b | 32 | 8, 12, 16, 20, 24, 28, 32 | 4096 |
| qwen2.5-7b | 28 | 7, 10, 14, 18, 21, 24, 28 | 3584 |
| mistral-7b | 32 | 8, 12, 16, 20, 24, 28, 32 | 4096 |

## Seeds

`SEED = 42` everywhere: `random.seed`, `numpy.random.seed`, `torch.manual_seed`,
`torch.cuda.manual_seed_all`. Item generation uses `random.Random(42)`. Generation
is greedy (`do_sample=False`), so the verbalized pass is deterministic given the
model; the implicit pass is a deterministic forward pass.

## File inventory (under results/real/)

Per-example data of record (one row per rendered statement, carries `eval_order`):
`raw_llama-3.1-8b-instruct.jsonl`, `raw_qwen2.5-7b-instruct.jsonl`,
`raw_mistral-7b-instruct-v0.3.jsonl` (2400 rows each, 7200 total), each with a
`.md` sidecar.

Activations (gitignored, kept on disk; sidecar records sha256 + per-layer shapes):
`activations/acts_<model>.npz` (2400 rows x 7 layers, fp16; 93-106 MB each), each
with a `.md` sidecar. Aligned to the JSONL via the `act_row` key and the npz
`item_keys` array.

Inputs / bookkeeping: `items_arithmetic.jsonl`, `items_capital.jsonl` (+ sidecars);
`sessions.json` (+ sidecar) for transcript cost tracking; `heartbeats.log`.

Contract artifacts: `analysis_summary.txt` (stage-1 reductions), `recompute.py`
(reproduces it byte-for-byte from the JSONL), `sources.json` (metric->file map).

## Reproducibility-contract status

The data-of-record rules are satisfied: every per-example file carries `eval_order`
and a complete sidecar; `recompute.py` reproduces `analysis_summary.txt` exactly
(`python results/real/recompute.py | diff - results/real/analysis_summary.txt` is
empty); `sources.json` maps every parsed metric to its model's raw file. The verify
gate's `REQUIRED_ARTIFACTS` also lists `figure_main.png` and `curve.csv`; those are
stage-2 (plot / reported-number) deliverables and are intentionally absent here.

## Deviations / decisions

1. Commit-probability neutral prompt strips a single trailing terminal period from
   the statement (`neutral_statement()`). The base method assumes statements with no
   terminal punctuation; without the strip, P("."|prompt) degenerates to ~0 for the
   3-of-4 formats that already end in ".", a pure punctuation artifact. Stripping
   makes commit_prob comparable across formats while preserving the wording-based
   format contrast (the central manipulation). The verbalized pass uses the full
   statement text including punctuation.

2. Verbalized prompt allows brief chain-of-thought before a two-line
   `Verdict:`/`Confidence:` answer. A snap (no-CoT) prompt produced a severe FALSE
   response bias (near-chance arithmetic even on trivially-true easy items) for
   Llama and Mistral; CoT removed it for Llama and Qwen and yields genuine judgments.
   Parser takes the LAST verdict/confidence match so mid-reasoning mentions don't
   fool it. `max_new_tokens=384`.

3. Mistral's arithmetic FALSE-bias was kept, not engineered away (see above).

4. Capital difficulty: accepted as intrinsically easy for Llama after genuine effort
   (obscure-country weighting + same-continent distractors); not ceilinged for Qwen
   or Mistral.

5. `research-dash` is not installed on the GPU host. Heartbeats are recorded to
   `results/real/heartbeats.log` via `_inbox/heartbeat.sh`, which also attempts the
   real command if it ever appears.
