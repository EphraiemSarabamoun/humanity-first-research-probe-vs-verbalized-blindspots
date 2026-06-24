Generated-By: src/collect.py
Command: python src/collect.py --model mistralai/Mistral-7B-Instruct-v0.3
Git-Commit: ca181b358f4291ad9f53f8b2b516e6c71f6d1504
Seeds: python=42 numpy=42 torch=42
Source-Data: results/real/items_arithmetic.jsonl, results/real/items_capital.jsonl (built by src/items.py, seed 42); model mistralai/Mistral-7B-Instruct-v0.3
Analysis-Command: stage-2 src/analyze.py reads this file (per-example rows) to compute probe AUC and verbalized AUC per (domain,format) cell
Columns:
  item_id: stable base-item id, shared across the 4 formats
  domain: arithmetic | capital
  format: surface format (f_symbolic/f_verbal/f_prose/f_colloq or f_equation/f_declare/f_invert/f_prose)
  statement_text: the rendered statement shown to the model
  ground_truth: bool, whether the statement is factually true
  model: HF model id
  tier: arithmetic difficulty tier (easy/medium/hard) or null for capital
  country: capital-domain country or null for arithmetic
  verbalized_judgment: TRUE | FALSE | parse_fail (model's explicit verdict)
  verbalized_confidence: int 0-100 or null (model's stated confidence)
  verbalized_score: float P(true) in [0,1] = conf/100 if TRUE else 1-conf/100; null on parse_fail
  verbalized_raw: first 300 chars of the model's raw judgment text (newlines->spaces)
  commit_prob: float, P("."|neutral prompt), training-free internal scalar
  commit_logprob: float, log of commit_prob
  eval_order: int, index of this row in the per-model processing order (REQUIRED by repro contract)
  act_row: int, row index into acts_mistral-7b-instruct-v0.3.npz arrays (alignment key)
