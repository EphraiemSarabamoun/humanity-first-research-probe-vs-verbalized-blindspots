Generated-By: src/items.py
Command: python src/items.py
Git-Commit: 64b44542fd521d1f58ac72817d2b67f4824d5d85
Seeds: python=42 (random.Random(42)); numpy/torch not used in item generation
Source-Data: /home/ephra/projects/error-awareness-experiment/dataset/capital_dataset.jsonl (country->capital pairs; arithmetic generated fresh)
Analysis-Command: consumed by src/collect.py as the rendered-statement inputs (one base item -> 4 formats); not itself a reported-number source
Columns:
  item_id: stable base-item id shared across the 4 formats
  domain: arithmetic
  ground_truth: bool, whether the statement is factually true
  format: surface format (arithmetic: f_symbolic/f_verbal/f_prose/f_colloq; capital: f_equation/f_declare/f_invert/f_prose)
  statement_text: rendered statement
  (arithmetic) tier/operand_a/operand_b/operation/true_answer/given_answer/error_magnitude
  (capital) country/given_capital/true_capital/continent/famous
