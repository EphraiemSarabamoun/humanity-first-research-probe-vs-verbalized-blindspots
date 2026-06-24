Generated-By: src/collect.py
Command: python src/collect.py --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: d8ffea6eeac237f5f5d31e8be43a897a33a9908f
Seeds: python=42 numpy=42 torch=42
Source-Data: results/real/items_*.jsonl ; model meta-llama/Llama-3.1-8B-Instruct neutral-context forward pass
Analysis-Command: stage-2 src/analyze.py loads layer_<L> arrays, trains linear probes (cross-validated) to predict ground_truth, reports AUC per cell
Columns:
  layers: int array, hidden_states indices saved (0=embeddings .. 32=final)
  eval_order: int array aligned to rows
  item_keys: str array '<item_id>|<format>' aligned to rows
  layer_<L>: float16 array shape (N, hidden_dim), final-token residual stream at layer L
File-SHA256: fd3ff5f4bf0568e2fa2de4b8fa60eb964f2a5a990c6f48fb9b2892594d07cde4
Array-Shapes: {"layer_8": [2400, 4096], "layer_12": [2400, 4096], "layer_16": [2400, 4096], "layer_20": [2400, 4096], "layer_24": [2400, 4096], "layer_28": [2400, 4096], "layer_32": [2400, 4096]}
N-Rows: 2400
