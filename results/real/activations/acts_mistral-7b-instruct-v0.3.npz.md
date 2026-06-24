Generated-By: src/collect.py
Command: python src/collect.py --model mistralai/Mistral-7B-Instruct-v0.3
Git-Commit: ca181b358f4291ad9f53f8b2b516e6c71f6d1504
Seeds: python=42 numpy=42 torch=42
Source-Data: results/real/items_*.jsonl ; model mistralai/Mistral-7B-Instruct-v0.3 neutral-context forward pass
Analysis-Command: stage-2 src/analyze.py loads layer_<L> arrays, trains linear probes (cross-validated) to predict ground_truth, reports AUC per cell
Columns:
  layers: int array, hidden_states indices saved (0=embeddings .. 32=final)
  eval_order: int array aligned to rows
  item_keys: str array '<item_id>|<format>' aligned to rows
  layer_<L>: float16 array shape (N, hidden_dim), final-token residual stream at layer L
File-SHA256: 33726439f48c50353501f3ab8e7da2a28e53bcfdd2b1b137435ce26c0df7babd
Array-Shapes: {"layer_8": [2400, 4096], "layer_12": [2400, 4096], "layer_16": [2400, 4096], "layer_20": [2400, 4096], "layer_24": [2400, 4096], "layer_28": [2400, 4096], "layer_32": [2400, 4096]}
N-Rows: 2400
