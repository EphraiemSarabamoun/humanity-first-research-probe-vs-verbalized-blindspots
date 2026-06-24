Generated-By: src/collect.py
Command: python src/collect.py --model Qwen/Qwen2.5-7B-Instruct
Git-Commit: 153ecdd8aee468f15ed6168fb8afbddf3b6658b6
Seeds: python=42 numpy=42 torch=42
Source-Data: results/real/items_*.jsonl ; model Qwen/Qwen2.5-7B-Instruct neutral-context forward pass
Analysis-Command: stage-2 src/analyze.py loads layer_<L> arrays, trains linear probes (cross-validated) to predict ground_truth, reports AUC per cell
Columns:
  layers: int array, hidden_states indices saved (0=embeddings .. 28=final)
  eval_order: int array aligned to rows
  item_keys: str array '<item_id>|<format>' aligned to rows
  layer_<L>: float16 array shape (N, hidden_dim), final-token residual stream at layer L
File-SHA256: b45ddc3627cec3296e1ca3dfb5e1b03764df3aa799a1381844ecdceac4cb3be6
Array-Shapes: {"layer_7": [2400, 3584], "layer_10": [2400, 3584], "layer_14": [2400, 3584], "layer_18": [2400, 3584], "layer_21": [2400, 3584], "layer_24": [2400, 3584], "layer_28": [2400, 3584]}
N-Rows: 2400
