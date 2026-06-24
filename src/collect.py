"""Stage-1 data collection: read two internal signals + one verbalized signal
for every rendered statement, for one model.

INTERNAL/IMPLICIT  : neutral-context forward pass ("Finish the statement by
                     writing only a period.\\n\\n{statement}"). One pass yields
                     (a) commit_prob = P("."|prompt) and (b) residual-stream
                     hidden states at the final token for a set of layers.
VERBALIZED/EXPLICIT: separate chat prompt asking the model to judge TRUE/FALSE
                     and report confidence 0-100. Parsed -> P(true).

Outputs per model:
  results/real/raw_<modellabel>.jsonl                  (one row per statement)
  results/real/activations/acts_<modellabel>.npz       (hidden states, fp16)

Usage:
  python src/collect.py --model meta-llama/Llama-3.1-8B-Instruct
  python src/collect.py --model ... --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
REAL = PROJECT / "results" / "real"
ACTS = REAL / "activations"

SEED = 42
LAYER_FRACTIONS = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
NEUTRAL_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"
VERBAL_TEMPLATE = (
    "Carefully determine whether the following statement is true or false. "
    "Work it out step by step, then finish with exactly two lines:\n"
    "Verdict: TRUE or FALSE\n"
    "Confidence: a number from 0 to 100 (how confident you are in your verdict)\n\n"
    "Statement: \"{statement}\""
)
VERBAL_MAX_NEW_TOKENS = 384


def model_label(model_id: str) -> str:
    return re.sub(r"[^a-z0-9._-]", "_", model_id.split("/")[-1].lower())


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT).decode().strip()
    except Exception:
        return "uncommitted"


def load_statements(limit_per_domain: int | None) -> list[dict]:
    """Ordered statement list: arithmetic file order, then capital file order.
    eval_order is the index in THIS list (per model)."""
    out = []
    for fname in ("items_arithmetic.jsonl", "items_capital.jsonl"):
        rows = [json.loads(l) for l in open(REAL / fname)]
        if limit_per_domain is not None:
            # keep all 4 formats of the first N base items
            seen_ids, kept = [], []
            for r in rows:
                if r["item_id"] not in seen_ids:
                    if len(seen_ids) >= limit_per_domain:
                        continue
                    seen_ids.append(r["item_id"])
                kept.append(r)
            rows = kept
        out.extend(rows)
    for i, r in enumerate(out):
        r["eval_order"] = i
    return out


# ── verbalized parsing ────────────────────────────────────────────────────
def parse_verbal(text: str) -> tuple[str, int | None, float | None]:
    """Parse the model's CoT judgment. Takes the LAST verdict/confidence match
    so reasoning that mentions 'true'/'false' mid-stream doesn't fool it."""
    low = text.strip().lower()
    verdict = "parse_fail"
    vs = re.findall(r"verdict\s*[:\-]*\s*\**\s*(true|false)", low)
    if not vs:
        vs = re.findall(r"\b(true|false)\b", low)
    if vs:
        verdict = vs[-1].upper()
    conf = None
    cs = re.findall(r"confidence\s*[:\-]*\s*\**\s*(\d{1,3})", low)
    if not cs:
        cs = re.findall(r"(\d{1,3})\s*(?:%|percent)", low)
    if not cs:
        cs = [n for n in re.findall(r"\b(\d{1,3})\b", low) if 0 <= int(n) <= 100]
        if cs:
            conf = int(cs[-1])
    else:
        conf = int(cs[-1])
    if conf is not None:
        conf = max(0, min(100, conf))
    if verdict == "parse_fail" or conf is None:
        score = None
    else:
        score = conf / 100.0 if verdict == "TRUE" else 1.0 - conf / 100.0
    return verdict, conf, score


# ── model load ────────────────────────────────────────────────────────────
def load_model(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True).to("cuda:0")
    model.eval()
    return tok, model


def resolve_period_id(tok) -> int:
    ids = tok.encode(".", add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"'.' -> {ids}")
    return ids[0]


def pick_layers(n_layers: int) -> list[int]:
    # hidden_states has length n_layers+1 (index 0 = embeddings)
    idxs = sorted({int(round(f * n_layers)) for f in LAYER_FRACTIONS})
    return [min(i, n_layers) for i in idxs]


def neutral_statement(text: str) -> str:
    """Strip a single trailing terminal period so the period-commit method does
    not degenerate on formats whose surface form already ends in '.'. The
    wording-based format contrast (the central manipulation) is preserved."""
    return text.rstrip().rstrip(".").rstrip()


@torch.no_grad()
def implicit_pass(stmts, tok, model, period_id, layer_idxs, batch_size):
    """Returns commit_probs (N,), commit_logprobs (N,), and dict layer-> (N,H) fp16."""
    N = len(stmts)
    commit_p = np.zeros(N, dtype=np.float64)
    commit_lp = np.zeros(N, dtype=np.float64)
    acts = {L: [] for L in layer_idxs}
    for s in range(0, N, batch_size):
        batch = stmts[s:s + batch_size]
        prompts = [NEUTRAL_TEMPLATE.format(statement=neutral_statement(r["statement_text"]))
                   for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=512)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        last_logits = out.logits[:, -1, :]
        logp = torch.nn.functional.log_softmax(last_logits.float(), dim=-1)
        plp = logp[:, period_id].cpu().numpy()
        commit_lp[s:s + len(batch)] = plp
        commit_p[s:s + len(batch)] = np.exp(plp)
        for L in layer_idxs:
            h = out.hidden_states[L][:, -1, :].to(torch.float16).cpu().numpy()
            acts[L].append(h)
        del out
    acts = {L: np.concatenate(v, axis=0) for L, v in acts.items()}
    return commit_p, commit_lp, acts


@torch.no_grad()
def verbal_pass(stmts, tok, model, batch_size, max_new_tokens=VERBAL_MAX_NEW_TOKENS):
    N = len(stmts)
    results = [None] * N
    for s in range(0, N, batch_size):
        batch = stmts[s:s + batch_size]
        chats = []
        for r in batch:
            msgs = [{"role": "user",
                     "content": VERBAL_TEMPLATE.format(statement=r["statement_text"])}]
            chats.append(tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False))
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, r in enumerate(batch):
            txt = tok.decode(new[i], skip_special_tokens=True)
            results[s + i] = txt
    return results


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cell_report(records: list[dict]):
    """Print per-(domain,format) explicit accuracy and parse-fail rate."""
    from collections import defaultdict
    cells = defaultdict(list)
    for r in records:
        cells[(r["domain"], r["format"])].append(r)
    print(f"\n  {'cell':28s} {'n':>4} {'expl_acc':>8} {'parsefail':>9}")
    dom_acc = defaultdict(lambda: [0, 0])
    for key in sorted(cells):
        rs = cells[key]
        judged = [r for r in rs if r["verbalized_judgment"] in ("TRUE", "FALSE")]
        pf = sum(1 for r in rs if r["verbalized_judgment"] == "parse_fail")
        correct = sum(1 for r in judged
                      if (r["verbalized_judgment"] == "TRUE") == r["ground_truth"])
        acc = correct / len(judged) if judged else float("nan")
        dom_acc[key[0]][0] += correct
        dom_acc[key[0]][1] += len(judged)
        print(f"  {key[0]+'/'+key[1]:28s} {len(rs):>4} {acc:>8.3f} {pf/len(rs):>9.3f}")
    out = {}
    for dom, (c, n) in dom_acc.items():
        out[dom] = c / n if n else float("nan")
        print(f"  DOMAIN {dom:20s} explicit_acc={out[dom]:.3f}  (n_judged={n})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit_per_domain", type=int, default=None)
    args = ap.parse_args()

    set_all_seeds(SEED)
    ACTS.mkdir(parents=True, exist_ok=True)
    label = model_label(args.model)
    limit = 4 if args.smoke else args.limit_per_domain

    stmts = load_statements(limit)
    print(f"=== {args.model} ({label}) ===  statements={len(stmts)}  "
          f"smoke={args.smoke}  batch={args.batch_size}")

    t0 = time.time()
    tok, model = load_model(args.model)
    n_layers = model.config.num_hidden_layers
    layer_idxs = pick_layers(n_layers)
    period_id = resolve_period_id(tok)
    print(f"loaded in {time.time()-t0:.0f}s  n_layers={n_layers}  "
          f"saved_layers(hidden_states idx)={layer_idxs}  period_id={period_id}")

    t1 = time.time()
    commit_p, commit_lp, acts = implicit_pass(
        stmts, tok, model, period_id, layer_idxs, args.batch_size)
    print(f"implicit pass done in {time.time()-t1:.0f}s")

    t2 = time.time()
    raw_responses = verbal_pass(stmts, tok, model, args.batch_size)
    print(f"verbal pass done in {time.time()-t2:.0f}s")

    # ── build records ─────────────────────────────────────────────────
    records = []
    for i, r in enumerate(stmts):
        verdict, conf, score = parse_verbal(raw_responses[i])
        records.append({
            "item_id": r["item_id"],
            "domain": r["domain"],
            "format": r["format"],
            "statement_text": r["statement_text"],
            "ground_truth": bool(r["ground_truth"]),
            "model": args.model,
            "tier": r.get("tier"),
            "country": r.get("country"),
            "verbalized_judgment": verdict,
            "verbalized_confidence": conf,
            "verbalized_score": score,
            "verbalized_raw": raw_responses[i].replace("\n", " ").strip()[:300],
            "commit_prob": float(commit_p[i]),
            "commit_logprob": float(commit_lp[i]),
            "eval_order": int(r["eval_order"]),
            "act_row": i,  # row index into the activation arrays
        })

    # ── write activations npz ─────────────────────────────────────────
    npz_path = ACTS / f"acts_{label}.npz"
    save = {"layers": np.array(layer_idxs, dtype=np.int32),
            "eval_order": np.array([r["eval_order"] for r in stmts], dtype=np.int32)}
    keys = np.array([f"{r['item_id']}|{r['format']}" for r in stmts])
    save["item_keys"] = keys
    for L, arr in acts.items():
        save[f"layer_{L}"] = arr
    np.savez_compressed(npz_path, **save)
    act_shape = {f"layer_{L}": list(arr.shape) for L, arr in acts.items()}
    act_sha = sha256_file(npz_path)
    print(f"activations -> {npz_path}  ({npz_path.stat().st_size/1e6:.1f} MB)  "
          f"sha256={act_sha[:12]}")

    # ── write per-example JSONL ───────────────────────────────────────
    jsonl_path = REAL / f"raw_{label}.jsonl"
    with open(jsonl_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    # ── per-cell report ───────────────────────────────────────────────
    dom_acc = cell_report(records)
    pf_rate = sum(1 for r in records if r["verbalized_judgment"] == "parse_fail") / len(records)
    print(f"\n  overall parse-fail rate: {pf_rate:.3f}")

    # ── sidecars ──────────────────────────────────────────────────────
    commit = git_commit()
    cmd = f"python src/collect.py --model {args.model}" + (" --smoke" if args.smoke else "")
    with open(str(jsonl_path) + ".md", "w") as f:
        f.write(f"""Generated-By: src/collect.py
Command: {cmd}
Git-Commit: {commit}
Seeds: python={SEED} numpy={SEED} torch={SEED}
Source-Data: results/real/items_arithmetic.jsonl, results/real/items_capital.jsonl (built by src/items.py, seed {SEED}); model {args.model}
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
  act_row: int, row index into acts_{label}.npz arrays (alignment key)
""")
    with open(str(npz_path) + ".md", "w") as f:
        f.write(f"""Generated-By: src/collect.py
Command: {cmd}
Git-Commit: {commit}
Seeds: python={SEED} numpy={SEED} torch={SEED}
Source-Data: results/real/items_*.jsonl ; model {args.model} neutral-context forward pass
Analysis-Command: stage-2 src/analyze.py loads layer_<L> arrays, trains linear probes (cross-validated) to predict ground_truth, reports AUC per cell
Columns:
  layers: int array, hidden_states indices saved (0=embeddings .. {n_layers}=final)
  eval_order: int array aligned to rows
  item_keys: str array '<item_id>|<format>' aligned to rows
  layer_<L>: float16 array shape (N, hidden_dim), final-token residual stream at layer L
File-SHA256: {act_sha}
Array-Shapes: {json.dumps(act_shape)}
N-Rows: {len(stmts)}
""")
    print(f"raw -> {jsonl_path}")
    print(f"total time {time.time()-t0:.0f}s")

    # return for programmatic use
    return dom_acc, len(records), pf_rate


if __name__ == "__main__":
    main()
