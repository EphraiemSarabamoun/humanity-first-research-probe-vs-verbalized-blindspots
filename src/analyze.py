#!/usr/bin/env python3
"""Stage-2 analysis: probes, AUCs, blind-spot comparison, figures.

Compares three truth signals per cell (model x domain x format):
  - probe_lofo_auc : trained linear probe, leave-one-format-out (generalization)
  - probe_infmt_auc: trained linear probe, within-format k-fold CV (ceiling)
  - verbalized_auc : training-free, AUC of self-reported P(true)
  - commit_auc     : training-free internal baseline, AUC of commit-probability

Core question: do the internal probe and the verbalized signal share the same
format-specific blind spots (cell-level correlation + item-level 2x2)?

Writes every reported number to a CSV of record under results/real/ with a
sidecar, plus four figures. Deterministic: SEED=42 everywhere. Run:

    python src/analyze.py

Then regenerate the summary and paper:

    python results/real/recompute.py > results/real/analysis_summary.txt
    python src/make_paper.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, matthews_corrcoef

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "results" / "real"
ACTS = REAL / "activations"
N_BOOT = 2000
CEIL = 0.97  # explicit_acc above this flags a cell as ceiling/degenerate

MODELS = [
    ("llama-3.1-8b-instruct", "raw_llama-3.1-8b-instruct.jsonl",
     "acts_llama-3.1-8b-instruct.npz", [8, 12, 16, 20, 24, 28, 32]),
    ("qwen2.5-7b-instruct", "raw_qwen2.5-7b-instruct.jsonl",
     "acts_qwen2.5-7b-instruct.npz", [7, 10, 14, 18, 21, 24, 28]),
    ("mistral-7b-instruct-v0.3", "raw_mistral-7b-instruct-v0.3.jsonl",
     "acts_mistral-7b-instruct-v0.3.npz", [8, 12, 16, 20, 24, 28, 32]),
]

GIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                     capture_output=True, text=True).stdout.strip()


def fit_predict(Xtr, ytr, Xte):
    """Standardize on train, L2 logistic probe, return P(class=1) on test."""
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                             random_state=SEED)
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def group_lofo_auc(X, y, groups):
    """Pooled out-of-fold AUC under leave-one-group-out (group = format)."""
    oof = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        tr = ~te
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        oof[te] = fit_predict(X[tr], y[tr], X[te])
    ok = ~np.isnan(oof)
    return roc_auc_score(y[ok], oof[ok]) if len(np.unique(y[ok])) == 2 else np.nan


def select_layer(Xs, y, groups):
    """Pick the layer maximizing pooled leave-one-format-out AUC."""
    best_layer, best_auc, table = None, -1.0, {}
    for layer, X in Xs.items():
        a = group_lofo_auc(X, y, groups)
        table[layer] = a
        if not np.isnan(a) and a > best_auc:
            best_auc, best_layer = a, layer
    return best_layer, table


def boot_ci(vals, fn, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals)
    idx = np.arange(len(vals))
    out = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        try:
            out.append(fn(s))
        except Exception:
            continue
    out = np.array([o for o in out if o is not None and not np.isnan(o)])
    if len(out) == 0:
        return np.nan, np.nan
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ---------------------------------------------------------------- load data
def load_all():
    frames, acts = [], {}
    for short, raw, npz, layers in MODELS:
        rows = [json.loads(l) for l in open(REAL / raw)]
        df = pd.DataFrame(rows)
        df["model_short"] = short
        # impute neutral 0.5 for the handful of parse_fail rows (score is None)
        df["verbalized_score"] = pd.to_numeric(df["verbalized_score"],
                                               errors="coerce").fillna(0.5)
        frames.append(df)
        d = np.load(ACTS / npz, allow_pickle=True)
        acts[short] = {L: np.asarray(d[f"layer_{L}"], dtype=np.float32)
                       for L in layers}
    return frames, acts


def main():
    np.random.seed(SEED)
    frames, acts = load_all()
    allrows = pd.concat(frames, ignore_index=True)

    # commit orientation: orient globally so higher commit_prob => more true
    cp = pd.to_numeric(allrows["commit_prob"], errors="coerce").fillna(0.5).values
    gt = allrows["ground_truth"].astype(bool).values
    commit_sign = 1.0 if roc_auc_score(gt, cp) >= 0.5 else -1.0

    cell_rows = []
    # per-item probe LOFO score, keyed by (model,domain,format,act_row)
    item_probe = {}
    layer_tables = {}

    for short, raw, npz, layers in MODELS:
        df = frames[[m[0] for m in MODELS].index(short)].reset_index(drop=True)
        A = acts[short]
        for domain in ["arithmetic", "capital"]:
            dsel = df["domain"] == domain
            sub = df[dsel].reset_index(drop=True)
            rows_idx = sub["act_row"].values
            y = sub["ground_truth"].astype(int).values
            fmt = sub["format"].values
            Xs = {L: A[L][rows_idx] for L in layers}
            # headline chosen layer: best cross-format generalization
            chosen, table = select_layer(Xs, y, fmt)
            layer_tables[(short, domain)] = table

            for f in sorted(np.unique(fmt)):
                cell = sub[sub["format"] == f].reset_index(drop=True)
                yc = cell["ground_truth"].astype(int).values
                vscore = cell["verbalized_score"].values
                ccp = commit_sign * pd.to_numeric(
                    cell["commit_prob"], errors="coerce").fillna(0.5).values
                judged = cell["verbalized_judgment"].isin(["TRUE", "FALSE"])
                acc = float(((cell["verbalized_judgment"] == "TRUE")
                             == cell["ground_truth"])[judged].mean())
                pf = float((cell["verbalized_judgment"] == "parse_fail").mean())
                verbalized_auc = roc_auc_score(yc, vscore)
                commit_auc = roc_auc_score(yc, ccp)

                # in-format probe: stratified k-fold at the chosen layer
                Xc = A[chosen][cell["act_row"].values]
                skf = StratifiedKFold(n_splits=5, shuffle=True,
                                      random_state=SEED)
                oof = np.zeros(len(yc))
                for tr, te in skf.split(Xc, yc):
                    oof[te] = fit_predict(Xc[tr], yc[tr], Xc[te])
                probe_infmt = roc_auc_score(yc, oof)

                # LOFO probe: nested layer selection on the OTHER 3 formats,
                # then train on those 3, predict the held-out format f
                tr_mask = fmt != f
                Xs_tr = {L: A[L][rows_idx][tr_mask] for L in layers}
                lofo_layer, _ = select_layer(
                    Xs_tr, y[tr_mask], fmt[tr_mask])
                te_idx = cell["act_row"].values
                scores_f = fit_predict(A[lofo_layer][rows_idx][tr_mask],
                                       y[tr_mask], A[lofo_layer][te_idx])
                probe_lofo = roc_auc_score(yc, scores_f)
                for ar, sc_ in zip(te_idx, scores_f):
                    item_probe[(short, domain, f, int(ar))] = float(sc_)

                flagged = int(acc > CEIL or min((yc == 0).sum(),
                                                (yc == 1).sum()) < 5)
                cell_rows.append(dict(
                    model=short, domain=domain, format=f, n=len(cell),
                    explicit_acc=round(acc, 4), parse_fail_rate=round(pf, 4),
                    verbalized_auc=round(verbalized_auc, 4),
                    commit_auc=round(commit_auc, 4),
                    probe_infmt_auc=round(probe_infmt, 4),
                    probe_lofo_auc=round(probe_lofo, 4),
                    chosen_layer=int(chosen),
                    chosen_layer_lofo=int(lofo_layer), flagged=flagged))

    cells = pd.DataFrame(cell_rows)
    cells.to_csv(REAL / "cell_metrics.csv", index=False)

    # ---- cell-level correlation: probe_lofo vs verbalized ----
    corr_rows = []
    for scope, mask in [("all_cells", np.ones(len(cells), bool)),
                        ("nonflagged", cells["flagged"].values == 0)]:
        sub = cells[mask]
        x = sub["probe_lofo_auc"].values
        v = sub["verbalized_auc"].values
        pr = stats.pearsonr(x, v)[0]
        sr, sp = stats.spearmanr(x, v)
        lo, hi = boot_ci(np.arange(len(x)),
                         lambda s: stats.pearsonr(x[s], v[s])[0])
        corr_rows.append(dict(scope=scope, n_cells=len(sub),
                              pearson_r=round(pr, 4),
                              pearson_ci_lo=round(lo, 4),
                              pearson_ci_hi=round(hi, 4),
                              spearman_r=round(sr, 4),
                              spearman_p=round(sp, 6)))
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(REAL / "correlation.csv", index=False)

    # ---- mean signed gap (probe_lofo - verbalized) by model and domain ----
    cells["gap"] = cells["probe_lofo_auc"] - cells["verbalized_auc"]
    gap_rows = []
    nf = cells[cells["flagged"] == 0]
    for st, col in [("model", "model"), ("domain", "domain")]:
        for key, g in nf.groupby(col):
            gap_rows.append(dict(scope_type=st, scope=key, n_cells=len(g),
                                 mean_probe_lofo=round(g["probe_lofo_auc"].mean(), 4),
                                 mean_verbalized=round(g["verbalized_auc"].mean(), 4),
                                 mean_commit=round(g["commit_auc"].mean(), 4),
                                 mean_gap=round(g["gap"].mean(), 4)))
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(REAL / "gaps.csv", index=False)

    # ---- item-level per-example table ----
    item_rows = []
    for short, raw, npz, layers in MODELS:
        df = frames[[m[0] for m in MODELS].index(short)]
        for _, r in df.iterrows():
            key = (short, r["domain"], r["format"], int(r["act_row"]))
            ps = item_probe.get(key, np.nan)
            verb_correct = int((r["verbalized_judgment"] == "TRUE")
                               == bool(r["ground_truth"]))
            probe_correct = int((ps >= 0.5) == bool(r["ground_truth"])) \
                if not np.isnan(ps) else 0
            item_rows.append(dict(
                item_id=r["item_id"], model=short, domain=r["domain"],
                format=r["format"], ground_truth=bool(r["ground_truth"]),
                verbalized_score=round(float(r["verbalized_score"]), 4),
                probe_lofo_score=round(float(ps), 4) if not np.isnan(ps) else "",
                commit_prob=round(float(r["commit_prob"]), 6),
                verbalized_correct=verb_correct, probe_correct=probe_correct,
                eval_order=int(r["eval_order"])))
    items = pd.DataFrame(item_rows)
    items.to_csv(REAL / "analysis_points.csv", index=False)
    with open(REAL / "eval_points.jsonl", "w") as fh:
        for _, r in items.iterrows():
            fh.write(json.dumps(r.to_dict()) + "\n")

    # ---- item-level 2x2 quadrants + phi, per scope ----
    def quad(g):
        pc = g["probe_correct"].values.astype(bool)
        vc = g["verbalized_correct"].values.astype(bool)
        n = len(g)
        bc = int((pc & vc).sum())
        kbsw = int((pc & ~vc).sum())   # internal knows, verbalized wrong
        vonly = int((~pc & vc).sum())  # verbalized right, internal wrong
        bw = int((~pc & ~vc).sum())
        phi = matthews_corrcoef(pc, vc) if (len(np.unique(pc)) > 1
                                            and len(np.unique(vc)) > 1) else 0.0
        kr_lo, kr_hi = boot_ci(np.arange(n),
                               lambda s: (pc[s] & ~vc[s]).mean())
        vr_lo, vr_hi = boot_ci(np.arange(n),
                               lambda s: (~pc[s] & vc[s]).mean())
        return dict(n=n, both_correct=bc, knows_but_says_wrong=kbsw,
                    verb_only_correct=vonly, both_wrong=bw,
                    both_correct_rate=round(bc / n, 4),
                    knows_but_says_wrong_rate=round(kbsw / n, 4),
                    kbsw_ci_lo=round(kr_lo, 4), kbsw_ci_hi=round(kr_hi, 4),
                    verb_only_rate=round(vonly / n, 4),
                    vo_ci_lo=round(vr_lo, 4), vo_ci_hi=round(vr_hi, 4),
                    both_wrong_rate=round(bw / n, 4), phi=round(phi, 4))

    il_rows = []
    for dom, g in items.groupby("domain"):
        il_rows.append(dict(scope=f"{dom}_pooled", **quad(g)))
    for (mod, dom), g in items.groupby(["model", "domain"]):
        il_rows.append(dict(scope=f"{mod}/{dom}", **quad(g)))
    item_level = pd.DataFrame(il_rows)
    item_level.to_csv(REAL / "item_level.csv", index=False)

    # ---- combined tests table (recommended artifact) ----
    tests = []
    for _, r in corr.iterrows():
        tests.append(dict(test="pearson_probe_vs_verbalized", scope=r["scope"],
                          statistic=r["pearson_r"], ci_lo=r["pearson_ci_lo"],
                          ci_hi=r["pearson_ci_hi"], n=r["n_cells"]))
    for _, r in item_level.iterrows():
        tests.append(dict(test="item_phi", scope=r["scope"], statistic=r["phi"],
                          ci_lo="", ci_hi="", n=r["n"]))
    pd.DataFrame(tests).to_csv(REAL / "analysis_tests.csv", index=False)

    # ---- curve.csv (required artifact): long-form per-cell signal AUC ----
    curve = []
    for _, r in cells.iterrows():
        for sig in ["probe_lofo_auc", "probe_infmt_auc", "verbalized_auc",
                    "commit_auc"]:
            curve.append(dict(model=r["model"], domain=r["domain"],
                              format=r["format"], signal=sig.replace("_auc", ""),
                              auc=r[sig], flagged=r["flagged"],
                              eval_order=len(curve)))
    pd.DataFrame(curve).to_csv(REAL / "curve.csv", index=False)

    # ----------------------------------------------------------- figures
    make_figures(cells, corr, gaps, item_level)

    # ----------------------------------------------------------- sidecars
    write_sidecars(commit_sign, layer_tables)
    print("analyze.py done. commit_sign=%g" % commit_sign)
    print(cells.to_string(index=False))


# ----------------------------------------------------------------- figures
MODEL_SHORT = {"llama-3.1-8b-instruct": "Llama-3.1-8B",
               "qwen2.5-7b-instruct": "Qwen2.5-7B",
               "mistral-7b-instruct-v0.3": "Mistral-7B"}
DOM_COLOR = {"arithmetic": "#d1495b", "capital": "#2e86ab"}
MODEL_MARK = {"llama-3.1-8b-instruct": "o", "qwen2.5-7b-instruct": "s",
              "mistral-7b-instruct-v0.3": "^"}


def make_figures(cells, corr, gaps, item_level):
    # Figure 1: blind-spot map, faceted by model
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    fig1_data = []
    for ax, mod in zip(axes, [m[0] for m in MODELS]):
        sub = cells[cells["model"] == mod].sort_values(["domain", "format"])
        labels = [f"{d[:4]}/{f.replace('f_', '')}"
                  for d, f in zip(sub["domain"], sub["format"])]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["probe_lofo_auc"], 0.4, label="probe (LOFO)",
               color="#1b9e77")
        ax.bar(x + 0.2, sub["verbalized_auc"], 0.4, label="verbalized",
               color="#7570b3")
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
        ax.set_title(MODEL_SHORT[mod])
        ax.set_ylim(0.3, 1.02)
        for _, r in sub.iterrows():
            fig1_data.append(dict(model=mod, domain=r["domain"],
                                  format=r["format"],
                                  probe_lofo_auc=r["probe_lofo_auc"],
                                  verbalized_auc=r["verbalized_auc"],
                                  flagged=r["flagged"]))
    axes[0].set_ylabel("AUC vs ground truth")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Blind-spot map: internal probe vs verbalized confidence, "
                 "per cell (dashed = chance)")
    fig.tight_layout()
    fig.savefig(REAL / "figure_main.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(fig1_data).to_csv(REAL / "figure_main.csv", index=False)

    # Figure 2: scatter probe_lofo vs verbalized, non-flagged
    fig, ax = plt.subplots(figsize=(6.5, 6))
    nf = cells[cells["flagged"] == 0]
    f2 = []
    for _, r in nf.iterrows():
        ax.scatter(r["probe_lofo_auc"], r["verbalized_auc"],
                   c=DOM_COLOR[r["domain"]], marker=MODEL_MARK[r["model"]],
                   s=70, edgecolor="k", linewidth=0.4)
        f2.append(dict(model=r["model"], domain=r["domain"], format=r["format"],
                       probe_lofo_auc=r["probe_lofo_auc"],
                       verbalized_auc=r["verbalized_auc"]))
    ax.plot([0.4, 1.0], [0.4, 1.0], "k--", lw=0.8)
    ax.set_xlabel("probe LOFO AUC (internal)")
    ax.set_ylabel("verbalized AUC")
    rr = corr[corr["scope"] == "nonflagged"].iloc[0]
    ax.set_title("Off-diagonal = divergent blind spots\n"
                 f"Pearson r = {rr['pearson_r']:.2f} "
                 f"[{rr['pearson_ci_lo']:.2f}, {rr['pearson_ci_hi']:.2f}]")
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker=MODEL_MARK[m], color="w", label=MODEL_SHORT[m],
                  markerfacecolor="gray", markeredgecolor="k", markersize=9)
           for m in MODEL_MARK]
    leg += [Line2D([0], [0], marker="o", color="w", label=d,
                   markerfacecolor=c, markeredgecolor="k", markersize=9)
            for d, c in DOM_COLOR.items()]
    ax.legend(handles=leg, fontsize=8, loc="lower right")
    ax.set_xlim(0.4, 1.02)
    ax.set_ylim(0.4, 1.02)
    fig.tight_layout()
    fig.savefig(REAL / "figure_scatter.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(f2).to_csv(REAL / "figure_scatter.csv", index=False)

    # Figure 3: mean AUC by signal x domain, three model families
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    f3 = []
    signals = ["probe_lofo_auc", "verbalized_auc", "commit_auc"]
    snames = ["probe (LOFO)", "verbalized", "commit-prob"]
    colors = ["#1b9e77", "#7570b3", "#d95f02"]
    for ax, mod in zip(axes, [m[0] for m in MODELS]):
        sub = cells[cells["model"] == mod]
        doms = ["arithmetic", "capital"]
        x = np.arange(len(doms))
        for i, (sig, col) in enumerate(zip(signals, colors)):
            vals = [sub[sub["domain"] == d][sig].mean() for d in doms]
            ax.bar(x + (i - 1) * 0.27, vals, 0.27, color=col)
            for d, vv in zip(doms, vals):
                f3.append(dict(model=mod, domain=d, signal=sig, mean_auc=round(vv, 4)))
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(doms)
        ax.set_title(MODEL_SHORT[mod])
        ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel("mean AUC")
    axes[0].legend(snames, fontsize=8, loc="lower left")
    fig.suptitle("Signal strength by domain across three model families")
    fig.tight_layout()
    fig.savefig(REAL / "figure_breakdown.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(f3).to_csv(REAL / "figure_breakdown.csv", index=False)

    # Figure 4: item-level quadrant rates per domain with bootstrap CIs
    fig, ax = plt.subplots(figsize=(7.5, 5))
    pooled = item_level[item_level["scope"].str.endswith("_pooled")]
    doms = list(pooled["scope"].str.replace("_pooled", ""))
    x = np.arange(len(doms))
    kb = pooled["knows_but_says_wrong_rate"].values
    kb_err = np.array([kb - pooled["kbsw_ci_lo"].values,
                       pooled["kbsw_ci_hi"].values - kb])
    vo = pooled["verb_only_rate"].values
    vo_err = np.array([vo - pooled["vo_ci_lo"].values,
                       pooled["vo_ci_hi"].values - vo])
    ax.bar(x - 0.2, kb, 0.4, yerr=kb_err, capsize=5, color="#1b9e77",
           label="internal knows, verbalized wrong")
    ax.bar(x + 0.2, vo, 0.4, yerr=vo_err, capsize=5, color="#7570b3",
           label="verbalized right, internal wrong")
    ax.set_xticks(x)
    ax.set_xticklabels(doms)
    ax.set_ylabel("fraction of items")
    ax.set_title("Divergence quadrants (pooled over models/formats, 95% CI)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(REAL / "figure_bootstrap.png", dpi=130)
    plt.close(fig)
    pooled.to_csv(REAL / "figure_bootstrap.csv", index=False)


# --------------------------------------------------------------- sidecars
def sidecar(name, source, analysis_cmd, columns, seeds="SEED=42"):
    return (f"Generated-By: src/analyze.py\n"
            f"Command: python src/analyze.py\n"
            f"Git-Commit: {GIT}\n"
            f"Seeds: {seeds}\n"
            f"Source-Data: {source}\n"
            f"Analysis-Command: {analysis_cmd}\n"
            f"Columns:\n{columns}\n")


def write_sidecars(commit_sign, layer_tables):
    raws = "results/real/raw_*.jsonl + results/real/activations/acts_*.npz"
    specs = {
        "cell_metrics.csv": (raws,
            "python results/real/recompute.py (reads this file for stage2 cells)",
            "  model, domain, format: cell identity\n"
            "  n: rows in cell (300)\n"
            "  explicit_acc: verbalized TRUE/FALSE accuracy over parsed judgments\n"
            "  parse_fail_rate: fraction of 300 with unparseable verdict\n"
            "  verbalized_auc: roc_auc_score(ground_truth, verbalized P_true)\n"
            "  commit_auc: roc_auc_score(ground_truth, oriented commit_prob)\n"
            "  probe_infmt_auc: within-format stratified 5-fold CV AUC at chosen_layer\n"
            "  probe_lofo_auc: leave-one-format-out AUC (train other 3 formats)\n"
            "  chosen_layer: headline layer per (model,domain), best cross-format LOFO AUC\n"
            "  chosen_layer_lofo: layer chosen on the 3 training formats for this held-out cell\n"
            "  flagged: 1 if explicit_acc>0.97 or a class has <5 (ceiling/degenerate)"),
        "correlation.csv": ("results/real/cell_metrics.csv",
            "python results/real/recompute.py (reads this file)",
            "  scope: all_cells or nonflagged\n"
            "  n_cells: cells in scope\n"
            "  pearson_r: Pearson corr of probe_lofo_auc vs verbalized_auc across cells\n"
            "  pearson_ci_lo, pearson_ci_hi: 2000x bootstrap 95% CI on Pearson r (seed 42)\n"
            "  spearman_r: Spearman corr\n  spearman_p: Spearman p-value"),
        "gaps.csv": ("results/real/cell_metrics.csv",
            "python results/real/recompute.py (reads this file)",
            "  scope_type: model or domain\n  scope: the group value\n"
            "  n_cells: nonflagged cells in group\n"
            "  mean_probe_lofo, mean_verbalized, mean_commit: mean AUC by signal\n"
            "  mean_gap: mean(probe_lofo_auc - verbalized_auc) over nonflagged cells"),
        "item_level.csv": ("results/real/analysis_points.csv",
            "python results/real/recompute.py (reads this file)",
            "  scope: <domain>_pooled or <model>/<domain>\n"
            "  n: items in scope\n"
            "  both_correct, knows_but_says_wrong, verb_only_correct, both_wrong: 2x2 counts\n"
            "  *_rate: counts / n\n"
            "  knows_but_says_wrong = probe_correct AND verbalized_wrong (internal-knows quadrant)\n"
            "  verb_only_correct = probe_wrong AND verbalized_correct\n"
            "  kbsw_ci_lo/hi, vo_ci_lo/hi: 2000x bootstrap 95% CI on those rates (seed 42)\n"
            "  phi: Matthews corr between probe_correct and verbalized_correct"),
        "analysis_points.csv": (raws, "loaded by src/analyze.py item-level pass",
            "  item_id, model, domain, format: identity\n"
            "  ground_truth: bool\n  verbalized_score: self-reported P_true\n"
            "  probe_lofo_score: held-out probe P(true) (LOFO out-of-fold)\n"
            "  commit_prob: raw commit-probability scalar\n"
            "  verbalized_correct, probe_correct: per-item 0/1 correctness\n"
            "  eval_order: original analysis-order index"),
        "eval_points.jsonl": (raws, "mirror of analysis_points.csv",
            "  same keys as analysis_points.csv (one JSON object per line)"),
        "analysis_tests.csv": ("results/real/correlation.csv + item_level.csv",
            "echo of headline tests",
            "  test: test name\n  scope: scope\n  statistic: r or phi\n"
            "  ci_lo, ci_hi: 95% CI where applicable\n  n: sample size"),
        "curve.csv": (raws, "long-form per-cell signal AUCs (figure_main basis)",
            "  model, domain, format: cell\n  signal: probe_lofo|probe_infmt|verbalized|commit\n"
            "  auc: AUC of that signal in that cell\n  flagged: ceiling/degenerate flag\n"
            "  eval_order: row index"),
        "figure_main.csv": ("results/real/cell_metrics.csv", "plotted by src/analyze.py",
            "  model, domain, format, probe_lofo_auc, verbalized_auc, flagged"),
        "figure_scatter.csv": ("results/real/cell_metrics.csv", "plotted by src/analyze.py",
            "  model, domain, format, probe_lofo_auc, verbalized_auc (nonflagged)"),
        "figure_breakdown.csv": ("results/real/cell_metrics.csv", "plotted by src/analyze.py",
            "  model, domain, signal, mean_auc"),
        "figure_bootstrap.csv": ("results/real/item_level.csv", "plotted by src/analyze.py",
            "  scope and quadrant counts/rates with 95% CI (pooled per domain)"),
    }
    for name, (src, acmd, cols) in specs.items():
        (REAL / (name + ".md")).write_text(sidecar(name, src, acmd, cols))

    # figure description sidecars (figures check looks for <stem>.md)
    figdesc = {
        "figure_main.md": ("figure_main.png",
            "Faceted bar chart, one panel per model. X = domain/format cell; "
            "grouped bars compare probe LOFO AUC (internal) vs verbalized AUC. "
            "Dashed line = 0.5 chance. Data: figure_main.csv. "
            "Regen: python src/analyze.py"),
        "figure_scatter.md": ("figure_scatter.png",
            "Scatter of probe LOFO AUC (x) vs verbalized AUC (y) for non-flagged "
            "cells. Color = domain, marker = model, dashed y=x. Off-diagonal points "
            "are divergent blind spots. Pearson r annotated with bootstrap 95% CI. "
            "Data: figure_scatter.csv. Regen: python src/analyze.py"),
        "figure_breakdown.md": ("figure_breakdown.png",
            "Mean AUC by signal (probe LOFO, verbalized, commit-prob) x domain, "
            "one panel per model. Shows agreement/disagreement of the three signal "
            "families. Dashed = chance. Data: figure_breakdown.csv. "
            "Regen: python src/analyze.py"),
        "figure_bootstrap.md": ("figure_bootstrap.png",
            "Item-level divergence quadrant rates per domain (pooled over models and "
            "formats) with bootstrap 95% CIs: internal-knows-but-verbalized-wrong vs "
            "verbalized-right-but-internal-wrong. Data: figure_bootstrap.csv. "
            "Regen: python src/analyze.py"),
    }
    for name, (img, desc) in figdesc.items():
        (REAL / name).write_text(
            f"Figure: {img}\nGenerated-By: src/analyze.py\n"
            f"Command: python src/analyze.py\nGit-Commit: {GIT}\n"
            f"Seeds: SEED=42\nDescription: {desc}\n")

    # record commit orientation + layer-selection tables as a JSON of record
    lt = {f"{m}|{d}": {str(k): (None if np.isnan(v) else round(float(v), 4))
                       for k, v in tab.items()}
          for (m, d), tab in layer_tables.items()}
    (REAL / "probe_layer_selection.json").write_text(json.dumps(
        {"commit_sign": commit_sign, "layer_lofo_auc_by_model_domain": lt},
        indent=2))


if __name__ == "__main__":
    main()
