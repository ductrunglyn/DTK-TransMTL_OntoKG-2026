"""Paired bootstrap test between two models evaluated on the same test set.

Documents are resampled with replacement B times; each resample uses the same document
indices for both models (Koehn, 2004).

Metrics:
  - Keyphrase F1 : micro-averaged, as in evaluate_keyphrase_lists
  - ROUGE-1/2/L  : mean F-measure over the documents

Input : two .pkl files written by main.py --stage test --dump-preds
Output: mean difference, 95% confidence interval and two-sided p-value of each metric

Usage:
  python OntoKG/bootstrap_significance.py \
      --a Results_Score/preds_full.pkl --b Results_Score/preds_base.pkl \
      --name-a Full --name-b Baseline --n-boot 10000
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transmtl.evaluation import normalize_phrase  # noqa: E402


def load(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["records"]


def per_doc_counts(records):
    """Per-document arrays: n_pred, n_gold, n_match, r1, r2, rl."""
    npred, ngold, nmatch, r1, r2, rl = [], [], [], [], [], []
    for r in records:
        ps = {normalize_phrase(x) for x in r["pred_kws"]}
        gs = {normalize_phrase(x) for x in r["gold_kws"]}
        npred.append(len(ps)); ngold.append(len(gs)); nmatch.append(len(ps & gs))
        r1.append(r["r1"]); r2.append(r["r2"]); rl.append(r["rl"])
    return {k: np.asarray(v, dtype=np.float64) for k, v in
            dict(npred=npred, ngold=ngold, nmatch=nmatch, r1=r1, r2=r2, rl=rl).items()}


def f1_from_counts(npred, ngold, nmatch, idx):
    tp = nmatch[idx].sum(); pc = npred[idx].sum(); tc = ngold[idx].sum()
    p = tp / pc if pc > 0 else 0.0
    r = tp / tc if tc > 0 else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def bootstrap(A, B, n_boot, seed):
    N = len(A["r1"])
    assert len(B["r1"]) == N, (
        f"The files have different sizes ({N} vs {len(B['r1'])}): use the same test set!")
    rng = np.random.default_rng(seed)

    # Scores on the full test set
    full = np.arange(N)
    base = {
        "Key F1": (f1_from_counts(A["npred"], A["ngold"], A["nmatch"], full),
                   f1_from_counts(B["npred"], B["ngold"], B["nmatch"], full)),
        "ROUGE-1": (A["r1"].mean(), B["r1"].mean()),
        "ROUGE-2": (A["r2"].mean(), B["r2"].mean()),
        "ROUGE-L": (A["rl"].mean(), B["rl"].mean()),
    }

    diffs = {k: np.empty(n_boot) for k in base}
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)  # same resample for A and B (paired)
        diffs["Key F1"][b] = (f1_from_counts(A["npred"], A["ngold"], A["nmatch"], idx)
                              - f1_from_counts(B["npred"], B["ngold"], B["nmatch"], idx))
        diffs["ROUGE-1"][b] = A["r1"][idx].mean() - B["r1"][idx].mean()
        diffs["ROUGE-2"][b] = A["r2"][idx].mean() - B["r2"][idx].mean()
        diffs["ROUGE-L"][b] = A["rl"][idx].mean() - B["rl"][idx].mean()
    return base, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="dump .pkl model A")
    ap.add_argument("--b", required=True, help="dump .pkl model B")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="write the report to a .txt file")
    args = ap.parse_args()

    A = per_doc_counts(load(args.a))
    B = per_doc_counts(load(args.b))
    base, diffs = bootstrap(A, B, args.n_boot, args.seed)

    W = 74
    lines = ["=" * W,
             f"PAIRED BOOTSTRAP  ({args.n_boot} resamples, seed={args.seed})",
             f"A = {args.name_a}",
             f"B = {args.name_b}",
             f"Test articles = {len(A['r1'])}",
             "=" * W,
             f"{'Metric':10s} {'A':>9s} {'B':>9s} {'ΔA-B':>9s} "
             f"{'CI95% low':>11s} {'CI95% high':>10s} {'p(2-sided)':>10s} {'':>4s}",
             "-" * W]
    for k in ("Key F1", "ROUGE-1", "ROUGE-2", "ROUGE-L"):
        a_v, b_v = base[k]
        d = diffs[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # Two-sided p-value: share of resamples whose difference has the opposite sign
        mean_d = d.mean()
        if mean_d >= 0:
            p = 2.0 * np.mean(d <= 0.0)
        else:
            p = 2.0 * np.mean(d >= 0.0)
        p = min(1.0, p)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        lines.append(f"{k:10s} {a_v:9.4f} {b_v:9.4f} {mean_d:+9.4f} "
                     f"{lo:+11.4f} {hi:+10.4f} {p:10.4f} {sig:>4s}")
    lines += ["-" * W,
              "Significance: * p<.05  ** p<.01  *** p<.001  ns = not significant.",
              "The 95% CI excludes 0 <=> the difference is significant at the 0.05 level.",
              "=" * W]
    report = "\n".join(lines)
    print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
