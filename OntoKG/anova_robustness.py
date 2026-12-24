"""Robustness study of TransMTL + OntoKG: repeated-measures ANOVA over the hyper-parameter runs.

1) Within group: repeated-measures ANOVA.
   Each group has k = 3 levels (baseline / *_up / *_down); the seeds are the repeated
   measures (n = 3). H0: the levels of a group perform equally. Reports F, p, partial eta^2.
     SS_factor  = n * sum_l (mean_l - GM)^2        df = k-1
     SS_subject = k * sum_s (mean_s - GM)^2        df = n-1
     SS_error   = SS_total - SS_factor - SS_subject,  df = (k-1)(n-1)
     F = MS_factor / MS_error;   eta^2_p = SS_factor / (SS_factor + SS_error)

2) Between groups: ANOVA on the robustness score, with the seed as block:
     R(g,s) = mean(Combine_up(s), Combine_down(s)) / Combine_baseline(s)
   (closer to 1 = more stable). H0: all groups are equally stable.

Metric: Combine = (ROUGE-L + Key F1) / 2.

The seeds share the data and the training procedure and are not fully independent samples,
so the tests are exploratory.

Usage:  python OntoKG/anova_robustness.py [--dir Results_Score/robust]
Output: Results_Score/robustness_anova.txt and .csv (scores of each run)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
GROUPS = {
    "capacity":       ("capacity_up", "capacity_down"),
    "regularization": ("regularization_up", "regularization_down"),
    "experts":        ("more_experts", "fewer_experts"),
    "kg_integration": ("kg_up", "kg_down"),
}
SEEDS = (41, 42, 43)


def parse_result(path):
    txt = path.read_text(encoding="utf-8")
    def g(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None
    return {"r1": g(r"ROUGE-1:\s*([\d.]+)"), "rl": g(r"ROUGE-L:\s*([\d.]+)"),
            "f1": g(r"Keyphrase F1:\s*([\d.]+)")}


def rm_anova(matrix):
    """matrix: (n_subjects, k_levels). Returns (F, p, eta2_p, df1, df2)."""
    m = np.asarray(matrix, dtype=float)
    n, k = m.shape
    gm = m.mean()
    ss_total   = ((m - gm) ** 2).sum()
    ss_factor  = n * ((m.mean(axis=0) - gm) ** 2).sum()
    ss_subject = k * ((m.mean(axis=1) - gm) ** 2).sum()
    ss_error   = ss_total - ss_factor - ss_subject
    df1, df2 = k - 1, (k - 1) * (n - 1)
    ms_f, ms_e = ss_factor / df1, ss_error / max(df2, 1)
    F = ms_f / ms_e if ms_e > 0 else float("inf")
    p = float(stats.f.sf(F, df1, df2)) if np.isfinite(F) else 0.0
    eta2 = ss_factor / (ss_factor + ss_error) if (ss_factor + ss_error) > 0 else 1.0
    return F, p, eta2, df1, df2


def sig_mark(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(BASE / "Results_Score" / "robust"))
    args = ap.parse_args()
    d = Path(args.dir)

    # Load all runs
    data = {}  # (config, seed) -> metrics
    missing = []
    configs = ["baseline"] + [v for pair in GROUPS.values() for v in pair]
    for cfg in configs:
        for s in SEEDS:
            p = d / f"{cfg}_s{s}_test_results.txt"
            if p.exists():
                r = parse_result(p)
                r["combine"] = (r["rl"] + r["f1"]) / 2.0
                data[(cfg, s)] = r
            else:
                missing.append(p.name)
    if missing:
        print(f"[!] MISSING {len(missing)} runs: {missing[:6]}{'...' if len(missing)>6 else ''}")
    have = {c for (c, s) in data}
    seeds_ok = [s for s in SEEDS if all((c, s) in data for c in have)]

    W = 96
    lines = ["=" * W,
             "ROBUSTNESS EVALUATION — RM-ANOVA (family-level sensitivity, TransMTL+OntoKG)",
             f"Combine = (ROUGE-L + KeyF1)/2 | seeds = {list(SEEDS)} | "
             f"{len(data)}/{len(configs)*len(SEEDS)} runs have results",
             "=" * W, "",
             "-- TABLE A: scores of each configuration (mean ± std over the seeds) --",
             f"{'Configuration':22s} {'ROUGE-L':>16s} {'Key F1':>16s} {'Combine':>16s}"]
    for cfg in configs:
        runs = [data[(cfg, s)] for s in SEEDS if (cfg, s) in data]
        if not runs:
            lines.append(f"{cfg:22s} {'(missing)':>16s}")
            continue
        def ms(key):
            v = np.array([r[key] for r in runs])
            return f"{v.mean():.4f}±{v.std(ddof=0):.4f}"
        lines.append(f"{cfg:22s} {ms('rl'):>16s} {ms('f1'):>16s} {ms('combine'):>16s}")

    # 1) Within group
    lines += ["", "-- TABLE B: within-group RM-ANOVA on Combine "
                  "(H0: the levels of a group do not differ) --",
              f"{'Group':18s} {'F':>10s} {'df':>9s} {'p':>10s} {'η²_p':>8s} {'sig':>5s}"]
    for gname, (up, down) in GROUPS.items():
        lv = ["baseline", up, down]
        if not all((c, s) in data for c in lv for s in SEEDS):
            lines.append(f"{gname:18s} {'(runs missing)':>10s}")
            continue
        m = [[data[(c, s)]["combine"] for c in lv] for s in SEEDS]
        F, p, e2, d1, d2 = rm_anova(m)
        lines.append(f"{gname:18s} {F:>10.3f} {f'({d1},{d2})':>9s} "
                     f"{p:>10.4f} {e2:>8.3f} {sig_mark(p):>5s}")

    # 2) Between groups
    lines += ["", "-- TABLE C: robustness score R(g,s) = mean(up,down)/baseline "
                  "(close to 1 = stable) --",
              f"{'Group':18s} " + " ".join(f"seed{s:>2d}" for s in SEEDS) + "   mean"]
    R = {}
    for gname, (up, down) in GROUPS.items():
        row = []
        for s in SEEDS:
            if all((c, s) in data for c in ("baseline", up, down)):
                base = data[("baseline", s)]["combine"]
                row.append(((data[(up, s)]["combine"] + data[(down, s)]["combine"]) / 2) / base)
        if len(row) == len(SEEDS):
            R[gname] = row
            lines.append(f"{gname:18s} " + " ".join(f"{v:6.4f}" for v in row) +
                         f"  {np.mean(row):6.4f}")
    if len(R) >= 2:
        m = np.array([[R[g][i] for g in R] for i in range(len(SEEDS))])
        F, p, e2, d1, d2 = rm_anova(m)
        lines += ["", "Between-group ANOVA on the robustness score (block = seed):",
                  f"  F({d1},{d2}) = {F:.3f} | p = {p:.4f} {sig_mark(p)} | partial η² = {e2:.3f}",
                  "  H0: all groups are equally stable."]

    lines += ["", "NOTE: the seeds share the data and the training procedure, so these tests are",
              "exploratory: they show consistent trends, not strict inference.",
              "=" * W]
    report = "\n".join(lines)
    print(report)
    out = BASE / "Results_Score" / "robustness_anova.txt"
    out.write_text(report + "\n", encoding="utf-8")
    csv = BASE / "Results_Score" / "robustness_runs.csv"
    with open(csv, "w", encoding="utf-8") as f:
        f.write("config,seed,rouge_l,key_f1,combine\n")
        for (cfg, s), r in sorted(data.items()):
            f.write(f"{cfg},{s},{r['rl']:.4f},{r['f1']:.4f},{r['combine']:.4f}\n")
    print(f"\n[save] {out}\n[save] {csv}")


if __name__ == "__main__":
    main()
