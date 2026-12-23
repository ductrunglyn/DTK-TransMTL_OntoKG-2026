# bootstrap_significance.py
"""
Kiểm định Ý NGHĨA THỐNG KÊ giữa 2 model bằng PAIRED BOOTSTRAP (cho bài báo).

Dùng để trả lời: khoảng cách metric giữa 2 model (vd ph8 KG-đúng vs ctrlShuffle
KG-sai) có THẬT hay chỉ do may rủi của tập test?

Phương pháp: bootstrap theo TÀI LIỆU (resample có hoàn lại N tài liệu, B lần).
Vì cùng tập test nên đây là paired test — mỗi lần resample dùng CHUNG chỉ số
tài liệu cho cả hai model (khử phương sai chung, đúng chuẩn Koehn 2004).

Metric:
  - Keyphrase F1 : micro-average (gộp |pred|,|gold|,|match| rồi tính F1) —
                   TÁI LẬP đúng evaluate_keyphrase_lists.
  - ROUGE-1/2/L  : trung bình fmeasure theo tài liệu.

Đầu vào: 2 file .pkl sinh bởi  `--dump-preds`  (main.py --stage test).
Ra: mean Δ, khoảng tin cậy 95%, p-value 2 phía cho từng metric.

Chạy:
  python OntoKG/bootstrap_significance.py \
      --a Results_Score/preds_ph8.pkl \
      --b Results_Score/preds_ctrlShuffle.pkl \
      --name-a "ph8 (KG đúng)" --name-b "ctrlShuffle (KG sai)" \
      --n-boot 10000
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
    """Trả về mảng numpy per-doc: n_pred, n_gold, n_match, r1, r2, rl."""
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
        f"Hai file khác số mẫu ({N} vs {len(B['r1'])}) — phải cùng test set!")
    rng = np.random.default_rng(seed)

    # Điểm gốc (toàn tập)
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
        idx = rng.integers(0, N, size=N)   # resample CHUNG cho cả A và B (paired)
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
    ap.add_argument("--out", default=None, help="ghi báo cáo ra file .txt")
    args = ap.parse_args()

    A = per_doc_counts(load(args.a))
    B = per_doc_counts(load(args.b))
    base, diffs = bootstrap(A, B, args.n_boot, args.seed)

    W = 74
    lines = ["=" * W,
             f"PAIRED BOOTSTRAP  ({args.n_boot} lần, seed={args.seed})",
             f"A = {args.name_a}",
             f"B = {args.name_b}",
             f"Số mẫu test = {len(A['r1'])}",
             "=" * W,
             f"{'Metric':10s} {'A':>9s} {'B':>9s} {'ΔA-B':>9s} "
             f"{'CI95% thấp':>11s} {'CI95% cao':>10s} {'p(2phía)':>10s} {'':>4s}",
             "-" * W]
    for k in ("Key F1", "ROUGE-1", "ROUGE-2", "ROUGE-L"):
        a_v, b_v = base[k]
        d = diffs[k]
        lo, hi = np.percentile(d, [2.5, 97.5])
        # p-value 2 phía: tỉ lệ mẫu bootstrap đổi dấu so với Δ trung bình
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
              "Ý nghĩa: * p<.05  ** p<.01  *** p<.001  ns=không ý nghĩa.",
              "CI95% KHÔNG chứa 0  <=>  khác biệt có ý nghĩa ở mức 0.05.",
              "=" * W]
    report = "\n".join(lines)
    print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
