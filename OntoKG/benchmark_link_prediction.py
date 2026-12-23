# benchmark_link_prediction.py
"""
BẢNG 7 — Đánh giá chất lượng KGE bằng LINK PREDICTION (chuẩn cộng đồng KG).

Protocol (không leakage):
  1. Lấy 53k cạnh ngữ nghĩa của OntoKG, khử trùng lặp, tách 90% train / 10% test
     (seed 42).
  2. TransE được TRAIN LẠI chỉ trên 90% train (embedding PhoBERT là text-derived,
     alpha=0.0, không học từ triple nên không leakage).
  3. Với mỗi triple test (h, r, t): xếp hạng ứng viên cho cả 2 chiều
     (đoán t biết (h,r,?) và đoán h biết (?,r,t)) trên TOÀN BỘ entity của đồ thị
     ngữ nghĩa, theo thiết lập FILTERED (loại các đáp án đúng khác đã biết).
  4. Metric: MRR, Hits@1/3/10 (trung bình 2 chiều).

Các phương pháp so sánh:
  - Random             : cận dưới (kỳ vọng Hits@10 = 10/N).
  - PhoBERT cosine     : score = cos(e_h, e_t) — thuần ngữ nghĩa văn bản, bỏ qua r.
  - PhoBERT + r-trans  : r_vec = mean(e_t - e_h) trên train; score = -||e_h+r_vec-e_t||.
  - TransE (dim 256)   : train trên 90% train split, margin ranking + neg sampling.

Chạy:  python OntoKG/benchmark_link_prediction.py [--dim 256] [--epochs 200]
Kết quả: Results_Score/kg_link_prediction.txt (+ .csv)
"""
import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from module9_local_retrieval import RELATION_TO_ID  # noqa: E402

CACHE_PKL = BASE_DIR / "data" / "kg" / "bench_adj_cache.pkl"
EMB_PT    = BASE_DIR / "data" / "kge" / "entity_embeddings.pt"
IDX_JSON  = BASE_DIR / "data" / "kge" / "entity_to_idx.json"
OUT_TXT   = BASE_DIR / "Results_Score" / "kg_link_prediction.txt"
OUT_CSV   = BASE_DIR / "Results_Score" / "kg_link_prediction.csv"


def load_triples():
    with open(CACHE_PKL, "rb") as f:
        data = pickle.load(f)
    seen, triples = set(), []
    for h, r, t in data["triples"]:
        if r in RELATION_TO_ID and (h, r, t) not in seen and h != t:
            seen.add((h, r, t))
            triples.append((h, RELATION_TO_ID[r], t))
    ents = sorted({h for h, _, t in triples} | {t for _, _, t in triples})
    return triples, ents


def rank_metrics(scores, gold_idx, filt_idx):
    """scores: (N,) điểm càng CAO càng tốt; filt: các đáp án đúng khác cần loại."""
    s_gold = scores[gold_idx].clone()
    scores[filt_idx] = -np.inf           # filtered setting
    rank = int((scores > s_gold).sum().item()) + 1
    return rank


def evaluate(name, score_fn, test, ent2id, true_tails, true_heads, N, device):
    """score_fn(h_id, r_id, mode) -> tensor (N,) điểm mọi ứng viên."""
    ranks = []
    t0 = time.time()
    for h, r, t in test:
        hid, tid = ent2id[h], ent2id[t]
        # đoán TAIL (loại self: h không phải đáp án hợp lệ vì đã bỏ triple h==t)
        sc = score_fn(hid, r, "tail")
        sc[hid] = -np.inf
        filt = torch.tensor([x for x in true_tails.get((hid, r), ()) if x != tid],
                            dtype=torch.long, device=device)
        ranks.append(rank_metrics(sc, tid, filt))
        # đoán HEAD
        sc = score_fn(tid, r, "head")
        sc[tid] = -np.inf
        filt = torch.tensor([x for x in true_heads.get((tid, r), ()) if x != hid],
                            dtype=torch.long, device=device)
        ranks.append(rank_metrics(sc, hid, filt))
    rk = np.asarray(ranks, dtype=np.float64)
    res = dict(mrr=float((1.0 / rk).mean()),
               h1=float((rk <= 1).mean()), h3=float((rk <= 3).mean()),
               h10=float((rk <= 10).mean()))
    print(f"  {name:22s} MRR={res['mrr']:.4f}  H@1={res['h1']:.4f} "
          f"H@3={res['h3']:.4f} H@10={res['h10']:.4f}  ({time.time()-t0:.0f}s)")
    return res


def train_transe(train, N, n_rel, dim, epochs, device, seed=42):
    torch.manual_seed(seed)
    E = torch.nn.Embedding(N, dim).to(device)
    R = torch.nn.Embedding(n_rel, dim).to(device)
    torch.nn.init.xavier_uniform_(E.weight); torch.nn.init.xavier_uniform_(R.weight)
    opt = torch.optim.Adam(list(E.parameters()) + list(R.parameters()), lr=1e-2)
    H = torch.tensor([a for a, _, _ in train], device=device)
    Rl = torch.tensor([b for _, b, _ in train], device=device)
    T = torch.tensor([c for _, _, c in train], device=device)
    n = H.numel()
    bs = 2048
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            h, r, t = H[idx], Rl[idx], T[idx]
            # negative: hỏng head hoặc tail ngẫu nhiên
            neg = torch.randint(0, N, (idx.numel(),), device=device)
            corrupt_head = torch.rand(idx.numel(), device=device) < 0.5
            nh = torch.where(corrupt_head, neg, h)
            nt = torch.where(corrupt_head, t, neg)
            d_pos = (E(h) + R(r) - E(t)).norm(p=2, dim=1)
            d_neg = (E(nh) + R(r) - E(nt)).norm(p=2, dim=1)
            loss = torch.relu(1.0 + d_pos - d_neg).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():   # chuẩn hoá các ENTITY chạm tới trong batch (chuẩn TransE)
                touched = torch.cat([h, t, nh, nt]).unique()
                E.weight.data[touched] = torch.nn.functional.normalize(
                    E.weight.data[touched], dim=1)
            tot += float(loss.item())
        if (ep + 1) % 50 == 0:
            print(f"  [TransE] epoch {ep+1}/{epochs} loss={tot / max(1, n//bs):.4f}")
    return E.weight.detach(), R.weight.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)

    triples, ents = load_triples()
    N, n_rel = len(ents), len(RELATION_TO_ID)
    ent2id = {e: i for i, e in enumerate(ents)}
    tri_id = [(ent2id[h], r, ent2id[t]) for h, r, t in triples]
    print(f"[KG] {N:,} entity | {len(triples):,} triple (khử trùng lặp) | {n_rel} quan hệ")

    perm = rng.permutation(len(triples))
    n_test = len(triples) // 10
    test_ids = set(perm[:n_test].tolist())
    train = [tri_id[i] for i in range(len(tri_id)) if i not in test_ids]
    test  = [triples[i] for i in sorted(test_ids)]
    # test chỉ giữ triple mà cả h,t đều xuất hiện trong train (chuẩn LP)
    ents_in_train = {a for a, _, _ in train} | {c for _, _, c in train}
    test = [(h, r, t) for h, r, t in test
            if ent2id[h] in ents_in_train and ent2id[t] in ents_in_train]
    print(f"[split] train={len(train):,} | test={len(test):,} (đã lọc entity lạ)")

    # filter dicts trên TOÀN BỘ triple (train + test) — filtered setting
    true_tails, true_heads = defaultdict(list), defaultdict(list)
    for a, b, c in tri_id:
        true_tails[(a, b)].append(c)
        true_heads[(c, b)].append(a)

    # ── PhoBERT embeddings (778-d text-derived, alpha=0.0 — không leakage) ──
    print("[emb] nạp PhoBERT entity embeddings...")
    with open(IDX_JSON, "r", encoding="utf-8") as f:
        uri2idx = json.load(f)
    big = torch.load(EMB_PT, map_location="cpu")
    if hasattr(big, "detach"):
        big = big.detach().float()
    pho = torch.zeros(N, big.shape[1])
    miss = 0
    for e, i in ent2id.items():
        j = uri2idx.get(e)
        if j is not None and 0 <= j < big.shape[0]:
            pho[i] = big[j]
        else:
            miss += 1
    del big
    pho = torch.nn.functional.normalize(pho, dim=1).to(device)
    print(f"[emb] khớp {N-miss}/{N} entity (thiếu {miss})")

    # r-translation trung bình trên train (không gian PhoBERT)
    r_vec = torch.zeros(n_rel, pho.shape[1], device=device)
    cnt = torch.zeros(n_rel, device=device)
    for a, b, c in train:
        r_vec[b] += pho[c] - pho[a]; cnt[b] += 1
    r_vec = r_vec / cnt.clamp(min=1).unsqueeze(1)

    # ── TransE train trên 90% ──
    print(f"[TransE] train dim={args.dim}, {args.epochs} epoch trên {len(train):,} triple...")
    tE, tR = train_transe(train, N, n_rel, args.dim, args.epochs, device, args.seed)

    # ── score functions (điểm càng cao càng tốt) ──
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    def sc_random(a, r, mode):
        return torch.rand(N, generator=g).to(device)
    def sc_cos(a, r, mode):
        return pho @ pho[a]
    def sc_photr(a, r, mode):
        q = pho[a] + r_vec[r] if mode == "tail" else pho[a] - r_vec[r]
        return -(pho - q).norm(p=2, dim=1)
    def sc_transe(a, r, mode):
        q = tE[a] + tR[r] if mode == "tail" else tE[a] - tR[r]
        return -(tE - q).norm(p=2, dim=1)

    print(f"[eval] filtered ranking trên {N:,} ứng viên × {len(test):,} triple × 2 chiều")
    rows = []
    for name, fn in [("Random", sc_random), ("PhoBERT cosine", sc_cos),
                     ("PhoBERT + r-translation", sc_photr),
                     (f"TransE (dim {args.dim})", sc_transe)]:
        rows.append((name, evaluate(name, fn, test, ent2id,
                                    true_tails, true_heads, N, device)))

    W = 76
    lines = ["=" * W,
             "BẢNG 7 — LINK PREDICTION trên KG ngữ nghĩa OntoKG (filtered, 2 chiều)",
             f"{N:,} entity | train {len(train):,} / test {len(test):,} triple "
             f"(90/10, seed {args.seed}) | TransE train CHỈ trên train split",
             "=" * W,
             f"{'Phương pháp':26s} {'MRR':>8s} {'Hits@1':>8s} {'Hits@3':>8s} {'Hits@10':>8s}",
             "-" * W]
    for name, r in rows:
        lines.append(f"{name:26s} {r['mrr']:>8.4f} {r['h1']:>8.4f} "
                     f"{r['h3']:>8.4f} {r['h10']:>8.4f}")
    lines.append("=" * W)
    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("method,mrr,hits1,hits3,hits10\n")
        for name, r in rows:
            f.write(f"{name},{r['mrr']:.4f},{r['h1']:.4f},{r['h3']:.4f},{r['h10']:.4f}\n")
    print(f"\n[save] {OUT_TXT}\n[save] {OUT_CSV}")


if __name__ == "__main__":
    main()
