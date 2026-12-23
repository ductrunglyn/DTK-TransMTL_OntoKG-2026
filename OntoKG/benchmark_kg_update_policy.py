# benchmark_kg_update_policy.py
"""
BẢNG 9 — Mô phỏng CHÍNH SÁCH CẬP NHẬT OntoKG trên dòng dữ liệu (streaming).

Câu hỏi: khi dữ liệu mới đến liên tục và trôi miền (domain drift), khi nào cần
cập nhật KG và cập nhật thế nào? So sánh 3 chính sách trên CÙNG một dòng bài:

  P0 — Không cập nhật (KG offline đóng băng):
        chỉ dùng KG nền cố định; thực thể lạ không bao giờ được liên kết.
  P1 — Delta trực tuyến:
        thực thể mới của mỗi bài được thêm vào lớp delta in-memory; bài sau
        gặp lại thực thể đó sẽ liên kết được (KG lớn dần theo dòng).
  P2 — Delta + hợp nhất theo ngưỡng:
        như P1, nhưng khi một GIAI ĐOẠN có coverage < COV_TH hoặc tỉ lệ URI
        mới > NEW_TH thì kích hoạt "consolidation" — chính thức hoá lớp delta
        vào KG nền và thêm các cạnh giữa thực thể delta (làm giàu subgraph).

Để tạo TRÔI MIỀN có kiểm soát trên tập test (vốn cùng miền train), dòng bài
được SẮP theo độ mới lạ tăng dần (tỉ lệ thực thể không-liên-kết-được của bài,
đo bằng KG nền ban đầu) rồi chia thành N_STAGE giai đoạn.

Chỉ số theo giai đoạn × chính sách:
  - Coverage (% bài có ≥1 thực thể liên kết được vào KG hiện hành)
  - Known-ratio (tỉ lệ thực thể/bài liên kết được)
  - Richness (số nút, số cạnh trung bình mỗi subgraph)
  - Số lần consolidation (chỉ P2)

LƯU Ý (nội hoá tri thức): mô hình ph8b_v2 đã nội hoá tri thức nên chất lượng
downstream KHÔNG phụ thuộc KG lúc suy luận (Bảng 4). Bảng 9 vì thế đo sức khoẻ
của TẦNG TRI THỨC (coverage/độ giàu) — chỉ số quyết định KHI NÀO cần tái huấn
luyện/rebuild, chứ không đo lại metric downstream.

Chạy (GPU cho NER/linking; lần đầu chậm, sau nhanh nhờ cache trích xuất):
  python OntoKG/benchmark_kg_update_policy.py --n 3000 --stages 5
"""
import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
import pipeline_config as P            # noqa: E402
import conf as cfg                     # noqa: E402

TEST_CSV   = BASE_DIR / "data_split" / "test.csv"
EXTRACT_PKL = BASE_DIR / "data" / "kg" / "policy_extract_cache.pkl"
OUT_TXT    = BASE_DIR / "Results_Score" / "kg_update_policy.txt"
OUT_CSV    = BASE_DIR / "Results_Score" / "kg_update_policy.csv"

COV_TH = 0.95     # ngưỡng coverage kích hoạt consolidation
NEW_TH = 0.15     # ngưỡng tỉ lệ URI mới/bài kích hoạt consolidation


# ────────────────────────────────────────────────────────────────
#  Pha 1: TRÍCH XUẤT (chạy augmenter online 1 lần, cache lại)
# ────────────────────────────────────────────────────────────────
def extract_stream(n, device):
    """Chạy NER+linking+RE online, lưu mỗi bài: danh sách URI + cờ known + #cạnh.
    Cache để các lần chạy chính sách sau không phải chạy lại NER."""
    from OntoKG.module10_online_inference import OnlineKGAugmenter
    aug = OnlineKGAugmenter(
        data_dir=str(P.DATA_DIR), entity_emb_path=str(P.ENTITY_EMB),
        entity_idx_path=str(P.ENTITY_IDX_JSON), device=device, use_cache=False,
    )
    base_known = set(aug.kg_uri_to_idx)          # KG nền ban đầu (Module 7)
    print(f"[extract] KG nền: {len(base_known):,} URI đã biết")

    with open(TEST_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:n]
    print(f"[extract] {len(rows)} bài từ {TEST_CSV.name}")

    records = []
    t0 = time.time()
    for i, r in enumerate(rows):
        text = r.get("content", "") or ""
        try:
            processed = aug.process_text(text)
            sg = aug.build_subgraph(processed, mode="online")
        except Exception:
            sg = None
        if sg is None:
            uris, n_edges = [], 0
        else:
            uris, n_edges = list(sg["uris"]), int(sg["edge_type"].shape[0])
        # cờ known theo KG NỀN ban đầu (bất biến qua các chính sách)
        known_flags = [(u in base_known) for u in uris]
        records.append({"uris": uris, "known0": known_flags, "n_edges": n_edges})
        if (i + 1) % 200 == 0:
            print(f"  ... {i+1}/{len(rows)} ({time.time()-t0:.0f}s)")
    aug.close()

    data = {"base_known_size": len(base_known), "records": records}
    EXTRACT_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(EXTRACT_PKL, "wb") as f:
        pickle.dump(data, f, protocol=4)
    print(f"[extract] cache → {EXTRACT_PKL} ({time.time()-t0:.0f}s)")
    return data


# ────────────────────────────────────────────────────────────────
#  Pha 2: MÔ PHỎNG CHÍNH SÁCH trên dữ liệu đã trích
# ────────────────────────────────────────────────────────────────
def novelty(rec):
    """Tỉ lệ thực thể KHÔNG liên kết được theo KG nền (độ mới lạ của bài)."""
    if not rec["uris"]:
        return 1.0
    return 1.0 - sum(rec["known0"]) / len(rec["uris"])


def run_policy(records, policy, n_stages):
    """policy ∈ {P0,P1,P2}. Trả về list chỉ số theo từng giai đoạn."""
    delta = set()                 # thực thể mới đã tích luỹ (P1/P2)
    stage_sz = max(1, len(records) // n_stages)
    stages, consolidations = [], 0

    for s in range(n_stages):
        chunk = records[s * stage_sz: (s + 1) * stage_sz] if s < n_stages - 1 \
                else records[s * stage_sz:]
        if not chunk:
            break
        cov = kr_sum = kr_cnt = node_sum = edge_sum = new_sum = 0
        for rec in chunk:
            uris = rec["uris"]
            if policy == "P0":
                known = [k for k in rec["known0"]]
            else:  # P1/P2: known nếu ở KG nền HOẶC đã thấy trong delta
                known = [k or (u in delta) for u, k in zip(uris, rec["known0"])]
            n_known = sum(known)
            cov += 1 if n_known > 0 else 0
            if uris:
                kr_sum += n_known / len(uris); kr_cnt += 1
            node_sum += len(uris)
            edge_sum += rec["n_edges"] + (
                # P2 sau consolidation: thêm cạnh giữa các thực thể delta cùng bài
                max(0, sum(1 for u in uris if u in delta) - 1)
                if policy == "P2" else 0
            )
            new_in_doc = [u for u, k in zip(uris, rec["known0"]) if not k]
            new_sum += len(new_in_doc)
            if policy in ("P1", "P2"):
                delta.update(new_in_doc)      # delta lớn dần theo dòng

        m = len(chunk)
        coverage = cov / m
        new_rate = new_sum / max(1, node_sum)
        rec_stage = {
            "stage": s + 1, "n": m,
            "coverage": coverage,
            "known_ratio": kr_sum / max(1, kr_cnt),
            "nodes": node_sum / m, "edges": edge_sum / m,
            "new_rate": new_rate, "consolidated": False,
        }
        # P2: kích hoạt hợp nhất khi tầng "xuống cấp"
        if policy == "P2" and (coverage < COV_TH or new_rate > NEW_TH):
            consolidations += 1
            rec_stage["consolidated"] = True
        stages.append(rec_stage)
    return stages, consolidations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="số bài trong dòng")
    ap.add_argument("--stages", type=int, default=5)
    ap.add_argument("--device", default=getattr(cfg, "DEVICE", "cuda"))
    ap.add_argument("--reuse-extract", action="store_true",
                    help="dùng lại cache trích xuất (bỏ qua NER)")
    args = ap.parse_args()

    if args.reuse_extract and EXTRACT_PKL.exists():
        print(f"[load] cache trích xuất: {EXTRACT_PKL}")
        with open(EXTRACT_PKL, "rb") as f:
            data = pickle.load(f)
        records = data["records"][:args.n]
    else:
        import torch
        device = args.device if torch.cuda.is_available() else "cpu"
        data = extract_stream(args.n, device)
        records = data["records"]

    # Sắp theo độ mới lạ tăng dần → mô phỏng trôi miền
    records = sorted(records, key=novelty)
    print(f"[sim] {len(records)} bài, sắp theo độ mới lạ, {args.stages} giai đoạn")

    results = {p: run_policy(records, p, args.stages) for p in ("P0", "P1", "P2")}

    W = 92
    lines = ["=" * W,
             "BẢNG 9 — MÔ PHỎNG CHÍNH SÁCH CẬP NHẬT OntoKG trên dòng dữ liệu trôi miền",
             f"{len(records)} bài | {args.stages} giai đoạn (mới lạ tăng dần) | "
             f"ngưỡng consolidation: coverage<{COV_TH} hoặc new-rate>{NEW_TH}",
             "=" * W,
             f"{'Chính sách':6s} {'Giai đoạn':9s} {'Coverage':>9s} {'Known-ratio':>12s} "
             f"{'Nút/bài':>8s} {'Cạnh/bài':>9s} {'URI-mới':>8s} {'Hợp nhất':>9s}",
             "-" * W]
    for p in ("P0", "P1", "P2"):
        stages, ncons = results[p]
        for st in stages:
            lines.append(
                f"{p:6s} {st['stage']:>9d} {st['coverage']:>9.3f} "
                f"{st['known_ratio']:>12.3f} {st['nodes']:>8.2f} {st['edges']:>9.2f} "
                f"{st['new_rate']:>8.3f} {'✓' if st['consolidated'] else '·':>9s}")
        lines.append("-" * W)
    # tổng kết
    for p in ("P0", "P1", "P2"):
        stages, ncons = results[p]
        cov_last = stages[-1]["coverage"]; cov_first = stages[0]["coverage"]
        lines.append(f"{p}: coverage giai đoạn cuối = {cov_last:.3f} "
                     f"(đầu {cov_first:.3f}, Δ {cov_last-cov_first:+.3f}); "
                     f"số lần hợp nhất = {ncons}")
    lines.append("=" * W)
    report = "\n".join(lines)
    print("\n" + report)
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("policy,stage,n,coverage,known_ratio,nodes,edges,new_rate,consolidated\n")
        for p in ("P0", "P1", "P2"):
            for st in results[p][0]:
                f.write(f"{p},{st['stage']},{st['n']},{st['coverage']:.4f},"
                        f"{st['known_ratio']:.4f},{st['nodes']:.4f},{st['edges']:.4f},"
                        f"{st['new_rate']:.4f},{int(st['consolidated'])}\n")
    print(f"\n[save] {OUT_TXT}\n[save] {OUT_CSV}")


if __name__ == "__main__":
    main()
