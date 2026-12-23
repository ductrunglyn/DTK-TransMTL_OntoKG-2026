# benchmark_streaming.py
"""
BENCHMARK STREAMING — đánh giá TransMTL+OntoKG khi dữ liệu đến TỪNG BÀI MỘT
(mô phỏng streaming: batch=1, KHÔNG dùng cache subgraph).

Đo 3 tầng độ trễ cho MỖI bài + thống kê update KG online:

  Stage A  NER + entity linking + relation extraction   (module 2→3→4)
  Stage B  dựng subgraph:
             B-off : chế độ OFFLINE — KG nền chỉ-đọc (đóng băng)
             B-on  : chế độ ONLINE  — thêm node/cạnh MỚI từ chính bài đó
  Stage C  suy luận model (CRF keyphrase + beam-search summary, kg online)

  End-to-end (online) = A + B-on + C   ->  bài/giây (throughput streaming)

Update online: số node mới + cạnh mới mỗi bài (node mới được "neo" vào KG
qua các entity cùng bài đã có trong KG nền; embedding PhoBERT cùng không gian
768-d với registry nên link/so khớp được ngay).

Chạy (cần GPU rảnh ~4-6GB):
  python OntoKG/benchmark_streaming.py --n 100 \
      --ckpt ./Results_Score/BestModel.pt
Kết quả: in màn hình + Results_Score/streaming_benchmark.txt
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import conf as cfg                    # noqa: E402
import pipeline_config as P           # noqa: E402
from transmtl.data import get_loader_for_csv          # noqa: E402
from transmtl.model import TransformerMTL             # noqa: E402
from transmtl.losses import load_checkpoint_state, ensure_decoder_sos  # noqa: E402

OUT_TXT = BASE_DIR / "Results_Score" / "streaming_benchmark.txt"


def _stats(ms_list):
    if not ms_list:
        return dict(mean=0, median=0, p95=0)
    s = sorted(ms_list)
    return dict(mean=statistics.fmean(ms_list),
                median=statistics.median(ms_list),
                p95=s[max(0, int(0.95 * len(s)) - 1)])


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="số bài stream để đo")
    ap.add_argument("--warmup", type=int, default=3, help="số bài đầu bỏ khỏi thống kê (CUDA warmup)")
    ap.add_argument("--ckpt", default="./Results_Score/BestModel.pt")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--device", default=getattr(cfg, "DEVICE", "cuda"))
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    # ── 1) Data: test.csv, batch=1, không shuffle (đúng thứ tự stream) ──
    print(f"[data] {P.TEST_DATA_CSV} | tokenizer corpus = {P.TOKENIZER_CSV}")
    loader, vocab, pad_idx, word2idx, idx2word, ds = get_loader_for_csv(
        P.TEST_DATA_CSV, P.TOKENIZER_CSV, cfg.LEN_IN, cfg.LEN_OUT,
        num_workers=0, batch_size=1, vocab_size=cfg.SIZE_VOCAB,
        min_freq=3, shuffle=False,
    )

    # ── 2) Model: KHÔNG cần FastText (checkpoint đã chứa embedding train xong) ──
    print(f"[model] nạp {args.ckpt} (emb_matrix=None → lấy từ checkpoint)")
    model = TransformerMTL(
        num_layers=cfg.NUM_LAYER, d_model=cfg.D_MODEL, num_heads=cfg.NUM_HEADS,
        dff=cfg.DFF, max_len_in=cfg.LEN_IN, max_len_out=cfg.LEN_OUT,
        dropout=cfg.DROPOUT, emb_matrix=None, word2idx=word2idx,
        idx2word=idx2word, num_key_labels=5,
        freeze_embeddings=cfg.FREEZE_EMBEDDINGS,
        mmoe_num_experts=cfg.MMOE_NUM_EXPERTS,
        mmoe_expert_hidden=cfg.MMOE_EXPERT_HIDDEN,
        mmoe_gate_hidden=cfg.MMOE_GATE_HIDDEN, pad_idx=pad_idx,
        mmoe_dropout=cfg.MMOE_DROPOUT, mmoe_use_residual=cfg.MMOE_USE_RESIDUAL,
        mmoe_gate_temperature=cfg.MMOE_GATE_TEMPERATURE,
        mmoe_residual_scale=cfg.MMOE_RESIDUAL_SCALE, use_mmoe=cfg.USE_MMOE,
        use_copy=True, use_ontokg=True, kg_in_dim=768, kg_num_relations=9,
    ).to(device)
    state = load_checkpoint_state(args.ckpt, device)
    model.load_state_dict(state, strict=False)
    model.eval()

    # ── 3) Augmenter: KHÔNG cache — mỗi bài xử lý tươi như stream thật ──
    from OntoKG.module10_online_inference import OnlineKGAugmenter
    aug = OnlineKGAugmenter(
        data_dir=P.DATA_DIR, entity_emb_path=P.ENTITY_EMB,
        entity_idx_path=P.ENTITY_IDX_JSON, device=device, use_cache=False,
    )

    tA, tBoff, tBon, tC, tE2E = [], [], [], [], []
    new_nodes_per_doc, new_edges_per_doc = [], []
    n_done = 0
    print(f"[run] stream {args.n} bài (bỏ {args.warmup} bài warmup khỏi thống kê)...")
    with torch.no_grad():
        for batch in loader:
            if n_done >= args.n:
                break
            src, tgt_sum, attn, labels = [x for x in batch[:4]]
            raw_texts = batch[4] if len(batch) >= 7 else None
            text = raw_texts[0] if raw_texts is not None else ""
            src = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)
            tgt_sos = ensure_decoder_sos(tgt_sum, model, device)

            # Stage A: NER + linking + RE
            _sync(device); t0 = time.perf_counter()
            try:
                processed = aug.process_text(text)
            except Exception:
                processed = None
            _sync(device); a_ms = (time.perf_counter() - t0) * 1000

            # Stage B: subgraph offline vs online (cùng processed)
            sg_off = sg_on = None
            t0 = time.perf_counter()
            if processed is not None:
                sg_off = aug.build_subgraph(processed, mode="offline")
            boff_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            if processed is not None:
                sg_on = aug.build_subgraph(processed, mode="online")
            bon_ms = (time.perf_counter() - t0) * 1000

            # Thống kê update online
            if sg_on is not None:
                nn = sum(1 for u in sg_on["uris"] if u not in aug.kg_uri_to_idx)
                ne_off = 0 if sg_off is None else sg_off["edge_type"].shape[0]
                ne = max(0, sg_on["edge_type"].shape[0] - ne_off)
            else:
                nn = ne = 0

            # Stage C: model inference (CRF + beam) với subgraph ONLINE
            kg_t = [aug.subgraph_to_torch(sg_on)] if sg_on is not None else [None]
            _sync(device); t0 = time.perf_counter()
            _ = model(inp=src, tar=tgt_sos, labels=labels, task="both",
                      training=False, kg_batch=kg_t)
            _ = model.beam_search_generate_batch(
                src, model.max_len_out, beam_size=args.beam,
                len_penalty=0.6, n_gram_block=3, kg_batch=kg_t)
            _sync(device); c_ms = (time.perf_counter() - t0) * 1000

            n_done += 1
            if n_done > args.warmup:
                tA.append(a_ms); tBoff.append(boff_ms); tBon.append(bon_ms)
                tC.append(c_ms); tE2E.append(a_ms + bon_ms + c_ms)
                new_nodes_per_doc.append(nn); new_edges_per_doc.append(ne)
            if n_done % 20 == 0:
                print(f"  ... {n_done}/{args.n} bài "
                      f"(bài gần nhất: A={a_ms:.0f}ms B_on={bon_ms:.1f}ms C={c_ms:.0f}ms)")

    N = len(tE2E)
    sA, sBoff, sBon, sC, sE = map(_stats, (tA, tBoff, tBon, tC, tE2E))
    thr = 1000.0 / sE["mean"] if sE["mean"] > 0 else 0.0
    W = 78
    lines = [
        "=" * W,
        "BENCHMARK STREAMING TransMTL+OntoKG (batch=1, KHÔNG cache — mô phỏng online)",
        f"Checkpoint: {args.ckpt} | thiết bị: {device} | {N} bài (bỏ {args.warmup} warmup)",
        "=" * W,
        f"{'Giai đoạn':44s} {'mean(ms)':>9s} {'median':>8s} {'P95':>9s}",
        "-" * W,
        f"{'A. NER + linking + relation extraction':44s} {sA['mean']:>9.1f} {sA['median']:>8.1f} {sA['p95']:>9.1f}",
        f"{'B. Dựng subgraph — OFFLINE (KG chỉ-đọc)':44s} {sBoff['mean']:>9.2f} {sBoff['median']:>8.2f} {sBoff['p95']:>9.2f}",
        f"{'B. Dựng subgraph — ONLINE (+node/cạnh mới)':44s} {sBon['mean']:>9.2f} {sBon['median']:>8.2f} {sBon['p95']:>9.2f}",
        f"{'C. Model (CRF + beam search, dùng KG online)':44s} {sC['mean']:>9.1f} {sC['median']:>8.1f} {sC['p95']:>9.1f}",
        f"{'END-TO-END online (A + B-on + C)':44s} {sE['mean']:>9.1f} {sE['median']:>8.1f} {sE['p95']:>9.1f}",
        "-" * W,
        f"Throughput streaming: {thr:.2f} bài/giây ({thr*60:.0f} bài/phút)",
        f"Chi phí update KG online (B-on − B-off): "
        f"{sBon['mean']-sBoff['mean']:+.2f} ms/bài",
        f"Update online: TB {statistics.fmean(new_nodes_per_doc):.2f} node mới + "
        f"{statistics.fmean(new_edges_per_doc):.2f} cạnh mới / bài; "
        f"{100.0*sum(1 for x in new_nodes_per_doc if x>0)/max(1,N):.1f}% bài có node mới",
        "=" * W,
    ]
    report = "\n".join(lines)
    print("\n" + report)
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\n[save] {OUT_TXT}")


if __name__ == "__main__":
    main()
