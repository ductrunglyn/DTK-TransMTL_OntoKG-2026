"""Simulation of graph update policies on a stream of articles with domain drift.

Three policies on the same stream:
  P0: no update. Only the base graph is used; unknown entities are never linked.
  P1: online delta. New entities are added to an in-memory layer, so later articles can link
      to them.
  P2: delta + consolidation. As P1, but when the coverage of a stage falls below COV_TH or
      the rate of new URIs exceeds NEW_TH, the delta layer is merged into the base graph and
      edges between delta entities are added.

The drift is controlled: test articles are sorted by novelty (share of their entities that
the base graph does not know) and divided into N_STAGE stages.

Reported for each stage and policy:
  - Coverage    : % of articles with at least one linked entity
  - Known-ratio : share of the entities of an article that are linked
  - Richness    : mean number of nodes and edges per subgraph
  - Number of consolidations (P2 only)

These numbers describe the knowledge layer, not the quality of the summaries or keyphrases.

Usage (GPU for NER and linking; the extraction is cached after the first run):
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

COV_TH = 0.95  # coverage below this value triggers a consolidation
NEW_TH = 0.15  # so does a rate of new URIs per article above this value


# Phase 1: extraction (run once, cached)
def extract_stream(n, device):
    """Run NER, linking and relation extraction; store the URIs, known flags and edge counts."""
    from OntoKG.module10_online_inference import OnlineKGAugmenter
    aug = OnlineKGAugmenter(
        data_dir=str(P.DATA_DIR), entity_emb_path=str(P.ENTITY_EMB),
        entity_idx_path=str(P.ENTITY_IDX_JSON), device=device, use_cache=False,
    )
    base_known = set(aug.kg_uri_to_idx)  # base graph (module 7)
    print(f"[extract] base graph: {len(base_known):,} known URIs")

    with open(TEST_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:n]
    print(f"[extract] {len(rows)} articles from {TEST_CSV.name}")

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
        # Known to the base graph (the same for all policies)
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


# Phase 2: simulate the policies
def novelty(rec):
    """Novelty of an article: share of its entities unknown to the base graph."""
    if not rec["uris"]:
        return 1.0
    return 1.0 - sum(rec["known0"]) / len(rec["uris"])


def run_policy(records, policy, n_stages):
    """policy: P0, P1 or P2. Returns the metrics of each stage."""
    delta = set()  # new entities collected so far (P1/P2)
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
            else:  # P1/P2: known if in the base graph or in the delta
                known = [k or (u in delta) for u, k in zip(uris, rec["known0"])]
            n_known = sum(known)
            cov += 1 if n_known > 0 else 0
            if uris:
                kr_sum += n_known / len(uris); kr_cnt += 1
            node_sum += len(uris)
            edge_sum += rec["n_edges"] + (
                # P2 after a consolidation: edges between the delta entities of an article
                max(0, sum(1 for u in uris if u in delta) - 1)
                if policy == "P2" else 0
            )
            new_in_doc = [u for u, k in zip(uris, rec["known0"]) if not k]
            new_sum += len(new_in_doc)
            if policy in ("P1", "P2"):
                delta.update(new_in_doc)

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
        # P2: consolidate when the stage degrades
        if policy == "P2" and (coverage < COV_TH or new_rate > NEW_TH):
            consolidations += 1
            rec_stage["consolidated"] = True
        stages.append(rec_stage)
    return stages, consolidations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of articles")
    ap.add_argument("--stages", type=int, default=5)
    ap.add_argument("--device", default=getattr(cfg, "DEVICE", "cuda"))
    ap.add_argument("--reuse-extract", action="store_true",
                    help="reuse the cached extraction (skip NER)")
    args = ap.parse_args()

    if args.reuse_extract and EXTRACT_PKL.exists():
        print(f"[load] cached extraction: {EXTRACT_PKL}")
        with open(EXTRACT_PKL, "rb") as f:
            data = pickle.load(f)
        records = data["records"][:args.n]
    else:
        import torch
        device = args.device if torch.cuda.is_available() else "cpu"
        data = extract_stream(args.n, device)
        records = data["records"]

    # Sort by novelty to simulate the drift
    records = sorted(records, key=novelty)
    print(f"[sim] {len(records)} articles sorted by novelty, {args.stages} stages")

    results = {p: run_policy(records, p, args.stages) for p in ("P0", "P1", "P2")}

    W = 92
    lines = ["=" * W,
             "SIMULATION OF OntoKG UPDATE POLICIES on a stream with domain drift",
             f"{len(records)} articles | {args.stages} stages (increasing novelty) | "
             f"consolidation if coverage<{COV_TH} or new-rate>{NEW_TH}",
             "=" * W,
             f"{'Policy':6s} {'Stage':9s} {'Coverage':>9s} {'Known-ratio':>12s} "
             f"{'Nodes':>8s} {'Edges':>9s} {'New URI':>8s} {'Merged':>9s}",
             "-" * W]
    for p in ("P0", "P1", "P2"):
        stages, ncons = results[p]
        for st in stages:
            lines.append(
                f"{p:6s} {st['stage']:>9d} {st['coverage']:>9.3f} "
                f"{st['known_ratio']:>12.3f} {st['nodes']:>8.2f} {st['edges']:>9.2f} "
                f"{st['new_rate']:>8.3f} {'✓' if st['consolidated'] else '·':>9s}")
        lines.append("-" * W)
    # Summary
    for p in ("P0", "P1", "P2"):
        stages, ncons = results[p]
        cov_last = stages[-1]["coverage"]; cov_first = stages[0]["coverage"]
        lines.append(f"{p}: coverage of the last stage = {cov_last:.3f} "
                     f"(first {cov_first:.3f}, Δ {cov_last-cov_first:+.3f}); "
                     f"consolidations = {ncons}")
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
