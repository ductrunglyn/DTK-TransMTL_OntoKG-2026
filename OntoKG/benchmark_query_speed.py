# benchmark_query_speed.py
"""
Thí nghiệm TỐC ĐỘ TRUY VẤN OntoKG theo 3 mức độ phức tạp (cho bài báo):

  L1 — Quan hệ TRỰC TIẾP  : cho entity a, trả về mọi (r, b) với cạnh a --r--> b.
  L2 — Quan hệ GIÁN TIẾP  : cho entity a, trả về mọi c đạt được đúng 2 bước
                            a -> b -> c (loại c là láng giềng trực tiếp, c != a).
  L3 — Quan hệ PHỨC TẠP   : cho cặp (a, f) KHÔNG có đường đi trong <= DEPTH bước,
                            truy vấn phải duyệt cạn không gian tìm kiếm (BFS
                            depth-capped) rồi kết luận "không có quan hệ"
                            — trường hợp xấu nhất (worst case).

So sánh 3 phương pháp trên CÙNG tập truy vấn:
  1) NaiveScan  — quét tuyến tính danh sách triple (không index), đại diện cho
                  truy vấn trực tiếp trên file/CSV.
  2) LocalIndex — index kề (hash adjacency) trong RAM: phương pháp của OntoKG
                  (LocalKGRetriever, không cần database).
  3) NetworkX   — thư viện đồ thị phổ biến (MultiDiGraph), tham chiếu.

Chỉ số: mean / median / P95 / P99 latency (ms), throughput (QPS), kích thước
kết quả trung bình. Seed cố định (42) để tái lập.

Chạy:  python OntoKG/benchmark_query_speed.py [--n 1000] [--n-naive 20]
                                              [--depth 3] [--rebuild]
Kết quả ghi vào Results_Score/kg_query_benchmark.txt (+ .csv).
"""
import argparse
import json
import pickle
import random
import statistics
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from module9_local_retrieval import SEMANTIC_RELATIONS  # noqa: E402

TRIPLES_JSONL = BASE_DIR / "data" / "module4_triples.jsonl"
CACHE_PKL     = BASE_DIR / "data" / "kg" / "bench_adj_cache.pkl"
OUT_TXT       = BASE_DIR / "Results_Score" / "kg_query_benchmark.txt"
OUT_CSV       = BASE_DIR / "Results_Score" / "kg_query_benchmark.csv"
SEM_SET       = set(SEMANTIC_RELATIONS)


# ────────────────────────────────────────────────────────────────
#  1) Nạp KG (chỉ cạnh ngữ nghĩa entity-entity), cache cho lần sau
# ────────────────────────────────────────────────────────────────
def load_graph(rebuild=False):
    if CACHE_PKL.exists() and not rebuild:
        print(f"[load] cache: {CACHE_PKL}")
        with open(CACHE_PKL, "rb") as f:
            return pickle.load(f)
    print(f"[load] quét {TRIPLES_JSONL} (một lần, sẽ cache)...")
    triples = []
    t0 = time.time()
    with open(TRIPLES_JSONL, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            h, r, tl = t.get("head_uri", ""), t.get("relation", ""), t.get("tail_uri", "")
            if h and tl and r in SEM_SET:
                triples.append((h, r, tl))
            if ln % 2_000_000 == 0:
                print(f"  ... {ln:,} dòng, {len(triples):,} cạnh ngữ nghĩa ({time.time()-t0:.0f}s)")
    adj = defaultdict(list)
    nodes = set()
    for h, r, tl in triples:
        adj[h].append((r, tl))
        nodes.add(h)
        nodes.add(tl)
    adj = dict(adj)
    data = {"triples": triples, "adj": adj, "nodes": sorted(nodes)}
    CACHE_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PKL, "wb") as f:
        pickle.dump(data, f, protocol=4)
    print(f"[load] xong {time.time()-t0:.0f}s — cache: {CACHE_PKL}")
    return data


# ────────────────────────────────────────────────────────────────
#  2) Ba phương pháp truy vấn (cùng ngữ nghĩa, khác cấu trúc dữ liệu)
# ────────────────────────────────────────────────────────────────
class LocalIndex:
    """Index kề hash trong RAM — phương pháp của OntoKG."""
    name = "LocalIndex (OntoKG)"

    def __init__(self, data):
        self.adj = data["adj"]

    def l1(self, a):
        return self.adj.get(a, [])

    def l2(self, a):
        direct = {t for _, t in self.adj.get(a, [])}
        out = set()
        for _, b in self.adj.get(a, []):
            for _, c in self.adj.get(b, []):
                if c != a and c not in direct:
                    out.add(c)
        return out

    def l3(self, a, f, depth):
        visited = {a}
        frontier = deque([(a, 0)])
        while frontier:
            u, d = frontier.popleft()
            if d >= depth:
                continue
            for _, v in self.adj.get(u, []):
                if v == f:
                    return True
                if v not in visited:
                    visited.add(v)
                    frontier.append((v, d + 1))
        return False


class NaiveScan:
    """Quét tuyến tính danh sách triple — baseline 'không index'."""
    name = "NaiveScan (không index)"

    def __init__(self, data):
        self.triples = data["triples"]

    def l1(self, a):
        return [(r, t) for h, r, t in self.triples if h == a]

    def l2(self, a):
        direct = {t for h, _, t in self.triples if h == a}
        out = set()
        for h, _, t in self.triples:          # quét lần 2
            if h in direct and t != a and t not in direct:
                out.add(t)
        return out

    def l3(self, a, f, depth):
        frontier = {a}
        visited = {a}
        for _ in range(depth):                # mỗi bước sâu = 1 lần quét
            nxt = set()
            for h, _, t in self.triples:
                if h in frontier and t not in visited:
                    if t == f:
                        return True
                    nxt.add(t)
            visited |= nxt
            frontier = nxt
            if not frontier:
                break
        return False


class NXGraph:
    """NetworkX MultiDiGraph — thư viện đồ thị phổ biến, tham chiếu."""
    name = "NetworkX 3.x"

    def __init__(self, data):
        import networkx as nx
        self.nx = nx
        g = nx.MultiDiGraph()
        for h, r, t in data["triples"]:
            g.add_edge(h, t, rel=r)
        self.g = g

    def l1(self, a):
        if a not in self.g:
            return []
        return [(d["rel"], t) for _, t, d in self.g.out_edges(a, data=True)]

    def l2(self, a):
        if a not in self.g:
            return set()
        direct = set(self.g.successors(a))
        out = set()
        for b in direct:
            for c in self.g.successors(b):
                if c != a and c not in direct:
                    out.add(c)
        return out

    def l3(self, a, f, depth):
        if a not in self.g:
            return False
        lengths = self.nx.single_source_shortest_path_length(self.g, a, cutoff=depth)
        return f in lengths


# ────────────────────────────────────────────────────────────────
#  3) Sinh tập truy vấn (dùng CHUNG cho mọi phương pháp)
# ────────────────────────────────────────────────────────────────
def build_query_sets(data, n, depth, rng):
    adj, nodes = data["adj"], data["nodes"]
    heads = [h for h, lst in adj.items() if lst]

    q1 = rng.sample(heads, min(n, len(heads)))

    idx = LocalIndex(data)
    q2 = []
    tried = 0
    while len(q2) < n and tried < n * 50:
        a = rng.choice(heads)
        tried += 1
        if idx.l2(a):
            q2.append(a)

    q3 = []
    tried = 0
    while len(q3) < n and tried < n * 50:
        a, f = rng.choice(heads), rng.choice(nodes)
        tried += 1
        if a != f and not idx.l3(a, f, depth):
            q3.append((a, f))
    return q1, q2, q3


# ────────────────────────────────────────────────────────────────
#  4) Đo thời gian
# ────────────────────────────────────────────────────────────────
def bench(fn, queries, unpack=False):
    lat, sizes = [], []
    for q in queries:
        t0 = time.perf_counter()
        res = fn(*q) if unpack else fn(q)
        lat.append((time.perf_counter() - t0) * 1000.0)   # ms
        try:
            sizes.append(len(res))
        except TypeError:
            sizes.append(0)                                # bool (L3)
    stats = {
        "n": len(lat),
        "mean": statistics.fmean(lat),
        "median": statistics.median(lat),
        "p95": sorted(lat)[max(0, int(0.95 * len(lat)) - 1)],
        "p99": sorted(lat)[max(0, int(0.99 * len(lat)) - 1)],
        "qps": 1000.0 / statistics.fmean(lat) if lat else 0.0,
        "avg_size": statistics.fmean(sizes) if sizes else 0.0,
    }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="số truy vấn mỗi mức (index/NX)")
    ap.add_argument("--n-naive", type=int, default=20, help="số truy vấn cho NaiveScan (chậm)")
    ap.add_argument("--depth", type=int, default=3, help="độ sâu BFS tối đa cho L3")
    ap.add_argument("--rebuild", action="store_true", help="bỏ cache, quét lại triples")
    ap.add_argument("--skip-naive", action="store_true")
    ap.add_argument("--skip-nx", action="store_true")
    args = ap.parse_args()

    rng = random.Random(42)
    data = load_graph(rebuild=args.rebuild)
    n_nodes, n_edges = len(data["nodes"]), len(data["triples"])
    rel_hist = defaultdict(int)
    for _, r, _ in data["triples"]:
        rel_hist[r] += 1
    avg_deg = n_edges / max(1, len(data["adj"]))
    print(f"[KG] {n_nodes:,} entity | {n_edges:,} cạnh ngữ nghĩa | "
          f"out-degree TB (head) = {avg_deg:.2f}")

    print(f"[query] sinh tập truy vấn (n={args.n}, depth={args.depth})...")
    q1, q2, q3 = build_query_sets(data, args.n, args.depth, rng)
    print(f"[query] L1={len(q1)} | L2={len(q2)} | L3={len(q3)} cặp không-quan-hệ")

    methods = [LocalIndex(data)]
    if not args.skip_nx:
        print("[setup] dựng NetworkX graph...")
        methods.append(NXGraph(data))
    if not args.skip_naive:
        methods.append(NaiveScan(data))

    rows = []
    for m in methods:
        is_naive = isinstance(m, NaiveScan)
        k = args.n_naive if is_naive else args.n
        for level, queries, fn, unpack in [
            ("L1 trực tiếp",  q1[:k], m.l1, False),
            ("L2 gián tiếp",  q2[:k], m.l2, False),
            ("L3 không-qh",   [(a, f, args.depth) for a, f in q3[:k]], m.l3, True),
        ]:
            print(f"[bench] {m.name:26s} | {level} (n={len(queries)}) ...", flush=True)
            s = bench(fn, queries, unpack=unpack)
            rows.append((m.name, level, s))

    # ── In bảng + ghi file ──
    header = (f"{'Phương pháp':28s} {'Mức truy vấn':14s} {'n':>5s} "
              f"{'mean(ms)':>9s} {'median':>8s} {'P95':>8s} {'P99':>8s} "
              f"{'QPS':>10s} {'|kq|TB':>7s}")
    lines = [
        "=" * len(header),
        "BENCHMARK TỐC ĐỘ TRUY VẤN OntoKG (3 mức độ phức tạp)",
        f"KG: {n_nodes:,} entity, {n_edges:,} cạnh ngữ nghĩa "
        f"({', '.join(f'{r}:{c:,}' for r, c in sorted(rel_hist.items(), key=lambda x: -x[1]))})",
        f"L3 BFS depth <= {args.depth}; seed=42; máy: CPU (không GPU)",
        "=" * len(header),
        header,
        "-" * len(header),
    ]
    for name, level, s in rows:
        lines.append(f"{name:28s} {level:14s} {s['n']:>5d} "
                     f"{s['mean']:>9.3f} {s['median']:>8.3f} {s['p95']:>8.3f} "
                     f"{s['p99']:>8.3f} {s['qps']:>10.1f} {s['avg_size']:>7.1f}")
    lines.append("=" * len(header))
    report = "\n".join(lines)
    print("\n" + report)

    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.write("method,level,n,mean_ms,median_ms,p95_ms,p99_ms,qps,avg_result_size\n")
        for name, level, s in rows:
            f.write(f"{name},{level},{s['n']},{s['mean']:.4f},{s['median']:.4f},"
                    f"{s['p95']:.4f},{s['p99']:.4f},{s['qps']:.2f},{s['avg_size']:.2f}\n")
    print(f"\n[save] {OUT_TXT}\n[save] {OUT_CSV}")


if __name__ == "__main__":
    main()
