# ontokg_data_bridge.py
"""
Cau noi giua dataset TransMTL va OntoKG (Neo4j).
Mat xich con thieu de tich hop: tu article_id -> truy van Neo4j -> kg_batch.

Cach dung trong transmtl/train.py / transmtl/tester.py:

    from transmtl.bridge import OntoKGBridge

    bridge = OntoKGBridge(
        uri="bolt://localhost:7687", user="neo4j", password="password",
        d_model=300, enabled=use_ontokg,
    )

    # Trong vong lap batch (dataset da tra them article_ids):
    kg_batch = bridge.build_kg_batch(article_ids)   # None neu enabled=False
    out = model(inp=src, tar=tgt, labels=labels, task="both",
                training=True, kg_batch=kg_batch)

    # Cuoi chuong trinh:
    bridge.close()
"""
from pathlib import Path
from typing import List, Optional, Dict, Any

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class OntoKGBridge:
    """Truy van subgraph tu Neo4j cho ca batch, tra ve kg_batch cho TransMTL."""

    def __init__(self, uri, user, password, d_model=300,
                 database="neo4j", enabled=True,
                 backend="local", entity_emb_path=None, entity_idx_path=None):
        """backend = 'local' (doc file, KHONG can Neo4j/Docker) hoac 'neo4j'."""
        self.enabled = enabled
        self.d_model = d_model
        self.retriever = None
        # ── ĐỐI CHỨNG KG lúc TRAIN (biến môi trường) ─────────────────────
        # Trả lời câu hỏi: gain của KG đến từ NỘI DUNG tri thức hay chỉ từ
        # kiến trúc/quy trình train? Đặt trước lệnh train:
        #   OKG_ABLATE_EMPTY=1   : subgraph rỗng suốt quá trình train (KG tắt).
        #   OKG_ABLATE_SHUFFLE=1 : GIỮ subgraph nhưng gán SAI bài (KG lệch).
        #       -> nếu metric vẫn cao như KG đúng => model KHÔNG dùng nội dung
        #          KG (gain từ kiến trúc); nếu tụt => nội dung KG thực sự quan trọng.
        import os as _os
        self._ablate_empty   = _os.environ.get("OKG_ABLATE_EMPTY", "") == "1"
        self._ablate_shuffle = _os.environ.get("OKG_ABLATE_SHUFFLE", "") == "1"
        if self._ablate_empty or self._ablate_shuffle:
            import random as _r
            self._rng = _r.Random(42)
            print(f"[KG-ABLATE] empty={self._ablate_empty} | shuffle={self._ablate_shuffle} "
                  f"(đối chứng train-time)")
        # ── CAN THIỆP ONTOLOGY lúc TRAIN (V1'-V3': train lại với schema khuyết) ──
        # Dùng CÙNG tên biến môi trường với test-time (module10) để điều kiện
        # train/test đồng nhất trong một lần chạy:
        #   OKG_DROP_RELATIONS="relatedTo,..." : xoá LOẠI quan hệ khỏi schema
        #   OKG_UNTYPE_EDGES=1                 : mọi cạnh về 1 loại (mất schema)
        #   OKG_NO_EDGES=1                     : bỏ toàn bộ cạnh (chỉ thực thể)
        try:
            from OntoKG.module9_local_retrieval import RELATION_TO_ID as _R2I
        except Exception:
            _R2I = {}
        _drop = _os.environ.get("OKG_DROP_RELATIONS", "").strip()
        self._iv_drop_ids = ({_R2I[r.strip()] for r in _drop.split(",") if r.strip() in _R2I}
                             if _drop else set())
        self._iv_untype     = _os.environ.get("OKG_UNTYPE_EDGES", "") == "1"
        self._iv_noedge     = _os.environ.get("OKG_NO_EDGES", "") == "1"
        self._iv_generic_id = _R2I.get("relatedTo", 0)
        if self._iv_drop_ids or self._iv_untype or self._iv_noedge:
            print(f"[ONTOLOGY-INTERVENTION@TRAIN] drop={_drop or '-'} | "
                  f"untype={self._iv_untype} | no_edges={self._iv_noedge}")
        if not enabled:
            return

        if backend == "local":
            # KHONG can Neo4j: doc thang artifact tren dia (Module 4 + 7).
            from OntoKG.module9_local_retrieval import LocalKGRetriever
            if not entity_emb_path or not entity_idx_path:
                raise ValueError(
                    "backend='local' can entity_emb_path + entity_idx_path "
                    "(vd data/kge/entity_embeddings.pt, data/kge/entity_to_idx.json)")
            # module4_triples.jsonl nam o thu muc data goc = cha cua kge/
            data_dir = Path(entity_emb_path).resolve().parent.parent
            triples_jsonl = data_dir / "module4_triples.jsonl"
            self.retriever = LocalKGRetriever(
                entity_emb_path=entity_emb_path, entity_idx_path=entity_idx_path,
                triples_jsonl=str(triples_jsonl), embedding_dim=768,
            )
        else:
            # Import o day de backend local khong can goi neo4j
            from OntoKG.module9_neo4j_retrieval import Neo4jRetriever
            # LUU Y: entity embedding trong Neo4j la 768 chieu (tu Module 7),
            # GraphEncoder se chieu 768 -> d_model. Nen retriever giu dim=768.
            self.retriever = Neo4jRetriever(
                uri=uri, user=user, password=password,
                database=database, embedding_dim=768,
            )

    def build_kg_batch(self, article_ids: List[str]) -> Optional[List[Optional[Dict[str, Any]]]]:
        """
        article_ids: list article_id cua ca batch.
        Tra ve list subgraph (moi sample 1 phan tu) hoac None neu OntoKG tat.
        """
        if not self.enabled or self.retriever is None:
            return None

        # ĐỐI CHỨNG: KG rỗng suốt train (mô phỏng "không có nội dung KG").
        if getattr(self, "_ablate_empty", False):
            return [None] * len(article_ids)

        kg_batch = []
        for aid in article_ids:
            try:
                sg = self.retriever.get_article_subgraph(aid)
                if sg["uris"]:
                    kg_batch.append(self.retriever.subgraph_to_torch(sg))
                else:
                    kg_batch.append(None)
            except Exception:
                kg_batch.append(None)

        # ĐỐI CHỨNG: giữ subgraph nhưng gán SAI bài (hoán vị trong batch).
        # KG vẫn "có mặt" với cùng thống kê/tải fusion, chỉ sai tương ứng
        # bài↔đồ thị -> cô lập đóng góp của NỘI DUNG tri thức.
        if getattr(self, "_ablate_shuffle", False) and len(kg_batch) > 1:
            idx = list(range(len(kg_batch)))
            self._rng.shuffle(idx)
            kg_batch = [kg_batch[i] for i in idx]

        # CAN THIỆP ONTOLOGY lúc train (V1'-V3'): sửa cạnh trên tensor torch.
        if self._iv_drop_ids or self._iv_untype or self._iv_noedge:
            import torch as _t
            for sg in kg_batch:
                if sg is None:
                    continue
                if self._iv_noedge:
                    sg["edge_index"] = _t.zeros((2, 0), dtype=_t.long)
                    sg["edge_type"]  = _t.zeros((0,),  dtype=_t.long)
                    continue
                et = sg["edge_type"]
                if self._iv_drop_ids and et.numel() > 0:
                    keep = ~_t.isin(et, _t.tensor(sorted(self._iv_drop_ids), dtype=et.dtype))
                    sg["edge_index"] = sg["edge_index"][:, keep]
                    et = et[keep]
                if self._iv_untype and et.numel() > 0:
                    et = _t.full_like(et, self._iv_generic_id)
                sg["edge_type"] = et
        return kg_batch

    def close(self):
        if self.retriever is not None:
            self.retriever.close()