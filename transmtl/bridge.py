"""Bridge between the TransMTL dataset and OntoKG: article_id -> subgraph -> kg_batch.

Usage:
    bridge = OntoKGBridge(
        d_model=300, enabled=use_ontokg,
        entity_emb_path="data/kge/entity_embeddings.pt",
        entity_idx_path="data/kge/entity_to_idx.json",
    )
    kg_batch = bridge.build_kg_batch(article_ids)   # None if enabled=False
    out = model(inp=src, tar=tgt, labels=labels, task="both",
                training=True, kg_batch=kg_batch)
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
    """Fetch the subgraph of every article in a batch."""

    def __init__(self, d_model=300, enabled=True,
                 entity_emb_path=None, entity_idx_path=None):
        self.enabled = enabled
        self.d_model = d_model
        self.retriever = None
        # Training-time controls: does the gain come from the knowledge or from the architecture?
        #   OKG_ABLATE_EMPTY=1   : empty subgraphs during training
        #   OKG_ABLATE_SHUFFLE=1 : real subgraphs assigned to the wrong articles
        import os as _os
        self._ablate_empty   = _os.environ.get("OKG_ABLATE_EMPTY", "") == "1"
        self._ablate_shuffle = _os.environ.get("OKG_ABLATE_SHUFFLE", "") == "1"
        if self._ablate_empty or self._ablate_shuffle:
            import random as _r
            self._rng = _r.Random(42)
            print(f"[KG-ABLATE] empty={self._ablate_empty} | shuffle={self._ablate_shuffle} "
                  f"(training-time control)")
        # Ontology ablations. module10 reads the same variables at test time:
        #   OKG_DROP_RELATIONS="relatedTo,..." : remove these relation types
        #   OKG_UNTYPE_EDGES=1                 : merge all relation types into one
        #   OKG_NO_EDGES=1                     : keep the entities, remove all edges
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

        from OntoKG.module9_local_retrieval import LocalKGRetriever
        if not entity_emb_path or not entity_idx_path:
            raise ValueError(
                "OntoKGBridge needs entity_emb_path + entity_idx_path "
                "(vd data/kge/entity_embeddings.pt, data/kge/entity_to_idx.json)")
        # module4_triples.jsonl is in the parent folder of kge/
        data_dir = Path(entity_emb_path).resolve().parent.parent
        triples_jsonl = data_dir / "module4_triples.jsonl"
        # Entity embeddings have 768 dimensions; GraphEncoder projects them to d_model
        self.retriever = LocalKGRetriever(
            entity_emb_path=entity_emb_path, entity_idx_path=entity_idx_path,
            triples_jsonl=str(triples_jsonl), embedding_dim=768,
        )

    def build_kg_batch(self, article_ids: List[str]) -> Optional[List[Optional[Dict[str, Any]]]]:
        """article_ids: ids of the articles in the batch.
        Returns one subgraph per article, or None if OntoKG is off.
        """
        if not self.enabled or self.retriever is None:
            return None

        # Control: empty graph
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

        # Control: permute the subgraphs within the batch
        if getattr(self, "_ablate_shuffle", False) and len(kg_batch) > 1:
            idx = list(range(len(kg_batch)))
            self._rng.shuffle(idx)
            kg_batch = [kg_batch[i] for i in idx]

        # Ontology ablations, applied to the edges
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