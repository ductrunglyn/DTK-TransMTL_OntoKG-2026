"""Subgraph retrieval from files; no graph database is needed.

Loads the outputs of modules 4 and 7 and indexes them in memory:
    get_article_subgraph(article_id) -> {uris, node_feat, edge_index, edge_type, labels}
    subgraph_to_torch(sg)            -> {x, edge_index, edge_type, uris, labels}
    close()

Input:
  entity_emb_path   : data/kge/entity_embeddings.pt   (N x 768, module 7)
  entity_idx_path   : data/kge/entity_to_idx.json     (URI -> index)
  triples_jsonl     : data/module4_triples.jsonl      (module 4)

Dependencies: torch, numpy
"""
from __future__ import annotations

import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

LOGGER = logging.getLogger("module9_local_retrieval")
if not LOGGER.handlers:
    LOGGER.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.addHandler(h)

ARTICLE_PREFIX = "http://transmtl.vn/article/"

# Semantic relations, named as in module4_triples.jsonl.
# Do NOT change the order: checkpoints were trained with these relation ids.
SEMANTIC_RELATIONS = [
    "occursAt", "occursOn", "organizedBy", "participatesIn",
    "locatedIn", "manages", "hasPart", "causedBy", "relatedTo",
]
RELATION_TO_ID = {rel: i for i, rel in enumerate(SEMANTIC_RELATIONS)}
HAS_ENTITY_REL = "hasEntity"

# Graph filter: drop relations with low confidence and rare entities of source "new".
# Set FILTER_KG = False to turn it off.
FILTER_KG        = True
MIN_EDGE_CONF    = 0.5  # drop a relation below this confidence
MIN_ENTITY_COUNT = 2  # drop a "new" entity that occurs less often
TRUSTED_SOURCES  = {"wikidata", "wikidata_alias"}  # always kept


class LocalKGRetriever:
    """Look up the subgraph of an article by article_id."""

    def __init__(self, entity_emb_path: str, entity_idx_path: str,
                 triples_jsonl: str, embedding_dim: int = 768):
        if not HAS_TORCH:
            raise RuntimeError("Can torch: pip install torch")
        self.dim = embedding_dim
        # Subgraph radius:
        #   OKG_SUBGRAPH_HOPS=1 (default): the entities of the article and the edges between them
        #   OKG_SUBGRAPH_HOPS=2: also trusted neighbours, at most OKG_HOP2_MAX_NEIGHBORS per node
        import os as _os
        self.subgraph_hops = int(_os.environ.get("OKG_SUBGRAPH_HOPS", "1"))
        self.hop2_max_nb   = int(_os.environ.get("OKG_HOP2_MAX_NEIGHBORS", "5"))
        if self.subgraph_hops >= 2:
            LOGGER.info("Subgraph radius = %d hops (max %d neighbours per node)",
                        self.subgraph_hops, self.hop2_max_nb)

        # 1) Embedding matrix and URI -> index
        emb_path, idx_path = Path(entity_emb_path), Path(entity_idx_path)
        if not emb_path.exists():
            raise FileNotFoundError(f"entity_embeddings.pt not found: {emb_path}")
        if not idx_path.exists():
            raise FileNotFoundError(f"entity_to_idx.json not found: {idx_path}")
        mat = torch.load(str(emb_path), map_location="cpu")
        self.emb = mat.numpy().astype(np.float32) if hasattr(mat, "numpy") else np.asarray(mat, np.float32)
        with open(idx_path, "r", encoding="utf-8") as f:
            self.uri_to_idx: Dict[str, int] = json.load(f)
        LOGGER.info("Local KG: loaded embeddings %s, %d URIs", self.emb.shape, len(self.uri_to_idx))

        # 2) One pass over the triples: article -> entities, and semantic edges
        tri_path = Path(triples_jsonl)
        if not tri_path.exists():
            raise FileNotFoundError(f"module4_triples.jsonl not found: {tri_path}")
        self.article_entities: Dict[str, List[str]] = defaultdict(list)
        self.edges_by_head: Dict[str, List[tuple]] = defaultdict(list)  # head -> [(tail, relation id)]
        n_he = n_sem = 0
        with open(tri_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line)
                h, rel, tl = t.get("head_uri", ""), t.get("relation", ""), t.get("tail_uri", "")
                if not (h and rel and tl):
                    continue
                if rel == HAS_ENTITY_REL and h.startswith(ARTICLE_PREFIX):
                    self.article_entities[h[len(ARTICLE_PREFIX):]].append(tl)
                    n_he += 1
                elif rel in RELATION_TO_ID:
                    if FILTER_KG and float(t.get("confidence", 1.0)) < MIN_EDGE_CONF:
                        continue
                    self.edges_by_head[h].append((tl, RELATION_TO_ID[rel]))
                    n_sem += 1
        LOGGER.info("Local KG: %d articles, %d hasEntity edges, %d semantic edges",
                    len(self.article_entities), n_he, n_sem)

        # 3) Trusted URIs: from Wikidata/aliases, or with count >= MIN_ENTITY_COUNT.
        # None means that nodes are not filtered.
        self.trusted = None
        if FILTER_KG:
            ent_index_path = tri_path.parent / "kg" / "entity_index.pkl"
            if ent_index_path.exists():
                try:
                    with open(ent_index_path, "rb") as f:
                        ent_index = pickle.load(f)
                    trusted = set()
                    for uri, item in ent_index.items():
                        info = item.get("info", {}) if isinstance(item, dict) else {}
                        src = info.get("uri_source", "new")
                        cnt = info.get("count", info.get("occurrence_count",
                                       info.get("occurrence", 0))) or 0
                        if src in TRUSTED_SOURCES or int(cnt) >= MIN_ENTITY_COUNT:
                            trusted.add(uri)
                    self.trusted = trusted
                    LOGGER.info("Local KG: entity filter -> %d/%d trusted URIs (count>=%d or wikidata)",
                                len(trusted), len(ent_index), MIN_ENTITY_COUNT)
                except Exception as e:
                    LOGGER.warning("Could not read entity_index; nodes are not filtered: %s", e)
            else:
                LOGGER.warning("%s not found: nodes are not filtered (edges still are).",
                               ent_index_path)

    def close(self):
        pass

    def _empty_subgraph(self) -> Dict[str, Any]:
        return {
            "uris": [], "node_feat": np.zeros((0, self.dim), dtype=np.float32),
            "edge_index": np.zeros((2, 0), dtype=np.int64),
            "edge_type": np.zeros((0,), dtype=np.int64), "labels": [],
        }

    def get_article_subgraph(self, article_id: str) -> Dict[str, Any]:
        """Return the subgraph of one article."""
        ents = self.article_entities.get(str(article_id))
        if not ents:
            return self._empty_subgraph()

        # Nodes: unique entities of the article, in order of appearance
        seen, uris = set(), []
        for u in ents:
            if u not in seen:
                seen.add(u); uris.append(u)
        # Keep trusted entities only
        if self.trusted is not None:
            uris = [u for u in uris if u in self.trusted]
            if not uris:
                return self._empty_subgraph()

        # Two hops: add trusted neighbours
        if self.subgraph_hops >= 2:
            base = list(uris)
            in_set = set(uris)
            for u in base:
                added = 0
                for tl, _rid in self.edges_by_head.get(u, ()):
                    if added >= self.hop2_max_nb:
                        break
                    if tl in in_set:
                        continue
                    if self.trusted is not None and tl not in self.trusted:
                        continue
                    in_set.add(tl); uris.append(tl); added += 1
        uri_to_local = {u: i for i, u in enumerate(uris)}

        feat = np.zeros((len(uris), self.dim), dtype=np.float32)
        for i, u in enumerate(uris):
            j = self.uri_to_idx.get(u)
            if j is not None and 0 <= j < self.emb.shape[0]:
                feat[i] = self.emb[j]

        # Edges: semantic relations between these nodes, without duplicates
        heads, tails, etypes, edge_seen = [], [], [], set()
        for u in uris:
            for tl, rid in self.edges_by_head.get(u, ()):  # noqa
                if tl in uri_to_local:
                    key = (uri_to_local[u], uri_to_local[tl], rid)
                    if key in edge_seen:
                        continue
                    edge_seen.add(key)
                    heads.append(key[0]); tails.append(key[1]); etypes.append(rid)

        edge_index = (np.array([heads, tails], dtype=np.int64)
                      if heads else np.zeros((2, 0), dtype=np.int64))
        edge_type = np.array(etypes, dtype=np.int64) if etypes else np.zeros((0,), dtype=np.int64)
        return {
            "uris": uris, "node_feat": feat,
            "edge_index": edge_index, "edge_type": edge_type,
            "labels": [""] * len(uris),  # not used by the model
        }

    def subgraph_to_torch(self, sg: Dict[str, Any]):
        if not HAS_TORCH:
            raise RuntimeError("Can torch: pip install torch")
        return {
            "x":          torch.tensor(sg["node_feat"], dtype=torch.float32),
            "edge_index": torch.tensor(sg["edge_index"], dtype=torch.long),
            "edge_type":  torch.tensor(sg["edge_type"], dtype=torch.long),
            "uris":       sg["uris"],
            "labels":     sg["labels"],
        }
