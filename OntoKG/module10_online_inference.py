"""Module 10: Build the subgraph of a new article at test time.

Two modes, with the same checkpoint and the same graph built on train + val:

  offline: link the entities of the test article to the graph (read-only). The subgraph holds
           only entities and relations that are already in the graph.
  online : offline + new entities (with PhoBERT embeddings) and new relations extracted from
           the test article.

Modules 2 (NER + concepts), 3 (linking) and 4 (relations) are reused; features and relations
of known entities come from LocalKGRetriever. Subgraphs are cached by hash(mode||text), so
only the first test run extracts entities.

This module loads large models: use a GPU.

Dependencies: torch, transformers, underthesea
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from OntoKG.module9_local_retrieval import (
    LocalKGRetriever, RELATION_TO_ID, SEMANTIC_RELATIONS,
)

LOGGER = logging.getLogger("module10_online_inference")
if not LOGGER.handlers:
    LOGGER.setLevel(logging.INFO)
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.addHandler(_h)

# Default NER model (same as module 2)
DEFAULT_NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"
DEFAULT_EMB_MODEL = "vinai/phobert-base-v2"


def _rebuild_registry_emb_index(registry) -> None:
    """Rebuild the embedding index, which EntityRegistry.load() does not restore."""
    try:
        from OntoKG.module3_entity_linking import EMB_MATCH_LABELS
    except Exception:
        EMB_MATCH_LABELS = {"PER", "ORG", "LOC"}
    n = 0
    for uri, emb in getattr(registry, "embeddings", {}).items():
        info = registry.uri_info.get(uri, {})
        label = info.get("label", "MISC")
        if label in EMB_MATCH_LABELS:
            try:
                registry._emb_add(uri, label, np.asarray(emb, dtype=np.float32))
                n += 1
            except Exception:
                pass
    LOGGER.info("Rebuilt registry embedding index: %d vectors", n)


class OnlineKGAugmenter:
    """Extract and link the entities and relations of a text, then build its subgraph.

    mode = 'offline' (read-only graph) or 'online' (adds new entities and relations).
    """

    def __init__(
        self,
        data_dir: str,
        entity_emb_path: str,
        entity_idx_path: str,
        device: str = "cuda",
        ner_model_name: str = DEFAULT_NER_MODEL,
        emb_model_name: str = DEFAULT_EMB_MODEL,
        use_wikidata: bool = False,  # off by default: faster and deterministic
        use_phonlp: bool = False,
        similarity_threshold: float = 0.95,  # stricter than in module 3
        embedding_dim: int = 768,
        use_cache: bool = True,
    ):
        if not HAS_TORCH:
            raise RuntimeError("torch is required: pip install torch")
        self.embedding_dim = embedding_dim
        data_dir = str(data_dir)

        # 1) Graph built on train + val
        triples_jsonl = str(Path(entity_emb_path).resolve().parent.parent / "module4_triples.jsonl")
        self.kg = LocalKGRetriever(
            entity_emb_path=entity_emb_path, entity_idx_path=entity_idx_path,
            triples_jsonl=triples_jsonl, embedding_dim=embedding_dim,
        )
        self.kg_emb = self.kg.emb
        self.kg_uri_to_idx = self.kg.uri_to_idx
        self.edges_by_head = self.kg.edges_by_head
  # None = nodes are not filtered
        self.trusted = getattr(self.kg, "trusted", None)

        # 2) Module 2: NER + concepts
        from OntoKG.module2_ner_concept import Module2NerConceptExtractor
        ontology_concepts = self._load_ontology_concepts(data_dir)
        self.m2 = Module2NerConceptExtractor(
            ontology_concepts=ontology_concepts,
            use_underthesea_ner=True,
            use_phobert_ner=True,
            phobert_model_name=ner_model_name,
            use_phonlp=use_phonlp,
            concept_embedding_model_name=emb_model_name,
        )

        # 3) Module 3: linking, with the train + val registry (read-only)
        from OntoKG.module3_entity_linking import Module3EntityLinker, EntityRegistry
        self.m3 = Module3EntityLinker(
            embedding_model=emb_model_name, device=device,
            wikidata_cache_path=os.path.join(data_dir, "wikidata_cache.json"),
            similarity_threshold=similarity_threshold,
            use_wikidata=use_wikidata, use_embedding_matching=True,
        )
        reg_path = os.path.join(data_dir, "entity_registry.pkl")
        if os.path.exists(reg_path):
            self.m3.registry = EntityRegistry.load(reg_path)
            _rebuild_registry_emb_index(self.m3.registry)
        else:
            LOGGER.warning("%s not found: linking will create new URIs that rarely match the graph.", reg_path)

        # 4) Module 4: relations
        from OntoKG.module4_relation_extraction import Module4RelationExtractor
        self.m4 = Module4RelationExtractor()

        # Subgraph cache and coverage counters
        self.use_cache = use_cache
        self._cache_path = os.path.join(data_dir, "test_sg_cache.pkl")
        self._cache: Dict[str, Any] = {}
        if use_cache and os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, "rb") as f:
                    self._cache = pickle.load(f)
                LOGGER.info("Test subgraph cache loaded: %d items from %s",
                            len(self._cache), self._cache_path)
            except Exception as e:
                LOGGER.warning("Could not read the cache (%s); ignored.", e)
                self._cache = {}
        self._n_total = 0
        self._n_nonempty = 0

        # Ontology ablations, applied after the cache so that it can be reused:
        #   OKG_DROP_RELATIONS="relatedTo,occursAt": remove these relation types
        #   OKG_UNTYPE_EDGES=1  : merge all relation types into one
        #   OKG_NO_EDGES=1      : keep the entities, remove all edges
        #   OKG_EMPTY_SUBGRAPH=1: empty subgraph (control)
        from OntoKG.module9_local_retrieval import RELATION_TO_ID as _R2I
        _drop = os.environ.get("OKG_DROP_RELATIONS", "").strip()
        self._iv_drop_ids = ({_R2I[r.strip()] for r in _drop.split(",") if r.strip() in _R2I}
                             if _drop else set())
        self._iv_untype     = os.environ.get("OKG_UNTYPE_EDGES", "") == "1"
        self._iv_noedge     = os.environ.get("OKG_NO_EDGES", "") == "1"
        self._iv_empty      = os.environ.get("OKG_EMPTY_SUBGRAPH", "") == "1"
        self._iv_generic_id = _R2I.get("relatedTo", 0)
        if self._iv_drop_ids or self._iv_untype or self._iv_noedge or self._iv_empty:
            LOGGER.info("[ONTOLOGY-INTERVENTION] drop=%s | untype=%s | no_edges=%s | empty=%s",
                        _drop or "-", self._iv_untype, self._iv_noedge, self._iv_empty)

    def _apply_ontology_intervention(self, sg):
        """Apply the ontology ablations to a copy of the subgraph (the cache is not modified)."""
        if sg is None or self._iv_empty:
            return None
        if not (self._iv_drop_ids or self._iv_untype or self._iv_noedge):
            return sg
        sg = dict(sg)
        ei = np.asarray(sg["edge_index"])
        et = np.asarray(sg["edge_type"])
        if self._iv_noedge or ei.size == 0:
            sg["edge_index"] = np.zeros((2, 0), dtype=np.int64)
            sg["edge_type"]  = np.zeros((0,), dtype=np.int64)
            return sg
        if self._iv_drop_ids:
            keep = ~np.isin(et, list(self._iv_drop_ids))
            ei, et = ei[:, keep], et[keep]
        if self._iv_untype:
            et = np.full_like(et, self._iv_generic_id)
        sg["edge_index"], sg["edge_type"] = ei, et
        return sg

    @staticmethod
    def _cache_key(text: str, mode: str) -> str:
        # The subgraph radius is part of the cache key (hops = 1 keeps the original key)
        _hops = os.environ.get("OKG_SUBGRAPH_HOPS", "1")
        _tag = mode if _hops == "1" else f"{mode}|hops{_hops}"
        return hashlib.md5(f"{_tag}||{text or ''}".encode("utf-8")).hexdigest()

    @staticmethod
    def _load_ontology_concepts(data_dir: str) -> List[Dict[str, Any]]:
        path = Path(data_dir) / "ontology" / "ontology_v1.1.json"
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("concepts", []) or data.get("classes", []) or []
            if isinstance(data, list):
                return data
        except Exception as e:
            LOGGER.warning("Could not read the ontology concepts: %s", e)
        return []

    # Text -> (linked entities, triples)
    def process_text(self, text: str, title: str = "", topic_list: Optional[List[str]] = None) -> Dict[str, Any]:
        record = {
            "article_id": "__online__",
            "title": title or "",
            "summary": "",
            "content": text or "",
            "full_text": text or "",
            "topic_list": topic_list or [],
            "cleaned_keywords": [],
        }
        r2 = self.m2.process_record(record)  # + ner_entities, concept_mentions
        r3 = self.m3.process_record(r2)  # + URI and embedding of each entity
        _, triples = self.m4.process_record(r3)  # relations
        return {"linked": r3, "triples": triples}

    # Subgraph of one text
    def build_subgraph(self, processed: Dict[str, Any], mode: str = "offline") -> Optional[Dict[str, Any]]:
        linked = processed["linked"]
        triples = processed["triples"]

        # Entities (NER + concepts), one per URI
        ent_emb: Dict[str, Optional[np.ndarray]] = {}
        order: List[str] = []
        for ent in list(linked.get("ner_entities", [])) + list(linked.get("concept_mentions", [])):
            uri = ent.get("uri")
            if not uri:
                continue
            if uri not in ent_emb:
                emb = ent.get("embedding")
                ent_emb[uri] = (np.asarray(emb, dtype=np.float32)
                                if emb is not None else None)
                order.append(uri)

        # Known and trusted entities
        def _is_known_trusted(u: str) -> bool:
            if u not in self.kg_uri_to_idx:
                return False
            return self.trusted is None or u in self.trusted

        known = {u for u in order if _is_known_trusted(u)}

        if mode == "offline":
            node_uris = [u for u in order if u in known]  # entities already in the graph
        else:  # online
            # Also keep the new entities
            node_uris = [u for u in order if (u in known) or (u not in self.kg_uri_to_idx)]

        if not node_uris:
            return None

        # Two hops: add trusted neighbours, as in module 9
        _hops = int(os.environ.get("OKG_SUBGRAPH_HOPS", "1"))
        if _hops >= 2:
            _max_nb = int(os.environ.get("OKG_HOP2_MAX_NEIGHBORS", "5"))
            _in = set(node_uris)
            for u in list(node_uris):
                if u not in known:
                    continue
                _added = 0
                for tl, _rid in self.edges_by_head.get(u, ()):
                    if _added >= _max_nb:
                        break
                    if tl in _in or not _is_known_trusted(tl):
                        continue
                    _in.add(tl); node_uris.append(tl); known.add(tl); _added += 1

        uri_to_local = {u: i for i, u in enumerate(node_uris)}

        # Node features: graph embedding if known, PhoBERT if new, zeros otherwise
        feat = np.zeros((len(node_uris), self.embedding_dim), dtype=np.float32)
        for u, i in uri_to_local.items():
            if u in self.kg_uri_to_idx:
                j = self.kg_uri_to_idx[u]
                if 0 <= j < self.kg_emb.shape[0]:
                    feat[i] = self.kg_emb[j]
            elif ent_emb.get(u) is not None and ent_emb[u].shape[0] == self.embedding_dim:
                feat[i] = ent_emb[u]

        heads, tails, etypes, seen = [], [], [], set()

        def _add_edge(h_uri, t_uri, rid):
            if h_uri in uri_to_local and t_uri in uri_to_local:
                key = (uri_to_local[h_uri], uri_to_local[t_uri], rid)
                if key not in seen:
                    seen.add(key)
                    heads.append(key[0]); tails.append(key[1]); etypes.append(rid)

        # (a) Relations of the graph between known nodes
        for u in node_uris:
            if u in known:
                for tl, rid in self.edges_by_head.get(u, ()):  # noqa
                    _add_edge(u, tl, rid)

        # (b) Online: new relations extracted from the article
        if mode == "online":
            for tr in triples:
                rel = getattr(tr, "relation", None) if not isinstance(tr, dict) else tr.get("relation")
                h_uri = getattr(tr, "head_uri", None) if not isinstance(tr, dict) else tr.get("head_uri")
                t_uri = getattr(tr, "tail_uri", None) if not isinstance(tr, dict) else tr.get("tail_uri")
                if rel in RELATION_TO_ID:
                    _add_edge(h_uri, t_uri, RELATION_TO_ID[rel])

        edge_index = (np.array([heads, tails], dtype=np.int64)
                      if heads else np.zeros((2, 0), dtype=np.int64))
        edge_type = np.array(etypes, dtype=np.int64) if etypes else np.zeros((0,), dtype=np.int64)
        return {
            "uris": node_uris, "node_feat": feat,
            "edge_index": edge_index, "edge_type": edge_type,
            "labels": [""] * len(node_uris),
        }

    def subgraph_to_torch(self, sg: Dict[str, Any]):
        return self.kg.subgraph_to_torch(sg)

    # kg_batch for a batch of texts (used by the tester)
    def build_kg_batch(self, texts: List[str], mode: str = "offline") -> List[Optional[Dict[str, Any]]]:
        kg_batch: List[Optional[Dict[str, Any]]] = []
        dirty = False
        for txt in texts:
            key = self._cache_key(txt or "", mode) if self.use_cache else None
            if self.use_cache and key in self._cache:
                sg = self._cache[key]  # numpy dict or None
            else:
                try:
                    processed = self.process_text(txt or "")
                    sg = self.build_subgraph(processed, mode=mode)
                except Exception as e:
                    LOGGER.debug("Online augment failed for 1 doc: %s", e)
                    sg = None
                if self.use_cache:
                    self._cache[key] = sg
                    dirty = True
            sg_eff = self._apply_ontology_intervention(sg)
            # Coverage of the subgraphs that reach the model
            self._n_total += 1
            if sg_eff is not None and len(sg_eff.get("uris", [])) > 0:
                self._n_nonempty += 1
            kg_batch.append(self.subgraph_to_torch(sg_eff) if sg_eff is not None else None)
        if dirty:
            self._save_cache()
        return kg_batch

    def _save_cache(self) -> None:
        if not self.use_cache:
            return
        try:
            with open(self._cache_path, "wb") as f:
                pickle.dump(self._cache, f)
        except Exception as e:
            LOGGER.debug("Could not save the cache: %s", e)

    def close(self):
        if self._n_total > 0:
            pct = 100.0 * self._n_nonempty / self._n_total
            LOGGER.info("Test KG coverage: %d/%d articles have a non-empty subgraph (%.1f%%)",
                        self._n_nonempty, self._n_total, pct)
            if pct < 20.0:
                LOGGER.warning("LOW coverage (<20%%): the graph hardly contributes at test time. "
                               "Try mode='online', relax the filter, or check the linking step.")
        self._save_cache()
        try:
            self.kg.close()
        except Exception:
            pass
