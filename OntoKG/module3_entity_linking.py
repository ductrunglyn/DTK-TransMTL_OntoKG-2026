"""Module 3: Entity Linking
Input : ./data/module2_ner_concept.jsonl    (output of module 2)
Output: ./data/module3_entity_linked.jsonl  (entities with a URI)
        ./data/entity_registry.pkl          (registry: URI -> entity information)
        ./data/wikidata_cache.json          (cached Wikidata results)

Each entity goes through these steps until one succeeds:
  1. Match its normalised surface form in the registry
  2. Look it up on Wikidata (LOC / ORG / PER only, cached)
  3. Match it to a registered entity by PhoBERT cosine similarity
  4. Create a new internal URI
"""
from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import pickle
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
except Exception:
    torch = None
    AutoModel = None
    AutoTokenizer = None

LOGGER = logging.getLogger("module3_entity_linking")
if not LOGGER.handlers:
    LOGGER.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.addHandler(h)

# Constants
BASE_URI     = "http://transmtl.vn/ent"
TOPIC_URI    = "http://transmtl.vn/onto/topic"
ONTO_URI     = "http://transmtl.vn/onto"
WD_URI       = "http://www.wikidata.org/entity"

WHITESPACE_RE = re.compile(r"\s+")
CONTROL_RE    = re.compile(r"[\u200b\u200c\u200d\ufeff]")

# Labels looked up on Wikidata (TIME / MISC / EVENT are skipped)
WIKIDATA_ENABLED_LABELS = {"LOC", "PER", "ORG"}

# Labels matched by embedding (step 3). Concepts (MISC) are left out: they are numerous,
# rarely identical, and make matching slow.
EMB_MATCH_LABELS = {"LOC", "PER", "ORG"}

# Words in a Wikidata description that confirm the entity type
WIKIDATA_TYPE_HINTS: Dict[str, List[str]] = {
    "LOC": [
        # Vietnamese
        "thành phố", "tỉnh", "quốc gia", "địa danh", "huyện", "xã",
        "thị xã", "thị trấn",
        # English
        "city", "province", "country", "district", "municipality",
        "region", "commune", "capital", "town", "village", "island",
        "territory", "prefecture", "state", "county", "ward",
        "city in", "province in", "district in", "capital of",
    ],
    "PER": [
        "người", "nhà", "chính khách", "diễn viên",
        "human", "person", "politician", "actor", "scientist",
        "athlete", "official", "leader", "director", "minister",
        "president", "general", "businessman", "singer", "writer",
        "journalist", "researcher", "professor", "engineer",
    ],
    "ORG": [
        "tổ chức", "công ty", "bộ", "viện", "cơ quan", "tập đoàn",
        "organization", "company", "ministry", "university",
        "institution", "agency", "corporation", "association",
        "committee", "department", "bureau", "school", "hospital",
        "foundation", "bank", "enterprise", "group", "authority",
    ],
}

# Normalisation
def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFC", text)
    text = CONTROL_RE.sub("", text)
    text = text.replace("\xa0", " ")
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_key(text: str) -> str:
    """Registry key: lower-case, strip surrounding punctuation, collapse spaces."""
    text = normalize_text(text).lower()
    text = re.sub(r"^[\W_]+|[\W_]+$", "", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def make_uri(surface: str) -> str:
    """Create an internal URI from the surface form (first 8 characters of its MD5)."""
    h = hashlib.md5(normalize_key(surface).encode()).hexdigest()[:8]
    return f"{BASE_URI}/{h}"


def load_alias_map(path: Optional[str]) -> Dict[str, str]:
    """Read the alias dictionary and return normalize_key(alias) -> canonical name.

    Two JSON layouts are accepted:
      {"Hà Nội": ["HN", "TP Hà Nội", "Thủ đô"]}             (canonical -> list of aliases)
      {"HN": "Hà Nội", "TP.HCM": "Thành phố Hồ Chí Minh"}   (alias -> canonical)
    """
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        LOGGER.warning("Alias file %s not found; alias dictionary skipped.", path)
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        LOGGER.warning("Could not read alias file %s: %s", path, e)
        return {}

    amap: Dict[str, str] = {}
    for key, val in raw.items():
        if isinstance(val, list):                 # canonical -> [alias, ...]
            canonical = str(key)
            amap[normalize_key(canonical)] = canonical
            for alias in val:
                if alias:
                    amap[normalize_key(alias)] = canonical
        elif val:                                 # alias -> canonical
            amap[normalize_key(key)] = str(val)
    return amap


def segment_for_phobert(text: str) -> str:
    """Word-segment with underthesea (PhoBERT needs underscores)."""
    text = normalize_text(text)
    if not text:
        return text
    try:
        from underthesea import word_tokenize
        out = word_tokenize(text, format="text")
        return WHITESPACE_RE.sub(" ", normalize_text(out)).strip()
    except Exception:
        return text


# Wikidata linker (with a file cache)
CONTACT_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+|https?://\S+")


class WikidataLinker:
    """Query the Wikidata wbsearchentities API:
      - results are cached in a file
      - requests are spaced to respect the Wikimedia limits: 200 per minute if WIKIDATA_CONTACT
        holds an email address or a web page, 10 per minute otherwise
        (https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits)
      - blocked or failed requests are sent again after a pause; failures are never cached
      - the entity type is checked against the description
    """

    WIKIDATA_API = "https://www.wikidata.org/w/api.php"
    REQUEST_INTERVAL = 0.35  # seconds between requests, with contact details
    REQUEST_INTERVAL_NO_CONTACT = 6.5  # without contact details
    RETRY_WAITS = (5, 10, 20, 40, 60)  # seconds to wait before each retry
    MAX_FAILURES_IN_A_ROW = 3  # stop the program after this many failed requests in a row
    # Temporary errors that the API returns with HTTP status 200
    TEMPORARY_API_ERRORS = ("ratelimited", "maxlag", "readonly", "internal_api_error")

    def __init__(self, cache_path: str = "./data/wikidata_cache.json"):
        self.cache_path = Path(cache_path)
        self._cache: Dict[str, Optional[str]] = {}  # key -> wikidata_id or None
        self._last_request = 0.0
        self.failures = 0  # requests given up because of errors
        self._failures_in_a_row = 0

        self.contact = os.environ.get("WIKIDATA_CONTACT", "").strip()
        if self.contact and not (self.contact.isascii() and CONTACT_RE.search(self.contact)):
            LOGGER.warning("WIKIDATA_CONTACT must be an email address or a web page; "
                           "ignored value: %s", self.contact)
            self.contact = ""
        self.headers = {
            "User-Agent": f"TransMTL-OntoKG/1.0 ({self.contact or 'Vietnamese news research'})"
        }
        self.interval = (self.REQUEST_INTERVAL if self.contact
                         else self.REQUEST_INTERVAL_NO_CONTACT)
        self._load_cache()

    def _load_cache(self):
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                LOGGER.info("Loaded Wikidata cache: %d entries", len(self._cache))
            except Exception as e:
                LOGGER.warning("Failed to load Wikidata cache: %s", e)

    def save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _rate_limit(self):
        if not self._last_request and not self.contact:
            LOGGER.warning("WIKIDATA_CONTACT is not set, so only about 9 requests per minute "
                           "can be sent to Wikidata, which is very slow. See 'Wikidata contact' in README.md.")
        elapsed = time.time() - self._last_request
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)
        self._last_request = time.time()

    def _request(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send one request; if it is blocked or the network fails, wait and send it again.

        Returns None if it still fails: the caller must NOT cache that result.
        """
        reason = ""
        for wait in (*self.RETRY_WAITS, None):
            self._rate_limit()
            retry_after = ""
            try:
                resp = requests.get(
                    self.WIKIDATA_API, params=params, timeout=8, headers=self.headers,
                )
                if resp.status_code in (400, 414):
                    return {}  # invalid request (e.g. name too long): retrying is useless
                retry_after = resp.headers.get("Retry-After", "")
                resp.raise_for_status()
                data = resp.json()
                error = data.get("error", {}).get("code", "")
                if not error.startswith(self.TEMPORARY_API_ERRORS):
                    self._failures_in_a_row = 0
                    return data
                reason = error
            except requests.HTTPError as e:
                reason = f"HTTP {e.response.status_code}"
            except (requests.RequestException, ValueError) as e:
                reason = type(e).__name__
            if wait is not None:
                if retry_after.isdigit():
                    wait = max(wait, int(retry_after))
                LOGGER.warning("No answer from Wikidata (%s); retrying in %d seconds.", reason, wait)
                time.sleep(wait)

        self.failures += 1
        self._failures_in_a_row += 1
        if self._failures_in_a_row >= self.MAX_FAILURES_IN_A_ROW:
            self.save_cache()
            raise SystemExit(
                f"ERROR: Wikidata lookup failed ({reason}). The results obtained so far are kept in "
                f"{self.cache_path}. Check the network and WIKIDATA_CONTACT, then resume as described "
                f"in the 'Troubleshooting' section of README.md."
            )
        return None

    def _search(self, query: str, lang: str = "vi") -> Optional[List[Dict[str, Any]]]:
        """Return None if the lookup failed (different from [], which means no result)."""
        data = self._request({
            "action": "wbsearchentities",
            "search": query,
            "language": lang,
            "type": "item",
            "format": "json",
            "limit": 5,
        })
        return None if data is None else data.get("search", [])

    def _type_matches(self, description: str, label: str) -> bool:
        desc_lower = description.lower()
        hints = WIKIDATA_TYPE_HINTS.get(label, [])
        return any(h in desc_lower for h in hints)

    def lookup(self, surface: str, label: str) -> Optional[str]:
        """Return the Wikidata Q-ID (e.g. 'Q1748') or None if there is no match.
        Results are cached in a file.
        """
        if label not in WIKIDATA_ENABLED_LABELS:
            return None

        cache_key = f"{label}::{normalize_key(surface)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        results = self._search(surface)
        if results is None:
            return None  # lookup failed: do not cache, so that the next run tries again
        wikidata_id = None

        for item in results:
            desc = item.get("description", "")
            if not desc:
                # No description: accept LOC only (fewer false positives)
                if label == "LOC":
                    wikidata_id = item["id"]
                    break
            elif self._type_matches(desc, label):
                wikidata_id = item["id"]
                break

        self._cache[cache_key] = wikidata_id
        return wikidata_id

    def get_aliases(self, wikidata_id: str, langs=("vi", "en")) -> List[str]:
        """Return the label and the "also known as" names of a Q-ID (cached).

        All variants of a name (e.g. Q1748 -> 'Hà Nội', 'Hanoi', ...) can then be registered under
        one URI, so later mentions match in step 1.
        """
        if not wikidata_id:
            return []
        cache_key = f"ALIASES::{wikidata_id}"
        if cache_key in self._cache:
            return self._cache[cache_key] or []

        data = self._request({
            "action": "wbgetentities",
            "ids": wikidata_id,
            "props": "labels|aliases",
            "languages": "|".join(langs),
            "format": "json",
        })
        if data is None:
            return []  # lookup failed: do not cache, so that the next run tries again
        surfaces: List[str] = []
        try:
            ent = data.get("entities", {}).get(wikidata_id, {})
            for lang in langs:
                lab = ent.get("labels", {}).get(lang, {}).get("value")
                if lab:
                    surfaces.append(lab)
                for al in ent.get("aliases", {}).get(lang, []):
                    if al.get("value"):
                        surfaces.append(al["value"])
        except Exception as e:
            LOGGER.debug("Wikidata aliases error for %s: %s", wikidata_id, e)

        seen, out = set(), []
        for s in surfaces:
            s = normalize_text(s)
            k = normalize_key(s)
            if s and k not in seen:
                seen.add(k)
                out.append(s)
        self._cache[cache_key] = out
        return out


# PhoBERT encoder
class EmbeddingEncoder:
    """Encode text into a 768-d vector with PhoBERT (mean pooling, cached in memory)."""

    def __init__(
        self,
        model_name: str = "vinai/phobert-base-v2",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None
        self._cache: Dict[str, np.ndarray] = {}

        if torch is None or AutoTokenizer is None:
            LOGGER.warning("torch/transformers not found: entity embeddings are disabled.")
            return
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
            if device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()
            LOGGER.info("Loaded embedding model: %s on %s", model_name, device)
        except Exception as e:
            LOGGER.warning("Failed to load embedding model: %s", e)
            LOGGER.warning("Could not load %s: entities will have NO embedding. This model "
                           "requires access on Hugging Face: see 'PhoBERT access' in README.md.",
                           model_name)

    @property
    def available(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def encode(self, text: str) -> Optional[np.ndarray]:
        if not self.available:
            return None
        key = normalize_key(text)
        if key in self._cache:
            return self._cache[key]

        seg = segment_for_phobert(text)
        if not seg:
            return None
        try:
            inputs = self.tokenizer(
                seg, return_tensors="pt", truncation=True, max_length=64, padding=True
            )
            if self.device == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}
            with torch.no_grad():
                out = self.model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
            arr = emb[0].cpu().numpy()
            self._cache[key] = arr
            return arr
        except Exception as e:
            LOGGER.debug("Encode failed for '%s': %s", text, e)
            return None

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (na * nb))


# Entity registry
class EntityRegistry:
    """Store all known entities, with lookup by normalised surface form (O(1)) and by cosine
    similarity of the embeddings. Saved as a .pkl file.
    """

    def __init__(self):
        # Key -> URI
        self.surface_to_uri: Dict[str, str] = {}
        # URI -> metadata
        self.uri_info: Dict[str, Dict[str, Any]] = {}
        # URI -> embedding
        self.embeddings: Dict[str, np.ndarray] = {}

        # Normalised embeddings in a pre-allocated buffer (doubled when full), so that a search is
        # one matrix product over the entities with the same label
        self._emb_buf: Optional[np.ndarray] = None  # (capacity, D) float32, normalised
        self._emb_cap: int = 0
        self._emb_n: int = 0
        self._emb_uris: List[str] = []  # URI of each buffer row
        self._label_idx: Dict[str, List[int]] = {}  # label -> buffer rows

    # --- Lookup ---
    def get_uri_by_surface(self, norm_key: str) -> Optional[str]:
        return self.surface_to_uri.get(norm_key)

    def _emb_add(self, uri: str, label: str, emb: np.ndarray):
        """Add one normalised embedding to the search index."""
        v = np.asarray(emb, dtype=np.float32)
        n = np.linalg.norm(v)
        if n < 1e-9:
            return
        v = v / n
        D = v.shape[0]
        if self._emb_buf is None:
            self._emb_cap = 1024
            self._emb_buf = np.zeros((self._emb_cap, D), dtype=np.float32)
        if self._emb_n >= self._emb_cap:
            self._emb_cap *= 2
            new_buf = np.zeros((self._emb_cap, D), dtype=np.float32)
            new_buf[: self._emb_n] = self._emb_buf[: self._emb_n]
            self._emb_buf = new_buf
        row = self._emb_n
        self._emb_buf[row] = v
        self._emb_uris.append(uri)
        self._label_idx.setdefault(label, []).append(row)
        self._emb_n += 1

    def get_uri_by_embedding(
        self, emb: np.ndarray, threshold: float = 0.92, label: Optional[str] = None
    ) -> Optional[str]:
        """Best cosine match among the entities with the same label (all entities if label is None).
        Returns its URI if the similarity is >= threshold.
        """
        if self._emb_buf is None or self._emb_n == 0:
            return None
        q = np.asarray(emb, dtype=np.float32)
        nq = np.linalg.norm(q)
        if nq < 1e-9:
            return None
        q = q / nq

        if label is not None:
            rows = self._label_idx.get(label)
            if not rows:
                return None
            sub = self._emb_buf[rows]
            sims = sub @ q
            j = int(np.argmax(sims))
            return self._emb_uris[rows[j]] if sims[j] >= threshold else None

        mat = self._emb_buf[: self._emb_n]
        sims = mat @ q
        j = int(np.argmax(sims))
        return self._emb_uris[j] if sims[j] >= threshold else None

    # --- Registration ---
    def register(
        self,
        norm_key: str,
        uri: str,
        surface: str,
        label: str,
        uri_source: str,
        wikidata_id: Optional[str] = None,
        emb: Optional[np.ndarray] = None,
    ):
        """Register a new entity or update the statistics of a known one."""
        self.surface_to_uri[norm_key] = uri

        if uri not in self.uri_info:
            self.uri_info[uri] = {
                "uri": uri,
                "label": label,
                "canonical_surface": surface,
                "surface_forms": set(),
                "wikidata_id": wikidata_id,
                "uri_source": uri_source,
                "count": 0,
            }
        info = self.uri_info[uri]
        info["surface_forms"].add(surface)
        info["count"] += 1

        if emb is not None and uri not in self.embeddings:
            self.embeddings[uri] = emb
            # Index proper names only; concepts would make the buffer large and the search slow
            if label in EMB_MATCH_LABELS:
                self._emb_add(uri, label, emb)

    # --- Save / load ---
    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        serializable = {}
        for uri, info in self.uri_info.items():
            serializable[uri] = {**info, "surface_forms": list(info["surface_forms"])}
        with open(path, "wb") as f:
            pickle.dump(
                {"uri_info": serializable, "surface_to_uri": self.surface_to_uri,
                 "embeddings": self.embeddings},
                f,
            )
        LOGGER.info("Registry saved: %d entities → %s", len(self.uri_info), path)

    @classmethod
    def load(cls, path: str) -> "EntityRegistry":
        reg = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        reg.surface_to_uri = data.get("surface_to_uri", {})
        reg.embeddings = data.get("embeddings", {})
        for uri, info in data.get("uri_info", {}).items():
            info["surface_forms"] = set(info.get("surface_forms", []))
            reg.uri_info[uri] = info
        LOGGER.info("Registry loaded: %d entities from %s", len(reg.uri_info), path)
        return reg


# Main linker
class Module3EntityLinker:
    """Assign URIs to the entities, concepts, topics and the article of each module 2 record."""

    def __init__(
        self,
        embedding_model: str = "vinai/phobert-base-v2",
        device: str = "cpu",
        wikidata_cache_path: str = "./data/wikidata_cache.json",
        similarity_threshold: float = 0.92,
        use_wikidata: bool = True,
        use_embedding_matching: bool = True,
        alias_dict_path: Optional[str] = None,  # manual alias dictionary
        ingest_wikidata_aliases: bool = True,  # register Wikidata aliases
    ):
        self.registry = EntityRegistry()
        self.wikidata = WikidataLinker(cache_path=wikidata_cache_path) if use_wikidata else None
        self.encoder = EmbeddingEncoder(model_name=embedding_model, device=device)
        self.sim_threshold = similarity_threshold
        self.use_wikidata = use_wikidata
        self.use_embedding = use_embedding_matching and self.encoder.available

        # Use aliases.json next to this module if no path is given
        if alias_dict_path is None:
            _default = Path(__file__).with_name("aliases.json")
            alias_dict_path = str(_default) if _default.exists() else None
        self.alias_map = load_alias_map(alias_dict_path)
        if self.alias_map:
            LOGGER.info("Loaded %d manual aliases from %s", len(self.alias_map), alias_dict_path)

        # Q-IDs whose aliases are already registered
        self.ingest_wd_aliases = ingest_wikidata_aliases
        self._aliases_ingested: set = set()

    # --- Wikidata aliases ---
    def _ingest_wikidata_aliases(self, uri: str, wikidata_id: str, label: str):
        if not (self.ingest_wd_aliases and self.use_wikidata and self.wikidata):
            return
        if uri in self._aliases_ingested:
            return
        self._aliases_ingested.add(uri)
        for alias in self.wikidata.get_aliases(wikidata_id):
            k = normalize_key(alias)
            # Do not overwrite a key that already points to a URI
            if k and k not in self.registry.surface_to_uri:
                self.registry.register(k, uri, alias, label, "wikidata_alias",
                                       wikidata_id, None)

    # --- Link one entity ---
    def _link_one(
        self,
        surface: str,
        label: str,
        needs_review_labels: set = frozenset({"PER", "ORG"}),
    ) -> Dict[str, Any]:
        """Returns {uri, uri_source, wikidata_id, needs_review, embedding}."""
        # Replace a known alias by its canonical name first ("HN" -> "Hà Nội")
        if self.alias_map:
            canonical = self.alias_map.get(normalize_key(surface))
            if canonical:
                surface = canonical

        norm_key = normalize_key(surface)
        emb = self.encoder.encode(surface) if self.use_embedding else None

        # Step 1: surface form in the registry
        uri = self.registry.get_uri_by_surface(norm_key)
        if uri:
            info = self.registry.uri_info[uri]
            self.registry.register(norm_key, uri, surface, label, info["uri_source"],
                                   info.get("wikidata_id"), emb)
            return {
                "uri": uri,
                "uri_source": info["uri_source"],
                "wikidata_id": info.get("wikidata_id"),
                "needs_review": False,
                "embedding": emb.tolist() if emb is not None else None,
            }

        # Step 2: Wikidata
        wikidata_id = None
        if self.use_wikidata and self.wikidata and label in WIKIDATA_ENABLED_LABELS:
            wikidata_id = self.wikidata.lookup(surface, label)

        if wikidata_id:
            uri = f"{WD_URI}/{wikidata_id}"
            self.registry.register(norm_key, uri, surface, label, "wikidata", wikidata_id, emb)
            self._ingest_wikidata_aliases(uri, wikidata_id, label)
            return {
                "uri": uri,
                "uri_source": "wikidata",
                "wikidata_id": wikidata_id,
                "needs_review": False,
                "embedding": emb.tolist() if emb is not None else None,
            }

        # Step 3: embedding similarity (proper names with the same label)
        if emb is not None and self.use_embedding and label in EMB_MATCH_LABELS:
            matched_uri = self.registry.get_uri_by_embedding(
                emb, self.sim_threshold, label=label
            )
            if matched_uri:
                info = self.registry.uri_info[matched_uri]
                self.registry.register(norm_key, matched_uri, surface, label,
                                       info["uri_source"], info.get("wikidata_id"), emb)
                return {
                    "uri": matched_uri,
                    "uri_source": info["uri_source"],
                    "wikidata_id": info.get("wikidata_id"),
                    "needs_review": False,
                    "embedding": emb.tolist() if emb is not None else None,
                }

        # Step 4: new internal URI
        uri = make_uri(surface)
        needs_review = label in needs_review_labels
        self.registry.register(norm_key, uri, surface, label, "new", None, emb)
        return {
            "uri": uri,
            "uri_source": "new",
            "wikidata_id": None,
            "needs_review": needs_review,
            "embedding": emb.tolist() if emb is not None else None,
        }

    # --- Process one record ---
    def process_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        article_id = record.get("article_id", "")
        topic_list = record.get("topic_list", [])

        # Named entities
        linked_entities: List[Dict[str, Any]] = []
        for ent in record.get("ner_entities", []):
            link = self._link_one(ent["surface"], ent["label"])
            linked_entities.append({**ent, **link})

        # Concepts (label "MISC")
        linked_concepts: List[Dict[str, Any]] = []
        for con in record.get("concept_mentions", []):
            link = self._link_one(con["concept"], "MISC")
            linked_concepts.append({**con, **link})

        # Article and topics
        article_uri = f"http://transmtl.vn/article/{article_id}"
        topic_uris  = [f"{TOPIC_URI}/{t}" for t in topic_list]

        out = dict(record)
        out["ner_entities"]    = linked_entities
        out["concept_mentions"] = linked_concepts
        out["article_uri"]     = article_uri
        out["topic_uris"]      = topic_uris

        return out

    # --- Process a file ---
    def link_all(
        self,
        input_jsonl: str,
        output_jsonl: str,
        registry_pkl: str,
        wikidata_cache_json: str,
        save_every: int = 500,
    ):
        input_path  = Path(input_jsonl)
        output_path = Path(output_jsonl)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        errors, processed = 0, 0

        with input_path.open("r", encoding="utf-8") as fin, \
             output_path.open("w", encoding="utf-8") as fout:

            for line_no, line in enumerate(fin, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    out    = self.process_record(record)
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    processed += 1
                except Exception as e:
                    LOGGER.exception("Failed at line %d: %s", line_no, e)
                    errors += 1

                if processed % save_every == 0:
                    self.registry.save(registry_pkl)
                    if self.wikidata:
                        self.wikidata.save_cache()
                    LOGGER.info("Progress: %d processed, %d errors", processed, errors)

        self.registry.save(registry_pkl)
        if self.wikidata:
            self.wikidata.save_cache()
            if self.wikidata.failures:
                LOGGER.warning("%d Wikidata requests failed and were not saved; "
                               "run module 3 again to retry them.", self.wikidata.failures)
        LOGGER.info("Done. %d processed, %d errors → %s", processed, errors, output_jsonl)


if __name__ == "__main__":
    DATA = os.environ.get("OKG_DATA_DIR", "./data")
    device = os.environ.get("OKG_DEVICE", "cuda")
    linker = Module3EntityLinker(
        embedding_model="vinai/phobert-base-v2",
        device=device,
        wikidata_cache_path=os.path.join(DATA, "wikidata_cache.json"),
        similarity_threshold=0.92,
        use_wikidata=True,
        # OKG_EMB_MATCH=0 turns off embedding matching (step 3)
        use_embedding_matching=os.environ.get("OKG_EMB_MATCH", "1").lower()
                                not in ("0", "false", "no", "off"),
        alias_dict_path=os.environ.get("OKG_ALIAS_JSON", None),
        # OKG_WD_ALIASES=0 turns off the Wikidata aliases
        ingest_wikidata_aliases=os.environ.get("OKG_WD_ALIASES", "1").lower()
                                 not in ("0", "false", "no", "off"),
    )

    linker.link_all(
        input_jsonl=os.path.join(DATA, "module2_ner_concept.jsonl"),
        output_jsonl=os.path.join(DATA, "module3_entity_linked.jsonl"),
        registry_pkl=os.path.join(DATA, "entity_registry.pkl"),
        wikidata_cache_json=os.path.join(DATA, "wikidata_cache.json"),
        save_every=500,
    )