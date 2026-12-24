"""Central configuration of the TransMTL + OntoKG pipeline.

Edit this file (data paths, OntoKG on/off) and conf.py (model hyper-parameters),
then run everything with one command:

    python main.py                 # split -> ontokg -> train -> test
    python main.py --stage train   # one stage only
    python main.py --skip-existing # skip steps whose output already exists

Most paths can also be set with an environment variable of the same name, e.g.
    RAW_DATA_CSV=/other/file.csv python main.py
"""
import os

import conf as _cfg


def _env(key, default):
    return os.environ.get(key, default)


# --- 1. Input data ---
# Paths are relative to the repository root; run every command from there.
# Columns needed: title, summary, content, publish_time, topic, cleaned_keywords
RAW_DATA_CSV = _env(
    "RAW_DATA_CSV",
    "./data/tintuc_gen_final.csv",
)
# Vietnamese fastText vectors (cc.vi.300.bin); see "fastText vectors" in README.md
PRETRAINED_VEC = _env(
    "PRETRAINED_VEC",
    "./word_embedding_pretrain/cc.vi.300.bin",
)

# --- 2. Working folders ---
SPLIT_DIR = _env("SPLIT_DIR", "./data_split")  # train/val/test/trainval.csv
DATA_DIR  = _env("OKG_DATA_DIR", "./data")  # all OntoKG artifacts
SAVE_DIR  = _env("SAVE_DIR", "./Results_Score")
SAVE_PATH = _env("SAVE_PATH", os.path.join(SAVE_DIR, "BestModel.pt"))

# Split ratios
VAL_RATIO  = 0.2
TEST_RATIO = 0.2
SEED       = 42

# --- 3. OntoKG ---
# True  = TransMTL + OntoKG (build the graph first: --stage ontokg)
# False = TransMTL baseline, no graph needed
USE_ONTOKG = True

# How the graph is used at test time (only when USE_ONTOKG = True):
#   "offline": link the entities of the test article to the train+val graph (read-only)
#   "online" : offline + add the new entities and relations of the test article
#   "static" : look up by article_id (only for articles that are already in the graph)
TEST_MODE      = _env("TEST_MODE", "offline")

# Device for the heavy modules (3: linking, 7: embeddings)
OKG_DEVICE = _env("OKG_DEVICE", _cfg.DEVICE)


# --- 4. Derived paths (no need to edit) ---
def _p(*parts):
    return os.path.join(*parts)


TRAIN_CSV    = _p(SPLIT_DIR, "train.csv")
VAL_CSV      = _p(SPLIT_DIR, "val.csv")
TEST_CSV     = _p(SPLIT_DIR, "test.csv")
TRAINVAL_CSV = _p(SPLIT_DIR, "trainval.csv")

# The data are split once (split_dataset.py). The BPE vocabulary and OntoKG are built on
# trainval.csv only; test.csv is held out, so no test article is in the graph.
TRAIN_DATA_CSV = TRAIN_CSV
VAL_DATA_CSV   = VAL_CSV
TEST_DATA_CSV  = TEST_CSV
TOKENIZER_CSV  = TRAINVAL_CSV

# Outputs of OntoKG modules 1-7
M1_OUT          = _p(DATA_DIR, "preprocessed_articles.jsonl")
M2_OUT          = _p(DATA_DIR, "module2_ner_concept.jsonl")
M3_OUT          = _p(DATA_DIR, "module3_entity_linked.jsonl")
M4_TRIPLES      = _p(DATA_DIR, "module4_triples.jsonl")
KG_DIR          = _p(DATA_DIR, "kg")
KGE_DIR         = _p(DATA_DIR, "kge")
ONTOLOGY_DIR    = _p(DATA_DIR, "ontology")
ENTITY_INDEX    = _p(KG_DIR, "entity_index.pkl")
PYKEEN_TSV      = _p(KG_DIR, "pykeen_triples.tsv")
ENTITY_EMB      = _p(KGE_DIR, "entity_embeddings.pt")
ENTITY_IDX_JSON = _p(KGE_DIR, "entity_to_idx.json")

# Execution order of the OntoKG modules
ONTOKG_MODULES = [
    "OntoKG/module1_preprocess.py",
    "OntoKG/module2_ner_concept.py",
    "OntoKG/module3_entity_linking.py",
    "OntoKG/module4_relation_extraction.py",
    "OntoKG/module5_kg_construction.py",
    "OntoKG/module6_ontology_learning.py",
    "OntoKG/module7_kge_training.py",
]
# Output file that tells --skip-existing whether a module has finished
ONTOKG_MODULE_OUTPUTS = {
    "OntoKG/module1_preprocess.py":         M1_OUT,
    "OntoKG/module2_ner_concept.py":        M2_OUT,
    "OntoKG/module3_entity_linking.py":     M3_OUT,
    "OntoKG/module4_relation_extraction.py": M4_TRIPLES,
    "OntoKG/module5_kg_construction.py":    PYKEEN_TSV,
    "OntoKG/module6_ontology_learning.py":  _p(ONTOLOGY_DIR, "ontology_v1.1.json"),
    "OntoKG/module7_kge_training.py":       ENTITY_EMB,
}


def ensure_dirs():
    """Create the output folders."""
    for d in (SPLIT_DIR, DATA_DIR, KG_DIR, KGE_DIR, ONTOLOGY_DIR,
              os.path.dirname(SAVE_PATH) or "."):
        os.makedirs(d, exist_ok=True)


def ontokg_env():
    """Environment variables that pass the paths above to the OntoKG modules."""
    env = os.environ.copy()
    env["OKG_DATA_DIR"]   = DATA_DIR
    env["OKG_INPUT_CSV"]  = TRAINVAL_CSV
    env["OKG_DEVICE"]     = OKG_DEVICE
    return env
