# TransMTL + OntoKG: Vietnamese text summarization and keyphrase extraction with an ontology-grounded knowledge graph

![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76b900)

## Description

Given a Vietnamese news article, the model produces a **summary** and a **list of keyphrases** in a single pass. This repository contains the code of the paper *TransMTL++ with gradient-isolated knowledge graph fusion for Vietnamese news summarization and keyphrase extraction*. It has two parts:

- **TransMTL**: a multi-task Transformer with a shared encoder and an MMoE layer, followed by a summary branch (decoder with a copy mechanism) and a keyphrase branch (CRF).
- **OntoKG**: a pipeline that builds a knowledge graph automatically from the training articles and feeds this knowledge to both branches of TransMTL.

TransMTL can also be run alone, as a baseline, without building the knowledge graph.

## Contents

1. [Dataset information](#dataset-information)
2. [Code information](#code-information)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Usage instructions](#usage-instructions)
6. [Configuration](#configuration)
7. [Reproducing the experiments](#reproducing-the-experiments)
8. [Methodology](#methodology)
9. [Troubleshooting](#troubleshooting)
10. [Citation](#citation)
11. [License and contributing](#license-and-contributing)

## Dataset information

**Download:** [VN-News on Mendeley Data](https://doi.org/10.17632/4tgx3wm6m3.1), DOI `10.17632/4tgx3wm6m3.1`. A copy that is already split is in a [Google Drive folder](https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing). The commands are in [Data](#data).

The corpus contains 32,521 Vietnamese news articles collected by the authors from online newspapers. Each article comes with a reference summary and reference keyphrases. The keyphrases were provided by the source and supplemented automatically so that every article has them.

| File | Articles | Use |
|---|---:|---|
| `VN-News` on Mendeley Data (`VN-News-Full.csv` on Google Drive) | 32,521 | whole corpus |
| `data_split/train.csv` | 19,513 | training |
| `data_split/val.csv` | 6,504 | validation |
| `data_split/test.csv` | 6,504 | test |
| `data_split/trainval.csv` | 26,017 | training + validation, used to build the knowledge graph |

The files are UTF-8 CSV files with one article per row. The code reads these columns:

| Column | Content | Example |
|---|---|---|
| `title` | Title | `Lịch thi lớp 10 của 63 tỉnh, thành` |
| `summary` | Reference summary | `Lịch thi lớp 10 đã được công bố...` |
| `content` | Article text | `Hầu hết địa phương tổ chức thi...` |
| `publish_time` | Publication date (missing for 1,246 articles; several date formats) | `2025-05-20` |
| `topic` | List of topic labels | `['con_nguoi', 'giao_duc']` |
| `cleaned_keywords` | Reference keyphrases, separated by commas | `lịch thi, tuyển sinh lớp 10` |
| `article_id` | Article identifier, only in `data_split/` | `art_000123` |

- The other columns (`keywords`, `keywords_list`, `removed_keywords`) are earlier stages of the keyphrase cleaning and are not used.
- The topic labels mean: `con_nguoi` people, `khoa_hoc` science, `kinh_te` economy, `giao_duc` education, `chinh_tri` politics, `y_te` health, `moi_truong` environment.
- On average an article has 662 words, a summary 31 words, and there are 4.2 keyphrases per article (words separated by spaces).

**Terms of use.** The dataset is released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; please cite it as shown in [Citation](#citation). The article texts belong to the newspapers that published them.

## Code information

```
main.py                             Single entry point
conf.py                             Hyper-parameters
pipeline_config.py                  Paths and OntoKG settings
split_dataset.py                    Train/validation/test split

transmtl/
├── model.py                        Encoder, MMoE, decoder with copying, CRF
├── fusion.py                       GraphEncoder and gated fusion blocks
├── bridge.py                       Subgraph of each article during training
├── data.py, preprocessing.py       Dataset, BPE, BIOES labels, fastText embeddings
├── train.py, losses.py             Multi-task training (PCGrad), losses
└── tester.py, evaluation.py        Beam search, ROUGE, keyphrase F1

OntoKG/
├── module1_preprocess.py           Cleaning, sentence and word segmentation
├── module2_ner_concept.py          Named entities and concepts
├── module3_entity_linking.py       Entity linking (Wikidata, aliases, PhoBERT)
├── module4_relation_extraction.py  Relation extraction
├── module5_kg_construction.py      Graph construction
├── module6_ontology_learning.py    Ontology learning (UMAP + HDBSCAN)
├── module7_kge_training.py         Entity embeddings
├── module9_local_retrieval.py      Subgraph retrieval from files
├── module10_online_inference.py    Subgraph of a new article at test time
├── benchmark_*.py                  Evaluation of the knowledge layer
├── bootstrap_significance.py       Paired bootstrap test
└── anova_robustness.py             ANOVA of the robustness study
```

## Requirements

| Component | Requirement |
|---|---|
| Operating system | Linux (tested on Ubuntu 24.04) |
| Python | 3.10; package versions are pinned in [`requirements.txt`](requirements.txt) |
| GPU | NVIDIA, 16 GB of memory or more recommended (training uses up to 11.8 GB) |
| NVIDIA driver | Support for CUDA 12.8 or later: run `nvidia-smi` and read `CUDA Version` |
| RAM | Tested with 64 GB |
| Free disk space | About 8 GB for the packages and 12 GB for fastText, plus about 60 GB to build the graph from 26,000 articles |
| Tools | `git`, `wget`, [Miniconda](https://docs.conda.io/en/latest/miniconda.html), a C++ compiler (Ubuntu: `sudo apt install build-essential`) |

## Installation

| Step | TransMTL baseline | TransMTL + OntoKG |
|---|:---:|:---:|
| [Code and environment](#code-and-environment) | ✔ | ✔ |
| [fastText vectors](#fasttext-vectors) | ✔ | ✔ |
| [Data](#data) | ✔ | ✔ |
| [PhoBERT access](#phobert-access) | | ✔ |
| [Wikidata contact](#wikidata-contact) | | ✔ |
| [Trial run](#trial-run) | | ✔ |

### Code and environment

```bash
git clone https://github.com/ductrunglyn/DTK-TransMTL_OntoKG-2026.git
cd DTK-TransMTL_OntoKG-2026

conda create -n transmtl -c conda-forge --override-channels python=3.10 -y
conda activate transmtl
pip install -r requirements.txt
```

Run every command in this document from the root folder of the repository.

**Check the installation.** The commands below create 200 artificial articles and run the whole baseline pipeline for one epoch, in less than a minute. They need neither fastText, PhoBERT nor the real data.

```bash
mkdir -p smoke_test
python - <<'EOF'
import random
import pandas as pd

random.seed(0)
places = ["Hà Nội", "Đà Nẵng", "Cần Thơ", "Hải Phòng"]
fields = ["giáo dục", "giao thông", "y tế", "du lịch"]
rows = []
for i in range(200):
    place, field = random.choice(places), random.choice(fields)
    rows.append({
        "title": f"{place} công bố kế hoạch {field} số {i}",
        "summary": f"{place} công bố kế hoạch {field} mới, áp dụng từ tháng {i % 12 + 1}.",
        "content": f"Chính quyền {place} vừa công bố kế hoạch {field} cho năm tới. "
                   f"Kế hoạch số {i} được áp dụng từ tháng {i % 12 + 1} trên toàn thành phố.",
        "publish_time": "2025-05-20",
        "topic": "['xa_hoi']",
        "cleaned_keywords": f"{place}, {field}",
    })
pd.DataFrame(rows).to_csv("smoke_test/sample.csv", index=False)
EOF

RAW_DATA_CSV=smoke_test/sample.csv SPLIT_DIR=smoke_test/split \
    python main.py --no-ontokg --epochs 1 --save-path smoke_test/model.pt
```

The installation works if the output ends with `PIPELINE FINISHED` and the file `smoke_test/model_test_results.txt` exists. The scores in this file have no meaning. The message `Vector file not found` is expected if the fastText vectors have not been downloaded yet. Remove the test folder afterwards:

```bash
rm -rf smoke_test
```

### fastText vectors

The embeddings are initialized with the Vietnamese fastText vectors `cc.vi.300.bin` (4.5 GB to download, 7.2 GB unpacked):

```bash
mkdir -p word_embedding_pretrain
wget -c -P word_embedding_pretrain https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz
gunzip word_embedding_pretrain/cc.vi.300.bin.gz
```

The result must be the file `word_embedding_pretrain/cc.vi.300.bin`. Without this file the program does not stop: it initializes the embeddings at random, and the quality is lower.

### Data

1. Open [Mendeley Data](https://doi.org/10.17632/4tgx3wm6m3.1) in a browser and download the file `VN-News` (147 MB, a CSV file without extension).
2. Move it to the place where the code expects it and create the split:

```bash
mkdir -p data
mv ~/Downloads/VN-News data/tintuc_gen_final.csv
sha256sum data/tintuc_gen_final.csv   # b70ce7e8da255a19532347f8e3f42bf436c2e4dd45fb67ab0dcf5dff1fa37a87
python main.py --stage split
```

The split uses a fixed seed (42) and gives exactly the training, validation and test sets of the paper.

**Alternative.** The [Google Drive folder](https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing) holds the same corpus and the split files:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1crU4gcElwFOpH0EFTAT-8VbaEEbtGVMd?usp=sharing"

mkdir -p data data_split
mv "Data VN-News/VN-News-Full.csv" data/tintuc_gen_final.csv
mv "Data VN-News/data_split/"*.csv data_split/
```

If `gdown` is refused by Google Drive, download the folder in a browser and move the files in the same way.

**Using your own data.** Put a CSV file with the columns `title`, `summary`, `content`, `publish_time`, `topic` and `cleaned_keywords` at `data/tintuc_gen_final.csv`, then run `python main.py --stage split`. The column `article_id` is optional; it is generated when missing and must be unique when present. Check the file first:

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/tintuc_gen_final.csv')
need = ['title', 'summary', 'content', 'publish_time', 'topic', 'cleaned_keywords']
print(len(df), 'articles; missing columns:', [c for c in need if c not in df.columns])"
```

### PhoBERT access

*Only for OntoKG.* [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) requires a Hugging Face account and acceptance of its terms:

1. Log in to Hugging Face, open the [model page](https://huggingface.co/vinai/phobert-base-v2) and accept the terms.
2. Create a token with read access on the [token page](https://huggingface.co/settings/tokens).
3. Log in on your computer and paste the token when asked:

```bash
hf auth login
```

Check the access before building the graph. This command must print `PhoBERT OK`:

```bash
python -c "
from transformers import AutoModel, AutoTokenizer
name = 'vinai/phobert-base-v2'
AutoTokenizer.from_pretrained(name, use_fast=False)
AutoModel.from_pretrained(name)
print('PhoBERT OK')"
```

### Wikidata contact

*Only for OntoKG.* Module 3 looks up people, places and organizations on Wikidata. Wikimedia, which runs Wikidata, [limits](https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits) programs without contact information to 10 requests per minute, and programs with contact information to 200 requests per minute. Declare your email address or website:

```bash
export WIKIDATA_CONTACT="your email address or website"
```

It is sent only with the requests to Wikidata. The variable is valid in the current terminal; set it again in a new one.

Check it by looking up 20 places:

```bash
python - <<'EOF'
import sys
sys.path.insert(0, "OntoKG")
from module3_entity_linking import WikidataLinker

names = ["Hà Nội", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Huế",
         "Nghệ An", "Quảng Ninh", "Thanh Hóa", "Lào Cai", "Bắc Giang",
         "Nam Định", "Thái Bình", "Đồng Nai", "Bình Dương", "Khánh Hòa",
         "Lâm Đồng", "Phú Thọ", "Hà Tĩnh", "Quảng Nam", "An Giang"]
linker = WikidataLinker()
linker._cache = {}
found = sum(linker.lookup(name, "LOC") is not None for name in names)
print(f"Found {found}/{len(names)} places")
EOF
```

The result must be 20/20 after about 15 seconds, without warnings. If `WIKIDATA_CONTACT is not set` or `HTTP 429` appears, the contact information was not accepted: the program still waits and completes the lookup, but many times more slowly.

### Trial run

*Only for OntoKG.* Building the graph from the whole corpus takes more than a day, so try it with 100 articles first. The commands below run all four stages (split, graph construction, one training epoch, test) in a separate folder `trial/`. This takes about 20 minutes, mostly for Wikidata:

```bash
mkdir -p trial
python -c "
import pandas as pd
df = pd.read_csv('data/tintuc_gen_final.csv')
df.sample(100, random_state=0).to_csv('trial/sample.csv', index=False)"

RAW_DATA_CSV=trial/sample.csv SPLIT_DIR=trial/split \
OKG_DATA_DIR=trial/kg OKG_UMAP_COMPONENTS=5 \
    python main.py --epochs 1 --save-path trial/model.pt
```

The trial run is successful if the output ends with `PIPELINE FINISHED` and does not contain `Vector file not found` (otherwise go back to [fastText vectors](#fasttext-vectors)). The scores of this run have no meaning. Remove the folder afterwards with `rm -rf trial`.

## Usage instructions

Every stage is started with `main.py`. The commands below assume that `data_split/` exists, either downloaded (see [Data](#data)) or created with `python main.py --stage split`.

### TransMTL baseline

```bash
python main.py --stage train --no-ontokg --epochs 150 \
    --save-path Results_Score/baseline.pt
python main.py --stage test --no-ontokg --save-path Results_Score/baseline.pt
```

### TransMTL + OntoKG

**Step 1. Build the knowledge graph.** This is done once. It needs Internet access to download models from Hugging Face and to query Wikidata. Complete [PhoBERT access](#phobert-access) and [Wikidata contact](#wikidata-contact) first:

```bash
python main.py --stage ontokg
```

**Step 2. Train the whole model.**

```bash
python main.py --stage train --use-ontokg --epochs 150 \
    --save-path Results_Score/full.pt
```

**Step 3. Fine-tune the keyphrase branch** and keep the rest of the model fixed.

```bash
python main.py --stage train --use-ontokg --epochs 30 \
    --finetune-from Results_Score/full_sumbest.pt --save-path Results_Score/full_v2.pt
```

**Step 4. Test.**

```bash
python main.py --stage test --use-ontokg --save-path Results_Score/full_v2.pt
```

### Running time

Estimated from real runs on one RTX 5090 GPU with 32,521 articles (26,017 for training + validation):

| Stage | Time | Peak GPU memory |
|---|---|---|
| Graph construction, modules 1–2 | about 3 hours | |
| Graph construction, module 3 | about 31 hours in the first run | |
| Graph construction, modules 4–7 | about 20 minutes | |
| Baseline training, 150 epochs | 9 hours | 10.9 GB |
| TransMTL + OntoKG training, 150 epochs | 13.5 hours | 11.8 GB |
| Fine-tuning of the keyphrase branch, 30 epochs | about 2.5 hours | 4.5 GB |
| First test on 6,504 articles | about 50 minutes | |

Module 3 is slow because it sends about 318,000 requests to Wikidata, 0.35 seconds apart. The answers are kept in `data/wikidata_cache.json`, so later runs do not repeat them. In the same way, the first test run extracts the entities of every test article, and later runs reuse `data/test_sg_cache.pkl`.

### Output files

With `--save-path Results_Score/full.pt`, these files are written next to each other:

| File | Content |
|---|---|
| `full.pt` | Checkpoint with the best combined score on the validation set |
| `full_sumbest.pt` | Checkpoint with the best validation ROUGE-1 (only with OntoKG) |
| `full_train.log` | Training log |
| `full_test_results.txt` | ROUGE-1/2/L and keyphrase precision/recall/F1 on the test set |

### Options of `main.py`

| Option | Meaning | Default |
|---|---|---|
| `--stage` | `split`, `ontokg`, `train`, `test` or `all` (the four stages in order) | `all` |
| `--use-ontokg` / `--no-ontokg` | Use the knowledge graph or not | on |
| `--save-path` | Path of the checkpoint | `Results_Score/BestModel.pt` |
| `--epochs` | Maximum number of epochs; training stops after 25 epochs without improvement | `100` |
| `--finetune-from` | Load a checkpoint and train the keyphrase branch only | |
| `--no-save-sumbest` | Do not save the `_sumbest.pt` checkpoint | |
| `--skip-existing` | Skip the split and the OntoKG modules whose output exists | |
| `--test-mode` | `offline`: the graph is read-only; `online`: new entities of the test article are added in memory; `static`: look up by article ID, only for articles that are already in the graph | `offline` |
| `--beam-size`, `--len-penalty` | Beam search settings at test time | `3`, `0.6` |
| `--dump-preds` | Write the predictions of every article to a `.pkl` file | |

## Configuration

### Paths

By default all paths are inside the repository. To use other places, set an environment variable or edit the default value in [`pipeline_config.py`](pipeline_config.py):

| Environment variable | Default | Content |
|---|---|---|
| `RAW_DATA_CSV` | `./data/tintuc_gen_final.csv` | Raw CSV file |
| `PRETRAINED_VEC` | `./word_embedding_pretrain/cc.vi.300.bin` | fastText vectors |
| `SPLIT_DIR` | `./data_split` | Split data |
| `OKG_DATA_DIR` | `./data` | Knowledge graph and intermediate files |
| `SAVE_DIR` | `./Results_Score` | Results when `--save-path` is not given |

```bash
export RAW_DATA_CSV=/path/to/news.csv
export PRETRAINED_VEC=/path/to/cc.vi.300.bin
```

The BPE vocabulary is stored in `vocab_subword/` and is rebuilt when the data change. The scripts `OntoKG/benchmark_*.py` and `OntoKG/anova_robustness.py` always use the default folders.

### Hyper-parameters

The hyper-parameters are in [`conf.py`](conf.py), for example `BATCH_SIZE`, `LR_BASE` and `LEN_IN`. The values below can also be set with environment variables; use **the same values for training and testing**:

| Environment variable | Default | Meaning |
|---|---|---|
| `TM_NUM_LAYER` | `4` | Encoder and decoder layers |
| `TM_NUM_HEADS` | `6` | Attention heads |
| `TM_DFF` | `1024` | Size of the feed-forward layer |
| `TM_DROPOUT` | `0.3` | Dropout |
| `TM_MMOE_EXPERTS` | `4` | MMoE experts |
| `TM_MMOE_DROPOUT` | `0.0` | MMoE dropout |
| `TM_MMOE_TEMP` | `2.0` | Temperature of the MMoE gates |
| `TM_MMOE_LAMBDA` | `0.0` | Weight of the MMoE gate entropy |
| `TM_SEED` | `42` | Training seed |
| `OKG_GATE_BIAS_KEY`, `OKG_GATE_BIAS_SUM` | `-3.0`, `-1.5` | Initial opening of the fusion gate in the keyphrase and summary branches |
| `OKG_KG_LR_MULT` | `0.5` | Learning-rate factor of the graph layers |

### Options for building the graph

| Environment variable | Default | Meaning |
|---|---|---|
| `WIKIDATA_CONTACT` | (empty) | Email address or website sent with the requests to Wikidata, see [Wikidata contact](#wikidata-contact) |
| `OKG_UMAP_COMPONENTS` | `50` | UMAP dimensions in module 6; use `5` with only a few hundred articles |
| `OKG_COMBINE_ALPHA` | `0.0` | Share of the TransE embedding mixed with the PhoBERT embedding; `0.0` means PhoBERT only |
| `OKG_ALIAS_JSON` | `OntoKG/aliases.json` if it exists | Optional JSON file with other names of entities, such as `{"Hà Nội": ["HN", "Thủ đô Hà Nội"]}` |

## Reproducing the experiments

The experiments are controlled by environment variables placed before the command. They need the graph built in [TransMTL + OntoKG](#transmtl--ontokg).

### Comparison with the baseline

Paired bootstrap test on the same test set:

```bash
python main.py --stage test --use-ontokg --save-path Results_Score/full_v2.pt \
    --dump-preds Results_Score/preds_full.pkl
python main.py --stage test --no-ontokg --save-path Results_Score/baseline.pt \
    --dump-preds Results_Score/preds_base.pkl
python OntoKG/bootstrap_significance.py \
    --a Results_Score/preds_full.pkl --b Results_Score/preds_base.pkl \
    --name-a Full --name-b Baseline --n-boot 10000
```

### Retraining with modified knowledge

Each row is one experiment. Together they separate the contribution of the knowledge from that of the architecture:

| Experiment | Variable for training | Variable for testing |
|---|---|---|
| Empty graph | `OKG_ABLATE_EMPTY=1` | `OKG_EMPTY_SUBGRAPH=1` |
| Knowledge assigned to the wrong articles | `OKG_ABLATE_SHUFFLE=1` | (not set) |
| Entities only, no relations | `OKG_NO_EDGES=1` | `OKG_NO_EDGES=1` |
| Relations without types | `OKG_UNTYPE_EDGES=1` | `OKG_UNTYPE_EDGES=1` |
| Without one relation type | `OKG_DROP_RELATIONS=relatedTo` | `OKG_DROP_RELATIONS=relatedTo` |

```bash
# Example: entities only, no relations
OKG_NO_EDGES=1 python main.py --stage train --use-ontokg --no-save-sumbest \
    --epochs 150 --save-path Results_Score/no_edges.pt
OKG_NO_EDGES=1 python main.py --stage test --use-ontokg \
    --save-path Results_Score/no_edges.pt
```

### Modified knowledge at inference only

Use a trained checkpoint and set the variable only for the test: `OKG_DROP_RELATIONS=relatedTo`, `OKG_UNTYPE_EDGES=1`, `OKG_NO_EDGES=1` or `OKG_EMPTY_SUBGRAPH=1`.

```bash
OKG_EMPTY_SUBGRAPH=1 python main.py --stage test --use-ontokg \
    --save-path Results_Score/full_v2.pt
```

Every test overwrites the `_test_results.txt` file of its checkpoint, so rename the file before the next experiment.

### Subgraphs extended to neighbors

```bash
OKG_SUBGRAPH_HOPS=2 python main.py --stage train --use-ontokg --no-save-sumbest \
    --epochs 150 --save-path Results_Score/hops2.pt
OKG_SUBGRAPH_HOPS=2 python main.py --stage test --use-ontokg \
    --save-path Results_Score/hops2.pt
```

### Online graph update

```bash
python main.py --stage test --use-ontokg --test-mode online \
    --save-path Results_Score/full_v2.pt
```

### Evaluation of the knowledge layer

Keep this order, because the second script uses a file written by the first one. The results are saved in `Results_Score/`.

```bash
# Speed of graph queries
python OntoKG/benchmark_query_speed.py

# Link prediction (MRR, Hits@K)
python OntoKG/benchmark_link_prediction.py

# Latency when articles are processed one by one
python OntoKG/benchmark_streaming.py --n 1000 --ckpt Results_Score/full_v2.pt

# Graph update policies
python OntoKG/benchmark_kg_update_policy.py --n 3000 --stages 5
```

### Robustness to hyper-parameters

The study has 9 configurations × 3 seeds (41, 42, 43), with 60 training epochs per run. Parameters that are not listed keep the default values of [Hyper-parameters](#hyper-parameters).

| Configuration | Environment variables |
|---|---|
| `baseline` | (not set) |
| `capacity_up` | `TM_NUM_LAYER=6 TM_NUM_HEADS=6 TM_DFF=1536` |
| `capacity_down` | `TM_NUM_LAYER=3 TM_NUM_HEADS=5 TM_DFF=768` |
| `regularization_up` | `TM_DROPOUT=0.5 TM_MMOE_DROPOUT=0.05 TM_MMOE_TEMP=1.5 TM_MMOE_LAMBDA=1e-4` |
| `regularization_down` | `TM_DROPOUT=0.2 TM_MMOE_LAMBDA=1e-5` |
| `more_experts` | `TM_MMOE_EXPERTS=6 TM_MMOE_DROPOUT=0.05` |
| `fewer_experts` | `TM_MMOE_EXPERTS=2` |
| `kg_up` | `OKG_GATE_BIAS_KEY=-1.5 OKG_GATE_BIAS_SUM=-0.5 OKG_KG_LR_MULT=1.0` |
| `kg_down` | `OKG_GATE_BIAS_KEY=-4.5 OKG_GATE_BIAS_SUM=-3.0 OKG_KG_LR_MULT=0.25` |

Name the checkpoints `Results_Score/robust/<configuration>_s<seed>.pt`, so that the analysis script finds the results:

```bash
# Example: capacity_down, seed 41. The parentheses keep the variables out of later commands.
(
  export TM_NUM_LAYER=3 TM_NUM_HEADS=5 TM_DFF=768 TM_SEED=41
  CKPT=Results_Score/robust/capacity_down_s41.pt
  python main.py --stage train --use-ontokg --no-save-sumbest --epochs 60 \
      --save-path $CKPT
  python main.py --stage test --use-ontokg --save-path $CKPT
)

# When all 27 runs are finished
python OntoKG/anova_robustness.py
```

## Methodology

```mermaid
flowchart LR
    CSV[("News articles<br/>(CSV)")]
    CSV --> E1["Modules 1–3<br/>Find and link<br/>entities"]
    E1 --> E2["Modules 4–6<br/>Extract relations,<br/>build the graph"]
    E2 --> E3["Module 7<br/>Entity<br/>embeddings"]
    E3 --> GE["GraphEncoder<br/>R-GCN × 2<br/>+ GATv2"]

    CSV --> ENC["Encoder × 4"]
    ENC --> MMOE["MMoE"]
    MMOE --> DEC["Decoder × 4<br/>+ copying"]
    MMOE --> CRF["CRF"]
    GE -- "gated fusion" --> DEC
    GE -- "gated fusion" --> CRF
    DEC --> SUM(["Summary"])
    CRF --> KEY(["Keyphrases"])

    classDef kg fill:#e8f4ea,stroke:#4b8b5a,color:#1b1b1b
    classDef mtl fill:#e8eefb,stroke:#4a6fb5,color:#1b1b1b
    class E1,E2,E3,GE kg
    class ENC,MMOE,DEC,CRF mtl
```

*Green: OntoKG and the graph encoder. Blue: TransMTL.*

1. **Split.** The articles are split once into training, validation and test sets (60/20/20, seed 42). The knowledge graph is built from the training and validation articles only, so the test articles are never in it.
2. **Preprocessing.** The text is normalized (Unicode NFC, HTML and control characters removed) and tokenized with a byte-level BPE vocabulary of 40,000 tokens. Articles are cut to 512 tokens and summaries to 128. The reference keyphrases are aligned with the article and converted to BIOES labels.
3. **Graph construction.** Modules 1–5 find entities and concepts, link them to Wikidata or to an internal registry, extract relations with sentence patterns checked against the ontology, and build a graph with 9 relation types. Module 6 suggests ontology classes by clustering. Module 7 gives each entity a 768-dimensional PhoBERT embedding.
4. **Model.** The shared encoder and the MMoE layer feed a pointer-generator decoder for the summary and a CRF for the keyphrases. The subgraph of each article is encoded with two R-GCN layers and one GATv2 layer and added to each branch by a separate gated fusion block. The fusion block of the keyphrase branch does not send gradients to the shared encoder, which protects the summary branch.
5. **Training.** Both tasks are trained together with AdamW and PCGrad, and the checkpoint is chosen on the validation set.
6. **Evaluation.** Summaries are generated by beam search and scored with ROUGE-1, ROUGE-2 and ROUGE-L. Keyphrases are scored with precision, recall and F1. The systems are compared with a paired bootstrap test, and robustness is analyzed with ANOVA over three seeds.

No graph database is needed: the graph is read from files and indexed in memory.

## Troubleshooting

| Problem | Solution |
|---|---|
| `fasttext` fails to compile | Install a C++ compiler: `sudo apt install build-essential` |
| `The NVIDIA driver on your system is too old` | Update the driver, or install `torch==2.8.0` for an earlier CUDA version as described in the [PyTorch instructions](https://pytorch.org/get-started/previous-versions/) |
| `CUDA out of memory` | Reduce `BATCH_SIZE` in `conf.py` |
| `Vector file not found` | Check [fastText vectors](#fasttext-vectors) |
| `no entity has a PhoBERT embedding` | Repeat [PhoBERT access](#phobert-access), then run `python main.py --stage ontokg` again |
| UMAP error in module 6 with little data | Set `OKG_UMAP_COMPONENTS=5` |
| `WIKIDATA_CONTACT is not set` or `No answer from Wikidata (HTTP 429)` | The program waits and continues, but very slowly; repeat [Wikidata contact](#wikidata-contact) |
| `Wikidata lookup failed` | Check the network connection, then resume as described below. The answers received so far are kept in `data/wikidata_cache.json` |
| Graph construction was interrupted | See below |

**Resuming an interrupted graph construction.** The module that was running leaves an incomplete output file. Delete this file, and the files of the later modules if they exist from an earlier run, then continue:

```bash
rm data/module3_entity_linked.jsonl        # example: interrupted in module 3
python main.py --stage ontokg --skip-existing
```

| Module | File to delete in `data/` |
|---|---|
| 1 | `preprocessed_articles.jsonl` |
| 2 | `module2_ner_concept.jsonl` |
| 3 | `module3_entity_linked.jsonl` |
| 4 | `module4_triples.jsonl` |
| 5 | `kg/pykeen_triples.tsv` |
| 6 | `ontology/ontology_v1.1.json` |
| 7 | `kge/entity_embeddings.pt` |

**After rebuilding the graph**, delete `data/test_sg_cache.pkl`, so that the next test does not use subgraphs of the old graph.

## Citation

The paper has not been published yet. Until then, please cite the manuscript and this repository:

```bibtex
@unpublished{dinh2026transmtlontokg,
  title  = {{TransMTL++} with gradient-isolated knowledge graph fusion for {Vietnamese} news
            summarization and keyphrase extraction},
  author = {Dinh, Thu Khanh and Hoang, Duc Trung and Vu, Duc Thi and Le, Hoang Son},
  year   = {2026},
  note   = {Manuscript. Code: https://github.com/ductrunglyn/DTK-TransMTL_OntoKG-2026}
}
```

Dataset:

```bibtex
@misc{hoang2026vnnews,
  title     = {VN-News: A Vietnamese News Dataset for Text Summarization and Keyword Extraction},
  author    = {Hoang, Duc Trung},
  year      = {2026},
  publisher = {Mendeley Data},
  version   = {1},
  doi       = {10.17632/4tgx3wm6m3.1}
}
```

This work uses [fastText](https://fasttext.cc/docs/en/crawl-vectors.html), [PhoBERT](https://huggingface.co/vinai/phobert-base-v2), [underthesea](https://github.com/undertheseanlp/underthesea) and [Wikidata](https://www.wikidata.org/). Please also follow their licenses and cite them when you use them.

## License and contributing

- **Code.** No license has been chosen yet. Until a `LICENSE` file is added, all rights are reserved by the authors; please contact them before reusing the code.
- **Data.** CC BY 4.0, see the terms of use in [Dataset information](#dataset-information).
- **Contributing.** Report problems and suggestions in the [issue tracker](https://github.com/ductrunglyn/DTK-TransMTL_OntoKG-2026/issues). For a pull request, describe the change, keep code and comments in English, and run the installation check in [Code and environment](#code-and-environment) before submitting.
