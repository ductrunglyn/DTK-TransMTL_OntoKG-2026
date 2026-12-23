# TransMTL + OntoKG

**Tóm tắt văn bản và trích xuất từ khoá tiếng Việt bằng học đa nhiệm, tăng cường bởi đồ thị tri thức**

![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![PyTorch 2.8.0](https://img.shields.io/badge/PyTorch-2.8.0-ee4c2c)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76b900)

Từ một bài báo tiếng Việt, mô hình sinh ra **bản tóm tắt** và **danh sách từ khoá** trong cùng một lần xử lý. Kho mã gồm hai phần:

- **TransMTL**: mô hình Transformer đa nhiệm, dùng chung encoder và lớp MMoE, sau đó tách thành nhánh tóm tắt (decoder có cơ chế sao chép) và nhánh từ khoá (CRF).
- **OntoKG**: quy trình tự động dựng đồ thị tri thức từ chính tập bài báo rồi đưa tri thức đó vào hai nhánh của TransMTL.

Có thể chạy riêng TransMTL (baseline) mà không cần dựng đồ thị tri thức.

## Mục lục

1. [Kiến trúc](#1-kiến-trúc)
2. [Cài đặt](#2-cài-đặt)
3. [Huấn luyện và đánh giá](#3-huấn-luyện-và-đánh-giá)
4. [Cấu hình](#4-cấu-hình)
5. [Chạy lại các thí nghiệm](#5-chạy-lại-các-thí-nghiệm)
6. [Cấu trúc mã nguồn](#6-cấu-trúc-mã-nguồn)
7. [Xử lý sự cố](#7-xử-lý-sự-cố)

## 1. Kiến trúc

```mermaid
flowchart LR
    CSV[("Tập bài báo<br/>(CSV)")]
    CSV --> E1["Module 1–3<br/>Tìm và liên kết<br/>thực thể"]
    E1 --> E2["Module 4–6<br/>Trích quan hệ,<br/>dựng đồ thị"]
    E2 --> E3["Module 7<br/>Embedding<br/>thực thể"]
    E3 --> GE["GraphEncoder<br/>R-GCN × 2<br/>+ GATv2"]

    CSV --> ENC["Encoder × 4"]
    ENC --> MMOE["MMoE"]
    MMOE --> DEC["Decoder × 4<br/>+ sao chép"]
    MMOE --> CRF["CRF"]
    GE -- "gated fusion" --> DEC
    GE -- "gated fusion" --> CRF
    DEC --> SUM(["Tóm tắt"])
    CRF --> KEY(["Từ khoá"])

    classDef kg fill:#e8f4ea,stroke:#4b8b5a,color:#1b1b1b
    classDef mtl fill:#e8eefb,stroke:#4a6fb5,color:#1b1b1b
    class E1,E2,E3,GE kg
    class ENC,MMOE,DEC,CRF mtl
```

*Xanh lá: OntoKG và phần mã hoá đồ thị. Xanh dương: TransMTL.*

- **Đồ thị tri thức** gồm các thực thể nối với nhau bằng 9 loại quan hệ. Mỗi thực thể được biểu diễn bằng embedding PhoBERT 768 chiều.
- **Fusion** đặt riêng cho từng nhánh. Ở nhánh từ khoá, khối fusion không truyền gradient về encoder dùng chung, để tránh ảnh hưởng xấu đến nhánh tóm tắt.
- **Không cần cơ sở dữ liệu đồ thị.** Mặc định, đồ thị được đọc trực tiếp từ tệp; Neo4j chỉ là tuỳ chọn.

## 2. Cài đặt

### Yêu cầu hệ thống

| Thành phần | Yêu cầu |
|---|---|
| Hệ điều hành | Linux (đã kiểm thử trên Ubuntu 24.04) |
| GPU | NVIDIA, nên có từ 16 GB VRAM (khi huấn luyện dùng tối đa 11,8 GB) |
| Driver NVIDIA | Hỗ trợ CUDA 12.8 trở lên: chạy `nvidia-smi` và xem mục `CUDA Version` |
| RAM | Đã kiểm thử trên máy 64 GB |
| Đĩa trống | Khoảng 8 GB cho thư viện và 12 GB cho FastText; thêm khoảng 60 GB nếu dựng đồ thị từ 26.000 bài |
| Công cụ | `git`, `wget`, [Miniconda](https://docs.conda.io/en/latest/miniconda.html), trình biên dịch C++ (Ubuntu: `sudo apt install build-essential`) |

Cần chuẩn bị gì tuỳ vào phần muốn chạy:

| Bước | Baseline TransMTL | TransMTL + OntoKG |
|---|:---:|:---:|
| [2.1. Mã nguồn và môi trường](#21-mã-nguồn-và-môi-trường) | ✔ | ✔ |
| [2.2. Vector FastText](#22-vector-fasttext) | ✔ | ✔ |
| [2.3. Quyền tải PhoBERT](#23-quyền-tải-phobert) | | ✔ |
| [2.4. Khai báo liên hệ với Wikidata](#24-khai-báo-liên-hệ-với-wikidata) | | ✔ |
| [2.5. Dữ liệu](#25-dữ-liệu) | ✔ | ✔ |
| [2.6. Chạy thử toàn bộ quy trình](#26-chạy-thử-toàn-bộ-quy-trình) | | ✔ |

### 2.1. Mã nguồn và môi trường

```bash
git clone https://github.com/ductrunglyn/DTK-TransMTL_OntoKG-2026.git
cd DTK-TransMTL_OntoKG-2026

conda create -n transmtl -c conda-forge --override-channels python=3.10 -y
conda activate transmtl
pip install -r requirements.txt
```

Mọi lệnh trong tài liệu này đều chạy từ thư mục gốc của repo.

**Kiểm tra cài đặt.** Đoạn lệnh dưới đây tạo 200 bài báo giả và chạy trọn quy trình baseline trong 1 epoch, mất chưa đến một phút. Bước này chưa cần FastText, PhoBERT hay dữ liệu thật.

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

Cài đặt thành công khi cuối màn hình hiện `PIPELINE HOÀN TẤT` và có tệp `smoke_test/model_test_results.txt`. Điểm số trong tệp này không có ý nghĩa. Thông báo `Khong tim thay file vector` là bình thường nếu chưa làm bước 2.2. Xong thì xoá thư mục thử:

```bash
rm -rf smoke_test
```

### 2.2. Vector FastText

Mô hình khởi tạo embedding từ vector FastText tiếng Việt `cc.vi.300.bin` (tải về 4,5 GB, giải nén thành 7,2 GB):

```bash
mkdir -p word_embedding_pretrain
wget -c -P word_embedding_pretrain https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz
gunzip word_embedding_pretrain/cc.vi.300.bin.gz
```

Kết quả phải là tệp `word_embedding_pretrain/cc.vi.300.bin`. Nếu thiếu tệp này, chương trình không dừng mà khởi tạo embedding ngẫu nhiên, và chất lượng sẽ thấp hơn.

### 2.3. Quyền tải PhoBERT

*Chỉ cần khi dùng OntoKG.* [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2) yêu cầu đăng nhập và đồng ý điều khoản trên Hugging Face:

1. Đăng nhập Hugging Face, mở [trang mô hình](https://huggingface.co/vinai/phobert-base-v2) và bấm đồng ý điều khoản.
2. Tạo token có quyền đọc tại [trang quản lý token](https://huggingface.co/settings/tokens).
3. Đăng nhập trên máy, dán token khi được hỏi:

```bash
hf auth login
```

Kiểm tra quyền trước khi dựng đồ thị. Lệnh sau phải in `PhoBERT OK`:

```bash
python -c "
from transformers import AutoModel, AutoTokenizer
name = 'vinai/phobert-base-v2'
AutoTokenizer.from_pretrained(name, use_fast=False)
AutoModel.from_pretrained(name)
print('PhoBERT OK')"
```

### 2.4. Khai báo liên hệ với Wikidata

*Chỉ cần khi dùng OntoKG.* Module 3 tra tên người, địa danh và tổ chức trên Wikidata. Wikimedia, đơn vị vận hành Wikidata, [giới hạn](https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits) 10 yêu cầu mỗi phút với chương trình không khai báo thông tin liên hệ, và 200 yêu cầu mỗi phút với chương trình có khai báo. Hãy khai báo email hoặc địa chỉ trang web của bạn:

```bash
export WIKIDATA_CONTACT="email hoặc trang web của bạn"
```

Thông tin này chỉ được gửi kèm các yêu cầu tới Wikidata. Biến có hiệu lực trong terminal đang mở; khi mở terminal mới, hãy đặt lại.

Kiểm tra bằng cách tra thử 20 địa danh:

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
print(f"Tìm thấy {found}/{len(names)} địa danh")
EOF
```

Kết quả phải là 20/20 sau khoảng 15 giây, không kèm cảnh báo nào. Nếu có cảnh báo `Chưa khai báo WIKIDATA_CONTACT` hoặc `HTTP 429`, thông tin liên hệ chưa được chấp nhận: chương trình vẫn tự chờ và tra đủ, nhưng chậm hơn nhiều lần.

### 2.5. Dữ liệu

Bộ dữ liệu không đi kèm repo. Hãy chuẩn bị một tệp CSV mã hoá UTF-8, mỗi dòng là một bài báo, và đặt tại `data/tintuc_gen_final.csv`:

| Cột | Nội dung | Ví dụ |
|---|---|---|
| `title` | Tiêu đề | `Lịch thi lớp 10 của 63 tỉnh, thành` |
| `summary` | Tóm tắt tham chiếu | `Lịch thi lớp 10 đã được công bố...` |
| `content` | Nội dung bài | `Hầu hết địa phương tổ chức thi...` |
| `publish_time` | Ngày đăng | `2025-05-20` |
| `topic` | Danh sách chủ đề | `['con_nguoi', 'giao_duc']` |
| `cleaned_keywords` | Từ khoá, cách nhau bằng dấu phẩy | `lịch thi, tuyển sinh lớp 10` |

Có thể thêm cột `article_id` chứa mã bài, mỗi bài một mã khác nhau; nếu không có, mã được tự sinh. Các cột khác được bỏ qua. Kiểm tra tệp trước khi chạy:

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/tintuc_gen_final.csv')
need = ['title', 'summary', 'content', 'publish_time', 'topic', 'cleaned_keywords']
print(len(df), 'bài; cột còn thiếu:', [c for c in need if c not in df.columns])"
```

### 2.6. Chạy thử toàn bộ quy trình

*Chỉ cần khi dùng OntoKG.* Dựng đồ thị từ toàn bộ dữ liệu mất hơn một ngày, nên hãy chạy thử trước với 100 bài. Lệnh sau chạy cả bốn bước (chia dữ liệu, dựng đồ thị, huấn luyện 1 epoch, đánh giá) trong thư mục `trial/` riêng, mất khoảng 20 phút, phần lớn là thời gian tra Wikidata:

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

Lần chạy thử đạt khi cuối màn hình hiện `PIPELINE HOÀN TẤT` và không có thông báo `Khong tim thay file vector` (nếu có, xem lại bước 2.2). Điểm số của lần chạy này không có ý nghĩa. Xong thì xoá thư mục thử bằng `rm -rf trial`.

## 3. Huấn luyện và đánh giá

Mọi bước đều chạy qua `main.py`. Trước tiên, chia dữ liệu thành train/val/test theo tỉ lệ 60/20/20 (chỉ làm một lần):

```bash
python main.py --stage split
```

### 3.1. Baseline TransMTL

```bash
python main.py --stage train --no-ontokg --epochs 150 \
    --save-path Results_Score/baseline.pt
python main.py --stage test --no-ontokg --save-path Results_Score/baseline.pt
```

### 3.2. TransMTL + OntoKG

**Bước 1. Dựng đồ thị tri thức.** Chỉ làm một lần. Bước này cần Internet để tải mô hình từ Hugging Face và tra Wikidata. Hãy hoàn thành bước 2.3 và 2.4 trước:

```bash
python main.py --stage ontokg
```

**Bước 2. Huấn luyện toàn bộ mô hình.**

```bash
python main.py --stage train --use-ontokg --epochs 150 \
    --save-path Results_Score/full.pt
```

**Bước 3. Tinh chỉnh nhánh từ khoá**, giữ nguyên phần còn lại của mô hình.

```bash
python main.py --stage train --use-ontokg --epochs 30 \
    --finetune-from Results_Score/full_sumbest.pt --save-path Results_Score/full_v2.pt
```

**Bước 4. Đánh giá.**

```bash
python main.py --stage test --use-ontokg --save-path Results_Score/full_v2.pt
```

### 3.3. Thời gian tham khảo

Ước tính từ các lần chạy thực tế trên một GPU RTX 5090 với 32.521 bài báo (26.017 bài train + val):

| Bước | Thời gian | VRAM tối đa |
|---|---|---|
| Dựng đồ thị, Module 1–2 | khoảng 3 giờ | |
| Dựng đồ thị, Module 3 | khoảng 31 giờ ở lần chạy đầu | |
| Dựng đồ thị, Module 4–7 | khoảng 20 phút | |
| Huấn luyện baseline, 150 epoch | 9 giờ | 10,9 GB |
| Huấn luyện TransMTL + OntoKG, 150 epoch | 13,5 giờ | 11,8 GB |
| Tinh chỉnh nhánh từ khoá, 30 epoch | khoảng 2,5 giờ | 4,5 GB |
| Kiểm thử lần đầu trên 6.504 bài test | khoảng 50 phút | |

Module 3 lâu vì phải gửi khoảng 318.000 yêu cầu tới Wikidata, mỗi yêu cầu cách nhau 0,35 giây. Kết quả tra được lưu vào `data/wikidata_cache.json`, nên các lần chạy sau không phải tra lại. Tương tự, lần kiểm thử đầu phải trích thực thể cho từng bài test, các lần sau dùng lại `data/test_sg_cache.pkl`.

### 3.4. Tệp kết quả

Với `--save-path Results_Score/full.pt`, các tệp sau được tạo cạnh nhau:

| Tệp | Nội dung |
|---|---|
| `full.pt` | Checkpoint có điểm tổng hợp tốt nhất trên tập val |
| `full_sumbest.pt` | Checkpoint có ROUGE-1 tốt nhất trên tập val (chỉ có khi dùng OntoKG) |
| `full_train.log` | Nhật ký huấn luyện |
| `full_test_results.txt` | ROUGE-1/2/L và Precision/Recall/F1 của từ khoá trên tập test |

### 3.5. Tuỳ chọn của `main.py`

| Tuỳ chọn | Ý nghĩa | Mặc định |
|---|---|---|
| `--stage` | `split`, `ontokg`, `train`, `test` hoặc `all` (chạy lần lượt cả bốn) | `all` |
| `--use-ontokg` / `--no-ontokg` | Bật hoặc tắt đồ thị tri thức | bật |
| `--save-path` | Nơi lưu checkpoint | `Results_Score/BestModel.pt` |
| `--epochs` | Số epoch tối đa; dừng sớm nếu 25 epoch liền không cải thiện | `100` |
| `--finetune-from` | Nạp checkpoint, chỉ huấn luyện nhánh từ khoá | |
| `--no-save-sumbest` | Không lưu checkpoint `_sumbest.pt` | |
| `--skip-existing` | Bỏ qua bước chia dữ liệu và các module OntoKG đã có tệp đầu ra | |
| `--test-mode` | `offline`: đồ thị chỉ đọc; `online`: bổ sung thực thể mới của bài test vào bộ nhớ; `static`: tra theo mã bài, chỉ dùng cho bài đã có trong đồ thị | `offline` |
| `--beam-size`, `--len-penalty` | Tham số beam search khi test | `3`, `0.6` |
| `--dump-preds` | Ghi dự đoán từng bài ra tệp `.pkl` | |

## 4. Cấu hình

### 4.1. Đường dẫn

Mặc định, mọi đường dẫn đều nằm trong thư mục repo. Muốn để tệp ở nơi khác, đặt biến môi trường trước khi chạy hoặc sửa giá trị mặc định trong [`pipeline_config.py`](pipeline_config.py):

| Biến môi trường | Mặc định | Nội dung |
|---|---|---|
| `RAW_DATA_CSV` | `./data/tintuc_gen_final.csv` | CSV gốc |
| `PRETRAINED_VEC` | `./word_embedding_pretrain/cc.vi.300.bin` | Vector FastText |
| `SPLIT_DIR` | `./data_split` | Dữ liệu đã chia |
| `OKG_DATA_DIR` | `./data` | Đồ thị tri thức và các tệp trung gian |
| `SAVE_DIR` | `./Results_Score` | Kết quả khi không truyền `--save-path` |

```bash
export RAW_DATA_CSV=/duong/dan/tin_tuc.csv
export PRETRAINED_VEC=/duong/dan/cc.vi.300.bin
```

Từ vựng BPE được lưu ở `vocab_subword/` và tự dựng lại khi dữ liệu thay đổi. Các script `OntoKG/benchmark_*.py` và `OntoKG/anova_robustness.py` luôn dùng thư mục mặc định.

### 4.2. Siêu tham số

Siêu tham số nằm trong [`conf.py`](conf.py), ví dụ `BATCH_SIZE`, `LR_BASE`, `LEN_IN`. Các giá trị dưới đây còn đổi được bằng biến môi trường; khi đó phải đặt **giống nhau ở cả lúc train và test**:

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `TM_NUM_LAYER` | `4` | Số lớp encoder và decoder |
| `TM_NUM_HEADS` | `6` | Số đầu attention |
| `TM_DFF` | `1024` | Kích thước lớp feed-forward |
| `TM_DROPOUT` | `0.3` | Dropout |
| `TM_MMOE_EXPERTS` | `4` | Số expert của MMoE |
| `TM_MMOE_DROPOUT` | `0.0` | Dropout của MMoE |
| `TM_MMOE_TEMP` | `2.0` | Nhiệt độ cổng MMoE |
| `TM_MMOE_LAMBDA` | `0.0` | Trọng số entropy của cổng MMoE |
| `TM_SEED` | `42` | Seed huấn luyện |
| `OKG_GATE_BIAS_KEY`, `OKG_GATE_BIAS_SUM` | `-3.0`, `-1.5` | Độ mở ban đầu của cổng fusion ở nhánh từ khoá, nhánh tóm tắt |
| `OKG_KG_LR_MULT` | `0.5` | Hệ số learning rate của phần đồ thị |

### 4.3. Tuỳ chọn khi dựng đồ thị

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `WIKIDATA_CONTACT` | (trống) | Email hoặc trang web gửi kèm yêu cầu tới Wikidata, xem [bước 2.4](#24-khai-báo-liên-hệ-với-wikidata) |
| `OKG_UMAP_COMPONENTS` | `50` | Số chiều UMAP ở Module 6; đặt `5` khi chỉ có vài trăm bài |
| `OKG_COMBINE_ALPHA` | `0.0` | Tỉ lệ trộn embedding TransE vào embedding PhoBERT; `0.0` là chỉ dùng PhoBERT |
| `OKG_ALIAS_JSON` | `OntoKG/aliases.json` nếu có | Tệp JSON khai báo tên gọi khác của thực thể, dạng `{"Hà Nội": ["HN", "Thủ đô Hà Nội"]}`; không bắt buộc |
| `ONTOKG_BACKEND` | `local` | Đặt `neo4j` để đọc đồ thị từ Neo4j; cần `pip install neo4j` và các biến `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |

## 5. Chạy lại các thí nghiệm

Các thí nghiệm điều khiển bằng biến môi trường đặt trước lệnh và cần đồ thị đã dựng ở mục 3.2.

### 5.1. So sánh với baseline và kiểm định thống kê

Kiểm định paired bootstrap trên cùng tập test:

```bash
python main.py --stage test --use-ontokg --save-path Results_Score/full_v2.pt \
    --dump-preds Results_Score/preds_full.pkl
python main.py --stage test --no-ontokg --save-path Results_Score/baseline.pt \
    --dump-preds Results_Score/preds_base.pkl
python OntoKG/bootstrap_significance.py \
    --a Results_Score/preds_full.pkl --b Results_Score/preds_base.pkl \
    --name-a Full --name-b Baseline --n-boot 10000
```

### 5.2. Huấn luyện lại với tri thức bị thay đổi

Mỗi dòng là một thí nghiệm, tách đóng góp của nội dung tri thức khỏi đóng góp của kiến trúc:

| Thí nghiệm | Biến khi train | Biến khi test |
|---|---|---|
| Đồ thị rỗng | `OKG_ABLATE_EMPTY=1` | `OKG_EMPTY_SUBGRAPH=1` |
| Tri thức gán sai bài | `OKG_ABLATE_SHUFFLE=1` | (không đặt) |
| Chỉ giữ thực thể, bỏ mọi quan hệ | `OKG_NO_EDGES=1` | `OKG_NO_EDGES=1` |
| Bỏ phân loại quan hệ | `OKG_UNTYPE_EDGES=1` | `OKG_UNTYPE_EDGES=1` |
| Bỏ một loại quan hệ | `OKG_DROP_RELATIONS=relatedTo` | `OKG_DROP_RELATIONS=relatedTo` |

```bash
# Ví dụ: chỉ giữ thực thể, bỏ mọi quan hệ
OKG_NO_EDGES=1 python main.py --stage train --use-ontokg --no-save-sumbest \
    --epochs 150 --save-path Results_Score/no_edges.pt
OKG_NO_EDGES=1 python main.py --stage test --use-ontokg \
    --save-path Results_Score/no_edges.pt
```

### 5.3. Thay đổi tri thức chỉ lúc suy luận

Dùng một checkpoint đã huấn luyện và chỉ đặt biến lúc test: `OKG_DROP_RELATIONS=relatedTo`, `OKG_UNTYPE_EDGES=1`, `OKG_NO_EDGES=1` hoặc `OKG_EMPTY_SUBGRAPH=1`.

```bash
OKG_EMPTY_SUBGRAPH=1 python main.py --stage test --use-ontokg \
    --save-path Results_Score/full_v2.pt
```

Mỗi lần test ghi đè tệp `_test_results.txt` của checkpoint đó, nên hãy đổi tên tệp trước khi chạy thí nghiệm tiếp theo.

### 5.4. Mở rộng đồ thị con sang láng giềng

```bash
OKG_SUBGRAPH_HOPS=2 python main.py --stage train --use-ontokg --no-save-sumbest \
    --epochs 150 --save-path Results_Score/hops2.pt
OKG_SUBGRAPH_HOPS=2 python main.py --stage test --use-ontokg \
    --save-path Results_Score/hops2.pt
```

### 5.5. Cập nhật đồ thị trực tuyến

```bash
python main.py --stage test --use-ontokg --test-mode online \
    --save-path Results_Score/full_v2.pt
```

### 5.6. Đánh giá riêng tầng tri thức

Chạy theo đúng thứ tự, vì script thứ hai dùng tệp do script đầu tạo ra. Kết quả lưu trong `Results_Score/`.

```bash
# Tốc độ truy vấn đồ thị
python OntoKG/benchmark_query_speed.py

# Dự đoán liên kết (MRR, Hits@K)
python OntoKG/benchmark_link_prediction.py

# Độ trễ khi xử lý từng bài
python OntoKG/benchmark_streaming.py --n 1000 --ckpt Results_Score/full_v2.pt

# Chính sách cập nhật đồ thị
python OntoKG/benchmark_kg_update_policy.py --n 3000 --stages 5
```

### 5.7. Độ bền vững với siêu tham số

Thí nghiệm gồm 9 cấu hình × 3 seed (41, 42, 43), mỗi lượt train 60 epoch. Tham số không ghi trong bảng giữ giá trị mặc định ở mục 4.2.

| Cấu hình | Biến môi trường |
|---|---|
| `baseline` | (không đặt) |
| `capacity_up` | `TM_NUM_LAYER=6 TM_NUM_HEADS=6 TM_DFF=1536` |
| `capacity_down` | `TM_NUM_LAYER=3 TM_NUM_HEADS=5 TM_DFF=768` |
| `regularization_up` | `TM_DROPOUT=0.5 TM_MMOE_DROPOUT=0.05 TM_MMOE_TEMP=1.5 TM_MMOE_LAMBDA=1e-4` |
| `regularization_down` | `TM_DROPOUT=0.2 TM_MMOE_LAMBDA=1e-5` |
| `more_experts` | `TM_MMOE_EXPERTS=6 TM_MMOE_DROPOUT=0.05` |
| `fewer_experts` | `TM_MMOE_EXPERTS=2` |
| `kg_up` | `OKG_GATE_BIAS_KEY=-1.5 OKG_GATE_BIAS_SUM=-0.5 OKG_KG_LR_MULT=1.0` |
| `kg_down` | `OKG_GATE_BIAS_KEY=-4.5 OKG_GATE_BIAS_SUM=-3.0 OKG_KG_LR_MULT=0.25` |

Đặt tên checkpoint theo mẫu `Results_Score/robust/<cấu hình>_s<seed>.pt` để script phân tích tìm được kết quả:

```bash
# Ví dụ: cấu hình capacity_down, seed 41. Dùng ( ) để biến không ảnh hưởng lệnh sau.
(
  export TM_NUM_LAYER=3 TM_NUM_HEADS=5 TM_DFF=768 TM_SEED=41
  CKPT=Results_Score/robust/capacity_down_s41.pt
  python main.py --stage train --use-ontokg --no-save-sumbest --epochs 60 \
      --save-path $CKPT
  python main.py --stage test --use-ontokg --save-path $CKPT
)

# Khi đã đủ 27 lượt
python OntoKG/anova_robustness.py
```

## 6. Cấu trúc mã nguồn

```
main.py                             Điểm vào duy nhất
conf.py                             Siêu tham số
pipeline_config.py                  Đường dẫn và cấu hình OntoKG
split_dataset.py                    Chia train/val/test

transmtl/
├── model.py                        Encoder, MMoE, Decoder + sao chép, CRF
├── fusion.py                       GraphEncoder và các khối gated fusion
├── bridge.py                       Lấy đồ thị con cho từng bài khi huấn luyện
├── data.py, preprocessing.py       Dataset, BPE, nhãn BIOES, embedding FastText
├── train.py, losses.py             Huấn luyện đa nhiệm (PCGrad), hàm mất mát
└── tester.py, evaluation.py        Beam search, ROUGE, F1 từ khoá

OntoKG/
├── module1_preprocess.py           Làm sạch, tách câu, tách từ
├── module2_ner_concept.py          Nhận dạng thực thể và khái niệm
├── module3_entity_linking.py       Liên kết thực thể (Wikidata, alias, PhoBERT)
├── module4_relation_extraction.py  Trích quan hệ
├── module5_kg_construction.py      Dựng đồ thị
├── module6_ontology_learning.py    Học bản thể (UMAP + HDBSCAN)
├── module7_kge_training.py         Embedding thực thể
├── module8_*, module9_neo4j_*      Dùng với Neo4j (tuỳ chọn)
├── module9_local_retrieval.py      Truy vấn đồ thị từ tệp
├── module10_online_inference.py    Dựng đồ thị con cho bài mới lúc test
├── benchmark_*.py                  Đánh giá tầng tri thức (mục 5.6)
├── bootstrap_significance.py       Kiểm định paired bootstrap (mục 5.1)
└── anova_robustness.py             Phân tích ANOVA (mục 5.7)
```

## 7. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| Cài `fasttext` báo lỗi biên dịch | Cài trình biên dịch C++: `sudo apt install build-essential` |
| `The NVIDIA driver on your system is too old` | Cập nhật driver, hoặc cài `torch==2.8.0` bản CUDA thấp hơn theo [hướng dẫn của PyTorch](https://pytorch.org/get-started/previous-versions/) |
| `CUDA out of memory` | Giảm `BATCH_SIZE` trong `conf.py` |
| `Khong tim thay file vector` | Kiểm tra lại [bước 2.2](#22-vector-fasttext) |
| `không entity nào có embedding PhoBERT` | Làm lại [bước 2.3](#23-quyền-tải-phobert) rồi chạy lại `python main.py --stage ontokg` |
| Module 6 báo lỗi UMAP khi có ít dữ liệu | Đặt `OKG_UMAP_COMPONENTS=5` |
| `Chưa khai báo WIKIDATA_CONTACT` hoặc `Wikidata chưa trả lời (HTTP 429)` | Chương trình vẫn tự chờ và tra tiếp nhưng rất chậm; làm lại [bước 2.4](#24-khai-báo-liên-hệ-với-wikidata) |
| `LỖI: không tra được Wikidata` | Kiểm tra mạng, rồi chạy tiếp theo hướng dẫn ngay bên dưới. Kết quả đã tra được vẫn giữ trong `data/wikidata_cache.json` |
| Bước dựng đồ thị bị ngắt giữa chừng | Xem ngay bên dưới |

**Chạy tiếp khi dựng đồ thị bị ngắt.** Module đang chạy dở để lại một tệp đầu ra chưa đầy đủ. Hãy xoá tệp đó, cùng tệp của các module phía sau nếu đã có từ lần dựng trước, rồi chạy tiếp:

```bash
rm data/module3_entity_linked.jsonl        # ví dụ: bị ngắt ở Module 3
python main.py --stage ontokg --skip-existing
```

| Module | Tệp cần xoá trong `data/` |
|---|---|
| 1 | `preprocessed_articles.jsonl` |
| 2 | `module2_ner_concept.jsonl` |
| 3 | `module3_entity_linked.jsonl` |
| 4 | `module4_triples.jsonl` |
| 5 | `kg/pykeen_triples.tsv` |
| 6 | `ontology/ontology_v1.1.json` |
| 7 | `kge/entity_embeddings.pt` |

**Sau khi dựng lại đồ thị**, xoá `data/test_sg_cache.pkl` để lần test sau không dùng đồ thị con của bản cũ.
