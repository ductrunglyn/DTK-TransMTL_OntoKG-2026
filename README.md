# OntoKG‑TransMTL

**Học đa nhiệm tiếng Việt (tóm tắt văn bản + trích xuất từ khoá) tăng cường bằng Đồ thị Tri thức Bản thể học.**

Hệ thống hợp nhất hai tác vụ — *tóm tắt trừu tượng* và *trích xuất từ khoá* — trên một backbone Transformer chia sẻ (encoder + MMoE + decoder có cơ chế sao chép + CRF), được tăng cường bằng một đồ thị tri thức (KG) bản thể học **xây dựng hoàn toàn tự động từ ngữ liệu**. Tri thức đồ thị được mã hoá bằng R‑GCN + GATv2 và bơm vào mô hình qua cơ chế *gated fusion* đặt riêng cho từng nhánh tác vụ, với một **cơ chế cô lập gradient (detach fusion)** cho phép khai thác tri thức cho từ khoá mà không làm hại tác vụ tóm tắt.

---

## 1. Kiến trúc

```
        ┌──────────────── PHẦN A · Xây OntoKG (Module 1→7) ────────────────┐
CSV →  preprocess → NER+concept → entity linking(4 tầng) → relation(9 quan hệ,
        │            domain/range) → KG → ontology(UMAP+HDBSCAN) → KGE(TransE→768)
        └───────────────────────────────┬──────────────────────────────────┘
                                         │  subgraph theo bài (Module 9 local / Module 10 online)
        ┌────────────────────────────────▼─────────────────────────────────┐
CSV →  Embedding+PosEnc → Encoder×4 → MMoE ─┬─► nhánh SUMMARY: Decoder×4 + Copy → Tóm tắt
PHẦN B ·                                    │        ▲ GatedKGDecoderFusion (E_kg)
TransMTL                                    └─► nhánh KEY: GatedFusion(E_kg, detach) → CRF → Từ khoá
                                                     ▲ E_kg ← GraphEncoder(R‑GCN×2 + GATv2)
        └──────────────────────────────────────────────────────────────────┘
```

- **Backend tri thức cục bộ** (`module9_local_retrieval.py`): truy vấn KG từ file, **không cần Neo4j/Docker**. (Backend Neo4j vẫn có sẵn tùy chọn qua `ONTOKG_BACKEND=neo4j`.)
- **Chế độ test online** (`module10_online_inference.py`): trích thực thể/quan hệ mới từ chính bài kiểm thử vào một *lớp delta trong RAM* — KG gốc trên đĩa không bị ghi đè.

---

## 2. Cài đặt

Mọi đường dẫn trong code đều **tương đối so với thư mục gốc của repo**, nên hãy chạy tất cả lệnh từ thư mục này.

### 2.1. Mã nguồn và thư viện

```bash
git clone https://github.com/ductrunglyn/DTK-TransMTL_OntoKG-2026.git
cd DTK-TransMTL_OntoKG-2026
conda create -n MTL python=3.10 -y && conda activate MTL
pip install -r requirements.txt
```

Yêu cầu:

- 1 GPU NVIDIA (~10 GB VRAM khi huấn luyện, ~5 GB khi kiểm thử), driver hỗ trợ CUDA 12.8 trở lên (xem bằng `nvidia-smi`). Nếu driver cũ hơn, cài `torch==2.8.0` theo bản CUDA phù hợp tại [pytorch.org](https://pytorch.org/get-started/previous-versions/).
- Trình biên dịch C++ để cài `fasttext` (Ubuntu: `sudo apt install build-essential`).
- `requirements.txt` ghim các phiên bản đã kiểm thử cùng nhau; các phiên bản khác chưa được kiểm thử.

### 2.2. Vector FastText tiếng Việt

Tải `cc.vi.300.bin` từ trang chính thức của FastText (tải về 4,5 GB, giải nén thành 7,2 GB; cần khoảng 12 GB trống lúc giải nén):

```bash
mkdir -p word_embedding_pretrain
wget -c -P word_embedding_pretrain https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.vi.300.bin.gz
gunzip word_embedding_pretrain/cc.vi.300.bin.gz
```

Kết quả phải là `word_embedding_pretrain/cc.vi.300.bin`. Nếu thiếu tệp này, chương trình vẫn chạy nhưng embedding được khởi tạo ngẫu nhiên và chất lượng sẽ thấp hơn.

### 2.3. Quyền tải PhoBERT (chỉ cần khi dùng OntoKG)

Bước xây đồ thị dùng [`vinai/phobert-base-v2`](https://huggingface.co/vinai/phobert-base-v2). Mô hình này yêu cầu đăng nhập và đồng ý điều khoản trên Hugging Face:

1. Đăng nhập Hugging Face, mở [trang mô hình](https://huggingface.co/vinai/phobert-base-v2) và bấm đồng ý để được cấp quyền.
2. Tạo token quyền đọc tại [trang cài đặt token](https://huggingface.co/settings/tokens), rồi đăng nhập trên máy:

```bash
hf auth login
```

Khi thành công, log của bước `--stage ontokg` có dòng `Loaded embedding model: vinai/phobert-base-v2`. Nếu chỉ chạy baseline (`--no-ontokg`) thì không cần bước này.

### 2.4. Dữ liệu

Bộ dữ liệu không đi kèm repo. Đặt tệp CSV (mã hoá UTF‑8) của bạn vào `data/tintuc_gen_final.csv`, mỗi dòng là một bài báo với các cột:

| Cột | Nội dung | Ví dụ |
|---|---|---|
| `title` | Tiêu đề | `Lịch thi lớp 10 của 63 tỉnh, thành` |
| `summary` | Tóm tắt tham chiếu | `Lịch thi lớp 10 đã được công bố...` |
| `content` | Nội dung bài | `Hầu hết địa phương tổ chức thi...` |
| `publish_time` | Ngày đăng | `2025-05-20` |
| `topic` | Danh sách chủ đề | `['con_nguoi', 'giao_duc']` |
| `cleaned_keywords` | Từ khoá, cách nhau bằng dấu phẩy | `lịch thi, tuyển sinh lớp 10` |

Các cột khác được bỏ qua. Cột `article_id` được tự sinh khi chia dữ liệu.

### 2.5. Bố cục thư mục

Chỉ cần chuẩn bị hai tệp đánh dấu ★; phần còn lại được tạo tự động khi chạy.

```
data/tintuc_gen_final.csv                  ★ CSV gốc (mục 2.4)
word_embedding_pretrain/cc.vi.300.bin      ★ vector FastText (mục 2.2)

data_split/{train,val,test,trainval}.csv   dữ liệu đã chia 60/20/20        (--stage split)
data/kg/, data/kge/, data/ontology/, ...   đồ thị tri thức và embedding    (--stage ontokg)
vocab_subword/                             từ vựng BPE                     (--stage train)
Results_Score/                             checkpoint, log và kết quả      (--stage train, test)
```

Mô hình NER và PhoBERT dùng để xây đồ thị được tự tải từ Hugging Face ở lần chạy đầu. Bước liên kết thực thể có gọi API Wikidata nên cần kết nối Internet. Với khoảng 26.000 bài báo, thư mục `data/` cần khoảng 50 GB sau khi xây xong đồ thị.

### 2.6. Đổi đường dẫn (tuỳ chọn)

Nếu muốn để tệp ở nơi khác, đặt biến môi trường trước khi chạy hoặc sửa giá trị mặc định trong [`pipeline_config.py`](pipeline_config.py):

| Biến môi trường | Mặc định | Ý nghĩa |
|---|---|---|
| `RAW_DATA_CSV` | `./data/tintuc_gen_final.csv` | CSV gốc |
| `PRETRAINED_VEC` | `./word_embedding_pretrain/cc.vi.300.bin` | Vector FastText |
| `SPLIT_DIR` | `./data_split` | Dữ liệu đã chia |
| `OKG_DATA_DIR` | `./data` | Đồ thị tri thức và các tệp trung gian |
| `SAVE_DIR` | `./Results_Score` | Nơi lưu checkpoint, log và kết quả khi không truyền `--save-path` |

```bash
# Ví dụ
export RAW_DATA_CSV=/duong/dan/khac/tin_tuc.csv
export PRETRAINED_VEC=/duong/dan/khac/cc.vi.300.bin
```

Khi chạy thử với dữ liệu nhỏ (vài trăm bài), số thực thể có thể ít hơn 50 chiều mặc định của UMAP và làm Module 6 báo lỗi; hãy đặt `export OKG_UMAP_COMPONENTS=10` trước khi chạy `--stage ontokg`.

Các script `OntoKG/benchmark_*.py` và `anova_robustness.py` luôn đọc và ghi ở `data/`, `data_split/` và `Results_Score/` mặc định.

---

## 3. Cách chạy — một cửa duy nhất: `main.py`

Mọi giai đoạn điều khiển qua `--stage`:

```bash
# Chia dữ liệu train/val/test một lần (bắt buộc chạy đầu tiên)
python main.py --stage split

# Xây OntoKG một lần (Module 1→7) — bước tốn thời gian nhất; bỏ qua nếu chỉ chạy baseline
python main.py --stage ontokg

# Huấn luyện + đánh giá (TransMTL + OntoKG)
python main.py --stage train --use-ontokg --save-path ./Results_Score/model.pt
python main.py --stage test  --use-ontokg --save-path ./Results_Score/model.pt

# Baseline không tri thức
python main.py --stage train --no-ontokg --save-path ./Results_Score/baseline.pt
python main.py --stage test  --no-ontokg --save-path ./Results_Score/baseline.pt
```

**Các cờ hữu ích:**

| Cờ | Ý nghĩa |
|---|---|
| `--use-ontokg` / `--no-ontokg` | Bật/tắt tích hợp tri thức |
| `--epochs N` | Ghi đè số epoch (mặc định theo `conf.py`) |
| `--finetune-from CKPT` | Giai đoạn 2: nạp backbone, đóng băng, chỉ tinh chỉnh nhánh từ khoá |
| `--no-save-sumbest` | Không lưu checkpoint ROUGE‑tốt‑nhất (tiết kiệm I/O, dùng cho ablation) |
| `--test-mode offline\|online\|static` | Chế độ KG lúc test (offline = chỉ‑đọc; online = cập nhật delta) |
| `--dump-preds FILE.pkl` | Xuất dự đoán từng mẫu để kiểm định bootstrap |
| `--beam-size` / `--len-penalty` | Cấu hình beam search khi giải mã |

**Quy trình tạo mô hình đầy đủ (2 giai đoạn):**
```bash
python main.py --stage train --use-ontokg --save-path ./Results_Score/full.pt --epochs 150
python main.py --stage train --use-ontokg --finetune-from ./Results_Score/full_sumbest.pt \
               --save-path ./Results_Score/full_v2.pt --epochs 30
python main.py --stage test  --use-ontokg --save-path ./Results_Score/full_v2.pt
```

Siêu tham số kiến trúc/huấn luyện nằm trong [`conf.py`](conf.py); đường dẫn dữ liệu trong [`pipeline_config.py`](pipeline_config.py). Nhiều siêu tham số có thể ghi đè bằng biến môi trường `TM_*` / `OKG_*` (xem mục 4).

---

## 4. Các kịch bản đánh giá & so sánh

Các can thiệp KG được điều khiển bằng **biến môi trường** (đặt trước lệnh), áp dụng đồng nhất train + test.

### 4.1. So sánh chính & kiểm định thống kê
```bash
# Đã có ở mục 3. Kiểm định ý nghĩa (paired bootstrap):
python main.py --stage test --use-ontokg --save-path CKPT_FULL --dump-preds preds_full.pkl
python main.py --stage test --no-ontokg  --save-path CKPT_BASE --dump-preds preds_base.pkl
python OntoKG/bootstrap_significance.py --a preds_full.pkl --b preds_base.pkl \
       --name-a Full --name-b Baseline --n-boot 10000
```

### 4.2. Thang nhiễu loạn tri thức (train‑time) — phân rã đóng góp
Huấn luyện lại với tri thức bị cắt/đổi để tách "kiến trúc" vs "nội dung":
```bash
OKG_ABLATE_EMPTY=1    python main.py --stage train --use-ontokg --no-save-sumbest --save-path E.pt --epochs 150   # đồ thị rỗng
OKG_NO_EDGES=1        python main.py --stage train --use-ontokg --no-save-sumbest --save-path N.pt --epochs 150   # chỉ nút
OKG_UNTYPE_EDGES=1    python main.py --stage train --use-ontokg --no-save-sumbest --save-path U.pt --epochs 150   # mất lược đồ
OKG_DROP_RELATIONS=relatedTo python main.py --stage train --use-ontokg --no-save-sumbest --save-path D.pt --epochs 150  # khuyết 1 quan hệ
OKG_ABLATE_SHUFFLE=1  python main.py --stage train --use-ontokg --no-save-sumbest --save-path S.pt --epochs 150   # tri thức sai bài
# (test mỗi cái với CÙNG biến môi trường)
```

### 4.3. Ablation KG lúc suy luận (nội hoá tri thức) — cùng một checkpoint
```bash
CKPT=./Results_Score/full_v2.pt
OKG_DROP_RELATIONS=relatedTo python main.py --stage test --use-ontokg --save-path $CKPT   # V1
OKG_UNTYPE_EDGES=1           python main.py --stage test --use-ontokg --save-path $CKPT   # V2
OKG_NO_EDGES=1               python main.py --stage test --use-ontokg --save-path $CKPT   # V3
OKG_EMPTY_SUBGRAPH=1         python main.py --stage test --use-ontokg --save-path $CKPT   # V4 (tắt KG)
```

### 4.4. Bán kính truy hồi subgraph (R0/R1/R2)
```bash
OKG_SUBGRAPH_HOPS=2 python main.py --stage train --use-ontokg --no-save-sumbest --save-path r2.pt --epochs 150
OKG_SUBGRAPH_HOPS=2 python main.py --stage test  --use-ontokg --save-path r2.pt
```

### 4.5. Chế độ vận hành online (cập nhật KG delta)
```bash
python main.py --stage test --use-ontokg --save-path $CKPT --test-mode online
```

### 4.6. Đánh giá tầng tri thức (độc lập mô hình)
```bash
python OntoKG/benchmark_query_speed.py        # Bảng tốc độ truy vấn 3 mức (L1/L2/L3)
python OntoKG/benchmark_link_prediction.py    # MRR/Hits@K (TransE vs baseline ngữ nghĩa)
python OntoKG/benchmark_streaming.py --n 1000 --ckpt $CKPT   # độ trễ streaming từng bài
python OntoKG/benchmark_kg_update_policy.py --n 3000 --stages 5   # mô phỏng chính sách cập nhật
```

### 4.7. Phân tích độ bền vững siêu tham số + ANOVA
```bash
# Lặp lại cho từng cấu hình và từng seed (41/42/43); ví dụ cấu hình capacity_up, seed 41:
export TM_NUM_LAYER=6 TM_NUM_HEADS=6 TM_DFF=1536
CKPT_R=./Results_Score/robust/capacity_up_s41.pt
TM_SEED=41 python main.py --stage train --use-ontokg --no-save-sumbest --save-path $CKPT_R --epochs 60
python main.py --stage test --use-ontokg --save-path $CKPT_R

# Khi đã đủ kết quả của mọi cấu hình × seed:
python OntoKG/anova_robustness.py   # Repeated Measures ANOVA + robustness score
```
Biến môi trường điều khiển siêu tham số cho robustness: `TM_NUM_LAYER`, `TM_NUM_HEADS`, `TM_DFF`, `TM_DROPOUT`, `TM_MMOE_EXPERTS`, `TM_MMOE_DROPOUT`, `TM_MMOE_TEMP`, `TM_MMOE_LAMBDA`, `TM_SEED`, `OKG_GATE_BIAS_KEY`, `OKG_GATE_BIAS_SUM`, `OKG_KG_LR_MULT`.

---

## 5. Cấu trúc mã nguồn

```
main.py                        Điểm vào duy nhất (--stage split|ontokg|train|test)
conf.py                        Siêu tham số kiến trúc & huấn luyện
pipeline_config.py             Đường dẫn dữ liệu & cấu hình OntoKG
split_dataset.py               Chia train/val/test cố định

transmtl/
  model.py                     TransformerMTL: Encoder, MMoE, Decoder+Copy, CRF, các điểm fusion
  fusion.py                    GraphEncoder (R‑GCN+GATv2), GatedFusion, GatedKGDecoderFusion
  train.py                     Vòng huấn luyện: PCGrad, trọng số học được, RESCUE, guard checkpoint
  tester.py                    Đánh giá (offline/online), beam search, dump dự đoán
  bridge.py                    Cầu nối KG↔model (backend local/neo4j; can thiệp train-time)
  data.py, preprocessing.py    Dataset, BPE, embedding FastText, BIOES
  losses.py, evaluation.py     Hàm mất mát; ROUGE & F1 từ khoá

OntoKG/
  module1..7                   Pipeline xây KG (preprocess → NER → linking → relation → KG → ontology → KGE)
  module9_local_retrieval.py   Backend truy vấn KG cục bộ (không cần DB)
  module10_online_inference.py Augmenter online + can thiệp ontology lúc test
  module8_neo4j_loader.py, module9_neo4j_retrieval.py   Backend Neo4j (tùy chọn)
  benchmark_*.py               Các script đánh giá tầng tri thức (mục 4.6)
  bootstrap_significance.py    Kiểm định paired bootstrap
  anova_robustness.py          Phân tích RM-ANOVA (mục 4.7)
```

---

## 6. Ghi chú

- Kết quả (`Results_Score/`), dữ liệu (`data/`, `data_split/`), từ vựng BPE (`vocab_subword/`, tự dựng lại khi huấn luyện) và checkpoint (`*.pt`) **không được đưa lên Git** (xem `.gitignore`).
- Cache subgraph test (`data/test_sg_cache.pkl`) tự tách khoá theo chế độ/bán kính; xoá file này nếu xây lại KG.
- Toàn bộ thí nghiệm dùng seed 42 (trừ phân tích robustness dùng 41/42/43).
