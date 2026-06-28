# Multimodal Sentiment Analysis — Fusion (Đồ án môn Multimodal Machine Learning)

Đồ án minh hoạ **Challenge 1: Representation → Fusion** trong môn *Multimodal Machine
Learning* (CMU 11-777). Bài toán: dự đoán **cảm xúc** (Negative / Neutral / Positive)
của một bài đăng mạng xã hội gồm **ảnh + văn bản (tweet)**, bằng cách so sánh nhiều
**chiến lược kết hợp đa phương thức (fusion)** trên cùng một bộ đặc trưng CLIP.

> Tóm tắt 1 câu: *dùng CLIP (encoder đã huấn luyện, đóng băng) để mã hoá ảnh và text,
> rồi huấn luyện các fusion head nhỏ và so sánh xem cách kết hợp nào tốt nhất.*

## 1. Dataset
- **MVSA-Single** (Niu et al.) — các cặp ảnh–tweet thu thập từ Twitter, gán nhãn cảm xúc.
- Nguồn dùng trong đồ án: HuggingFace [`xwycyj/MVSA-Single`](https://huggingface.co/datasets/xwycyj/MVSA-Single).
- Nhãn đáng tin cậy (annotator đồng thuận) có sẵn cho **487 mẫu** (`test.json`). Đây là
  tập có giám sát của đồ án; vì nhỏ nên ta đánh giá bằng **Stratified 5-fold CV**.
- Phân bố lớp: 290 Negative / 141 Neutral / 56 Positive (mất cân bằng → dùng class weight + macro-F1).

## 2. Phương pháp (ánh xạ tới các thách thức của môn học)
| Thành phần | Thách thức (slide) |
|---|---|
| CLIP image/text encoder đóng băng | **Challenge 5 – Transference** (tận dụng mô hình lớn pretrained) |
| Không gian chung ảnh–text của CLIP | **Coordination** (Challenge 1b) |
| `early / late / gated / tensor fusion` | **Challenge 1a – Fusion** |
| So sánh unimodal vs multimodal, gate, phân tích | **Challenge 6 – Quantification** |

Các mô hình fusion (xem [src/fusion_models.py](src/fusion_models.py)):
1. **text_only / image_only** — baseline đơn phương thức (linear probe).
2. **early_fusion** — nối (concat) hai vector rồi MLP (joint fusion).
3. **additive_fusion** — cộng logits `f_img + f_txt`, không có cross-term; làm **mốc cộng tính** để đo synergy.
4. **late_fusion** — hai bộ phân loại riêng, trung bình xác suất (decision-level).
5. **gated_fusion** — học **gate** điều khiển trộn giữa ảnh và text (dominance/modulation).
6. **tensor_fusion** — tích ngoài (bilinear) bắt tương tác *multiplicative* (rút gọn từ TFN, Zadeh 2017).
7. **lowrank_fusion** — **low-rank** hoá tensor fusion (LMF, Liu et al. ACL 2018); ít tham số → tránh overfit.
8. **crossattn_fusion** — coi `[ảnh, text]` như chuỗi 2 token, **multi-head self-attention** cho hai modality attend lẫn nhau (Multimodal Transformer thu gọn).

## 3. Cài đặt chi tiết

### 3.1. Yêu cầu
- **Python ≥ 3.10** (đã kiểm thử trên **3.14**). Kiểm tra: `python --version`.
- **pip** mới: `python -m pip install --upgrade pip`.
- **Git** để clone.
- Không cần GPU — toàn bộ chạy **CPU-only**. Lần chạy đầu sẽ tải:
  dataset MVSA-Single (~211 MB) và mô hình CLIP (~600 MB) về cache HuggingFace.
- Dung lượng trống khuyến nghị: ~2–3 GB (dataset + cache model + đặc trưng).

### 3.2. Lấy mã nguồn
```bash
git clone https://github.com/<USERNAME>/mmsa-fusion.git
cd mmsa-fusion
```

### 3.3. Tạo môi trường ảo (khuyến nghị)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> Nếu PowerShell chặn script, chạy một lần:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.

**Linux / macOS (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3.4. Cài thư viện
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Bộ phụ thuộc chính: `torch`, `transformers`, `scikit-learn`, `numpy`, `pandas`,
`matplotlib`, `gradio`, `sentence-transformers` (xem [requirements.txt](requirements.txt)).
PyTorch ở đây là **bản CPU**; nếu muốn bản CUDA hãy cài theo hướng dẫn tại
<https://pytorch.org>.

### 3.5. Kiểm tra nhanh
```bash
python -c "import torch, transformers, sklearn; print('OK', torch.__version__)"
python -m src.pipeline --list      # liệt kê các stage, không tải gì
```

### 3.6. Chạy lần đầu
```bash
python -m src.pipeline             # tải dữ liệu → trích đặc trưng → train → đánh giá → biểu đồ
python -m src.app                  # mở demo Gradio: http://127.0.0.1:7860
```
> **Lưu ý:** `data/`, `features/`, các file model/log trong `results/`, và `report/`
> **không được commit** (xem `.gitignore`) — chúng tự sinh lại khi chạy pipeline.

### 3.7. Xử lý sự cố thường gặp
- **`ModuleNotFoundError`** → chưa kích hoạt venv hoặc chưa `pip install -r requirements.txt`.
- **Lỗi tải dataset/model** (mạng) → chạy lại; pipeline **cache** nên không tải lại phần đã có.
- **`UnicodeEncodeError` trên console Windows** → đã xử lý bằng ép UTF-8 trong
  `logging_utils.py`; nếu vẫn gặp khi chạy module lẻ, đặt biến môi trường `PYTHONUTF8=1`.
- **Chạy chậm/đầy RAM** ở bước `features` → đó là bước nặng nhất (encode CLIP), chỉ chạy
  một lần rồi được cache; các lần sau dùng `--skip-existing`.

Đã chạy thử trên **Windows 11, Python 3.14, PyTorch 2.11 (CPU-only)**.

## 4. Cách chạy

### Cách nhanh nhất — một lệnh (khuyến nghị)
Toàn bộ luồng được điều phối bởi [src/pipeline.py](src/pipeline.py):
```bash
python -m src.pipeline                 # chạy đủ: download → ... → train_final
python -m src.pipeline --list          # liệt kê các stage
python -m src.pipeline --skip-existing # bỏ qua stage đã có output (rerun nhanh)
python -m src.pipeline --from evaluate  # chạy lại từ bước đánh giá tới hết
python -m src.pipeline --only evaluate visualize   # chỉ chạy vài stage
python -m src.pipeline --model lowrank_fusion      # đổi model cho demo
```
Pipeline ghi log ra console **và** `results/pipeline.log`, in bảng tổng kết
thời gian + trạng thái từng stage, trả exit code != 0 nếu có stage lỗi (fail-fast,
hoặc `--keep-going` để chạy tiếp). Sau khi xong, chạy demo: `python -m src.app`.

### Hoặc chạy thủ công từng bước (tuần tự)
```bash
# B1. Tải dataset (~211MB) + dựng manifest 487 mẫu có nhãn
python -m src.download_data

# B2. Trích xuất & cache đặc trưng CLIP (tải model ~600MB lần đầu)
python -m src.extract_features

# B3. Huấn luyện + đánh giá CV (5-fold × nhiều seed) tất cả mô hình
#     -> results/metrics.json + results/oof_predictions.npz (OOF cho phân tích sau)
python -m src.train_eval

# B3a. Kiểm định thống kê (paired bootstrap): chênh lệch giữa các model có ý nghĩa không?
#      -> results/significance.json + fig_significance_*.png
python -m src.significance

# B3b. Đo synergy + KHOẢNG TIN CẬY bootstrap -> results/interaction.json + fig_interaction.png
python -m src.interaction_analysis

# B3c. Calibration (ECE + reliability diagram) -> results/calibration.json + fig_calibration.png
python -m src.calibration

# B3d. Error analysis định tính lớp Positive -> results/error_analysis.md + fig_error_positive.png
python -m src.error_analysis

# B3e. Độ bền khi thiếu phương thức -> results/robustness.json + fig_robustness.png
python -m src.robustness

# B4. Vẽ biểu đồ (so sánh, confusion, t-SNE, coordination) -> results/*.png
python -m src.visualize

# B5. Huấn luyện mô hình cuối cho demo + chạy demo Gradio
python -m src.train_final gated_fusion
python -m src.app        # mở http://127.0.0.1:7860

# B6. (Tuỳ chọn) Dự đoán CẢM XÚC CHI TIẾT bằng zero-shot CLIP (không cần train)
python -m src.zeroshot_emotion   # thử nhanh trên vài mẫu manifest
python -m src.app_emotion        # demo Gradio, mở http://127.0.0.1:7861
```

### Cảm xúc chi tiết (zero-shot)
Ngoài 3 lớp Negative/Neutral/Positive, đồ án có thêm nhánh **dự đoán cảm xúc chi tiết**
(Ekman 6 + neutral: vui / buồn / giận / sợ / ngạc nhiên / ghê tởm / trung tính).

Vì MVSA-Single **không có nhãn cảm xúc chi tiết**, ta không train supervised được; thay
vào đó dùng **CLIP zero-shot**: encode ảnh và text rồi so (cosine) với embedding của các
câu mô tả cảm xúc trong không gian chung của CLIP, fuse late hai modality ở mức xác suất
(xem [src/zeroshot_emotion.py](src/zeroshot_emotion.py)). Taxonomy, prompt template và
trọng số fuse chỉnh trong [src/config.py](src/config.py) (`EMOTIONS`, `EMOTION_*_TEMPLATES`,
`EMOTION_IMG_WEIGHT`). Demo hiển thị phân bố cảm xúc riêng cho ảnh, cho text và bản fuse.

**Hỗ trợ tiếng Việt:** mặc định text encoder dùng **CLIP đa ngữ**
(`sentence-transformers/clip-ViT-B-32-multilingual-v1`, ~50 ngôn ngữ gồm tiếng Việt),
được distill để khớp đúng không gian ảnh `clip-ViT-B-32` nên vẫn dùng chung image encoder.
Nhờ đó nhập caption tiếng Việt ("Hôm nay tôi rất vui" → *joy*) cho kết quả đúng. Muốn quay
về encoder gốc chỉ-tiếng-Anh, đặt `EMOTION_TEXT_ENCODER = "clip"` trong config.

## 4b. (Tuỳ chọn) Finetune CLIP trên GPU (Kaggle)

Pipeline chính dùng CLIP **đóng băng**. Nếu muốn **finetune end-to-end** (mở băng
encoder + train cùng fusion head) trên GPU miễn phí của Kaggle:

1. Mở [notebooks/train_finetune_kaggle.ipynb](notebooks/train_finetune_kaggle.ipynb)
   trên Kaggle, đặt **Accelerator = GPU** và **Internet = ON**, rồi *Run All*.
   Notebook tự tải MVSA-Single, finetune, và lưu `mmsa_clip_finetuned.pt`.

   Notebook đã tích hợp các cải tiến (cờ bật/tắt ở cell 2 để ablation):
   - `USE_FULL_MVSA` — dùng **~4511 mẫu** (nhãn từ `valid_pairlist.txt`, repo
     *fair_multimodal_sentiment*) thay vì 487; nhãn đã được **remap** về đúng quy ước
     project (kiểm chứng khớp 100% trên các id chung).
   - `LOSS="focal"` + `USE_SAMPLER` — cân bằng lớp Positive thiểu số (nâng macro-F1).
   - `USE_AUGMENT` — augment ảnh nhẹ khi train.
   - `RUN_CV` — bật 5-fold CV để có số đánh giá đáng tin.
   - Chống overfit (đòn bẩy chính chạm SOTA): ít lớp mở băng, dropout cao, LR encoder nhỏ,
     weight decay lớn, **cosine LR + warmup**, gradient clipping, label smoothing.

   **Hai notebook:**
   - [train_finetune_kaggle.ipynb](notebooks/train_finetune_kaggle.ipynb) — **3 lớp** (Neg/Neu/Pos),
     hướng **chạm SOTA** (~76% acc / ~73% macro-F1). Trung thực cho báo cáo học thuật.
   - [train_finetune_binary_kaggle.ipynb](notebooks/train_finetune_binary_kaggle.ipynb) —
     **nhị phân Pos/Neg** (bỏ Neutral), accuracy thường **~0.88–0.92**. Lưu ý: dữ liệu mất cân
     bằng ~85/15 nên acc cao một phần do đó (majority baseline ~0.85) — notebook in thêm
     macro-F1 + balanced accuracy để đánh giá thực chất.

   > ⚠️ **0.90 không đạt được trên bài 3 lớp** (trên cả SOTA của MVSA-Single). Muốn ~0.90
   > phải dùng notebook nhị phân.
2. **Đưa file `.pt` về máy** — chọn 1 trong 2:
   - **Thủ công:** tab *Output* của notebook → tải `mmsa_clip_finetuned.pt` /
     `mmsa_clip_binary.pt` → đặt vào `results/`.
   - **Tự động (Kaggle API):** cài `pip install kaggle`, đặt token `kaggle.json`
     (Account → *Create New API Token*) vào `~/.kaggle/`, rồi:
     ```bash
     python -m src.fetch_kaggle_model <username>/train-finetune-kaggle
     python -m src.fetch_kaggle_model <username>/train-finetune-binary-kaggle
     ```
     Script kéo output kernel về `results/` và in metadata (acc/F1, nhãn) của từng file.
3. Chạy demo với model đã finetune:
   ```bash
   python -m src.app_finetuned                       # bản 3 lớp (results/mmsa_clip_finetuned.pt)
   MMSA_FT_CKPT=results/mmsa_clip_binary.pt python -m src.app_finetuned   # bản nhị phân
   ```
   Hoặc dùng trong code: `load_finetuned(path)` ([src/finetuned_model.py](src/finetuned_model.py))
   → `(model, processor, metadata)`.

Kiến trúc dùng chung ở [src/finetuned_model.py](src/finetuned_model.py) khớp hệt class
trong notebook nên checkpoint nạp lại được (app tự đọc số nhãn từ metadata: 3 hay 2 lớp).

## 5. Cấu trúc thư mục
```
mmsa-fusion/
├── src/
│   ├── pipeline.py        # ORCHESTRATOR: chạy toàn bộ luồng bằng 1 lệnh
│   ├── logging_utils.py   # logging tập trung (console + results/pipeline.log)
│   ├── config.py          # cấu hình tập trung
│   ├── download_data.py   # tải MVSA-Single + manifest
│   ├── extract_features.py# CLIP -> đặc trưng 512-d (cache .npz)
│   ├── fusion_models.py    # 9 biến thể fusion (gồm additive, low-rank, cross-attention)
│   ├── train_eval.py      # CV (5-fold × nhiều seed), metrics + OOF predictions
│   ├── significance.py    # kiểm định thống kê paired bootstrap giữa các model
│   ├── interaction_analysis.py # đo synergy + CI bootstrap (tương tác phi cộng tính)
│   ├── calibration.py     # ECE + reliability diagram (mô hình tự tin đúng mức?)
│   ├── error_analysis.py  # phân tích định tính lớp Positive bị nhầm
│   ├── robustness.py      # độ bền khi thiếu phương thức
│   ├── visualize.py       # biểu đồ cho báo cáo
│   ├── train_final.py     # lưu mô hình cho demo
│   ├── finetuned_model.py # kiến trúc CLIP finetune (dùng chung với notebook)
│   ├── fetch_kaggle_model.py # tự động tải model .pt từ Kaggle về results/
│   ├── app_finetuned.py   # demo cho model finetune tải về từ Kaggle
│   └── app.py             # demo Gradio
├── notebooks/
│   ├── train_finetune_kaggle.ipynb         # finetune CLIP 3 lớp (hướng SOTA)
│   └── train_finetune_binary_kaggle.ipynb  # finetune CLIP nhị phân Pos/Neg (~0.90)
├── data/                  # dataset (tự tải, KHÔNG commit)
├── features/              # cache embedding (KHÔNG commit)
├── results/               # metrics + OOF + biểu đồ (gồm significance/calibration/error)
├── report/                # báo cáo + slide (KHÔNG commit — xem .gitignore)
├── requirements.txt
└── README.md
```
> `data/`, `features/`, `report/` và các artifact nặng trong `results/` (model `.pt`,
> `scalers.pkl`, log) **không nằm trong repo** — tự sinh lại khi chạy pipeline.

## 6. Kết quả & nhận xét
> Báo cáo chi tiết (`report/`) và slide không kèm trong repo. Các số liệu/biểu đồ dưới đây
> **tự sinh lại** trong `results/` sau khi chạy `python -m src.pipeline`.

Tóm tắt kết quả (5-fold × 3 seed, có paired bootstrap CI):
- `late_fusion` dẫn đầu (acc 69.5 / macro-F1 59.7) nhưng **cụm cộng tính (early/additive/late/gated)
  không phân biệt được nhau** về mặt thống kê; chúng vượt `text_only` **có ý nghĩa** (p<0.01).
- `tensor_fusion` & `crossattn_fusion` **thua có ý nghĩa** và **hiệu chỉnh kém nhất** (ECE 17.6% / 26.8%) → overfit.
- `lowrank_fusion` > `tensor_fusion` **+8.04 macro-F1 (p=0.006)** — low-rank vá được tensor.
- Synergy của early/gated/lowrank **không khác 0 có ý nghĩa** → tương tác ảnh–text **chủ yếu cộng tính/dư thừa**.

## 7. Hạn chế
- Chỉ 487 mẫu có nhãn đáng tin → dùng CV để giảm phương sai; con số tuyệt đối không
  nên so trực tiếp với SOTA huấn luyện trên toàn bộ MVSA.
- Encoder CLIP **đóng băng** (không fine-tune) do giới hạn CPU — đây là thiết kế
  "pretrained + linear probe" có chủ đích, không phải giới hạn của phương pháp.
