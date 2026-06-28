"""Cấu hình tập trung cho toàn bộ pipeline.

Tất cả các đường dẫn đều tính từ thư mục gốc của dự án (mmsa-fusion/).
"""
from pathlib import Path

# ----- Đường dẫn -----
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # data.zip giải nén vào đây (data/*.jpg, *.txt)
FEATURE_DIR = ROOT / "features"            # cache embedding CLIP
RESULT_DIR = ROOT / "results"              # metrics + biểu đồ
for _d in (DATA_DIR, RAW_DIR, FEATURE_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MANIFEST_CSV = DATA_DIR / "manifest.csv"   # id,text,image,label (487 mẫu có nhãn)
FEATURE_NPZ = FEATURE_DIR / "clip_features.npz"

# ----- Nguồn dữ liệu (HuggingFace) -----
HF_REPO = "xwycyj/MVSA-Single"
DATA_ZIP_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/data.zip"
TEST_JSON_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/test.json"

# ----- Nhãn -----
# MVSA-Single: 0 = Negative, 1 = Neutral, 2 = Positive
LABELS = ["Negative", "Neutral", "Positive"]
NUM_CLASSES = len(LABELS)

# ----- Cảm xúc chi tiết (zero-shot bằng CLIP) -----
# MVSA-Single KHÔNG có nhãn cảm xúc chi tiết, nên ta không train supervised được.
# Thay vào đó dùng CLIP zero-shot: so embedding ảnh/text với embedding các câu mô tả
# cảm xúc. Taxonomy mặc định: 6 cảm xúc cơ bản của Ekman + "neutral".
# Mỗi mục: key (tiếng Anh, dùng để tạo prompt), adj (tính từ để ghép prompt), vi (hiển thị).
EMOTIONS = [
    {"key": "joy",      "adj": "joyful, happy",   "vi": "Vui / Hạnh phúc"},
    {"key": "sadness",  "adj": "sad, sorrowful",  "vi": "Buồn"},
    {"key": "anger",    "adj": "angry, furious",  "vi": "Giận dữ"},
    {"key": "fear",     "adj": "fearful, scared", "vi": "Sợ hãi"},
    {"key": "surprise", "adj": "surprised, amazed", "vi": "Ngạc nhiên"},
    {"key": "disgust",  "adj": "disgusted, repulsed", "vi": "Ghê tởm"},
    {"key": "neutral",  "adj": "neutral, calm, plain", "vi": "Trung tính"},
]
EMOTION_KEYS = [e["key"] for e in EMOTIONS]
NUM_EMOTIONS = len(EMOTIONS)

# Prompt ensemble: ghép tính từ cảm xúc vào nhiều khung câu rồi lấy trung bình
# embedding (kỹ thuật prompt-ensembling chuẩn của CLIP zero-shot). Tách riêng khung
# cho ẢNH và cho TEXT vì hai modality có domain mô tả khác nhau.
EMOTION_IMG_TEMPLATES = [
    "a photo that looks {adj}",
    "an image expressing a {adj} feeling",
    "a {adj} scene",
    "this picture feels {adj}",
]
EMOTION_TXT_TEMPLATES = [
    "a {adj} message",
    "a tweet that sounds {adj}",
    "this text expresses a {adj} feeling",
    "the writer feels {adj}",
]
# Trọng số fuse late: p = W_IMG * p_anh + (1 - W_IMG) * p_text
EMOTION_IMG_WEIGHT = 0.5

# Text encoder cho zero-shot emotion:
#   "multilingual" -> dùng CLIP đa ngữ (hỗ trợ TIẾNG VIỆT + ~50 ngôn ngữ). Model này
#                     được distill để KHỚP không gian ảnh của clip-ViT-B-32, nên vẫn
#                     dùng chung image encoder OpenAI ở trên.
#   "clip"         -> dùng text encoder CLIP gốc (chỉ tiếng Anh, nhanh, ít phụ thuộc).
EMOTION_TEXT_ENCODER = "multilingual"
EMOTION_MULTILINGUAL_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"

# ----- Mô hình encoder -----
CLIP_MODEL = "openai/clip-vit-base-patch32"   # 512-d cho cả image và text
EMB_DIM = 512

# ----- Huấn luyện -----
SEED = 42
N_FOLDS = 5
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
HIDDEN_DIM = 256
DROPOUT = 0.4
DEVICE = "cpu"  # máy không có GPU

# Lặp lại toàn bộ k-fold CV với N_REPEATS seed khác nhau rồi gộp (folds × seeds).
# >1 giúp ước lượng mean/std ÍT phụ thuộc vào một cách chia fold ngẫu nhiên duy nhất.
# OOF (out-of-fold) prediction để phục vụ kiểm định/calibration luôn lấy từ seed CHÍNH (SEED).
N_REPEATS = 3

# Cross-attention fusion: coi [z_img, z_txt] như chuỗi 2 token, cho qua multi-head
# self-attention nhỏ (Multimodal Transformer thu gọn) trên đặc trưng CLIP đóng băng.
ATTN_HEADS = 4
ATTN_DIM = 256

# ----- Kiểm định thống kê (bootstrap) -----
# Số lần resample bootstrap khi tính khoảng tin cậy (CI) và p-value cho hiệu giữa
# các mô hình / cho synergy. Dùng numpy thuần (không cần scipy).
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 12345
CI_ALPHA = 0.05            # CI 95%

# ----- Calibration -----
ECE_BINS = 10             # số bin cho reliability diagram / Expected Calibration Error
