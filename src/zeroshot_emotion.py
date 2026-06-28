"""Dự đoán CẢM XÚC CHI TIẾT (emotion) bằng CLIP zero-shot - không cần train.

Vì sao zero-shot?
  MVSA-Single chỉ có nhãn Negative/Neutral/Positive, KHÔNG có nhãn cảm xúc chi tiết
  (vui, buồn, giận...). Vì vậy không thể train supervised. Nhưng CLIP đã học một
  không gian chung ảnh-text, nên ta có thể "hỏi" trực tiếp: ảnh/text này gần với
  câu mô tả cảm xúc nào nhất?

Cách làm (Challenge 1 - Fusion ở mức quyết định + Challenge 5 - Transference):
  1. Với mỗi cảm xúc, tạo nhiều prompt ("a photo that looks joyful", ...) rồi encode
     bằng CLIP text encoder, lấy TRUNG BÌNH (prompt-ensembling) -> 1 vector lớp.
     Làm riêng cho ẢNH (EMOTION_IMG_TEMPLATES) và TEXT (EMOTION_TXT_TEMPLATES).
  2. Chuẩn hoá L2 mỗi vector (ảnh, text, vector lớp).
  3. logits = logit_scale * <emb, class_emb>  ->  softmax  -> phân bố xác suất.
  4. Fuse late: p = w * p_anh + (1-w) * p_text  (w = EMOTION_IMG_WEIGHT).

Dùng như thư viện:
    z = ZeroShotEmotion()
    out = z.predict(pil_image, "what a beautiful morning!")
    out["fused"]  -> {"joy": 0.6, "neutral": 0.2, ...}

Chạy nhanh từ CLI (lấy vài mẫu từ manifest để xem kết quả):
    python -m src.zeroshot_emotion
"""
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config as C


def _as_tensor(out):
    """transformers>=5 trả về BaseModelOutputWithPooling; <5 trả về Tensor."""
    return out if torch.is_tensor(out) else out.pooler_output


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class ZeroShotEmotion:
    """Bộ dự đoán cảm xúc zero-shot dựa trên CLIP (đóng băng)."""

    def __init__(self, model=None, proc=None, device=C.DEVICE, text_encoder=None):
        self.device = device
        self.model = (model or CLIPModel.from_pretrained(C.CLIP_MODEL)).to(device).eval()
        self.proc = proc or CLIPProcessor.from_pretrained(C.CLIP_MODEL)
        # logit_scale đã học của CLIP (thường ~100 sau exp)
        self.logit_scale = self.model.logit_scale.exp().item()

        # Text encoder: "multilingual" (hỗ trợ tiếng Việt) hoặc "clip" (chỉ tiếng Anh).
        # Bản đa ngữ được distill để khớp không gian ảnh clip-ViT-B-32 -> vẫn dùng chung
        # image encoder OpenAI ở trên, chỉ thay đường encode TEXT.
        self.text_mode = text_encoder or C.EMOTION_TEXT_ENCODER
        self._st = None
        if self.text_mode == "multilingual":
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(C.EMOTION_MULTILINGUAL_MODEL, device=device)

        # Tính trước embedding cho các lớp cảm xúc (ảnh và text riêng)
        self.img_class_emb = self._build_class_emb(C.EMOTION_IMG_TEMPLATES)
        self.txt_class_emb = self._build_class_emb(C.EMOTION_TXT_TEMPLATES)

    @torch.no_grad()
    def _encode_text(self, texts):
        if self._st is not None:  # multilingual: hỗ trợ tiếng Việt
            emb = self._st.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
            return torch.tensor(np.asarray(emb), dtype=torch.float32, device=self.device)
        p = self.proc(text=texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=77).to(self.device)
        return _as_tensor(self.model.get_text_features(**p))

    @torch.no_grad()
    def _encode_image(self, images):
        p = self.proc(images=images, return_tensors="pt").to(self.device)
        return _as_tensor(self.model.get_image_features(**p))

    @torch.no_grad()
    def _build_class_emb(self, templates) -> torch.Tensor:
        """Với mỗi cảm xúc: encode tất cả prompt -> chuẩn hoá -> trung bình -> chuẩn hoá.
        Trả về tensor [NUM_EMOTIONS, EMB_DIM] đã L2-normalize."""
        class_vecs = []
        for emo in C.EMOTIONS:
            prompts = [t.format(adj=emo["adj"]) for t in templates]
            emb = _l2norm(self._encode_text(prompts))   # [P, D]
            mean = _l2norm(emb.mean(dim=0, keepdim=True))  # [1, D]
            class_vecs.append(mean)
        return torch.cat(class_vecs, dim=0)  # [K, D]

    def _probs(self, emb: torch.Tensor, class_emb: torch.Tensor) -> np.ndarray:
        sims = _l2norm(emb) @ class_emb.T            # [1, K] cosine
        logits = self.logit_scale * sims
        return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def predict(self, image: Image.Image, text: str, img_weight: float = None):
        """Trả về dict gồm phân bố xác suất cảm xúc cho ảnh, text và bản fuse.

        - image: PIL.Image hoặc None (khi None chỉ dùng text)
        - text:  chuỗi tweet/caption (có thể rỗng)
        Kết quả: {"image": {...}, "text": {...}, "fused": {...}, "top": (key, prob)}
        mỗi dict con ánh xạ key cảm xúc -> xác suất.
        """
        w = C.EMOTION_IMG_WEIGHT if img_weight is None else img_weight
        keys = C.EMOTION_KEYS

        p_img = p_txt = None
        if image is not None:
            emb_i = self._encode_image([image.convert("RGB")])
            p_img = self._probs(emb_i, self.img_class_emb)
        if text and text.strip():
            emb_t = self._encode_text([text[:300]])
            p_txt = self._probs(emb_t, self.txt_class_emb)

        # Fuse late, bỏ qua modality bị thiếu
        if p_img is not None and p_txt is not None:
            fused = w * p_img + (1 - w) * p_txt
        elif p_img is not None:
            fused = p_img
        elif p_txt is not None:
            fused = p_txt
        else:
            fused = np.ones(C.NUM_EMOTIONS, dtype=np.float32) / C.NUM_EMOTIONS

        def _d(p):
            return None if p is None else {k: float(v) for k, v in zip(keys, p)}

        top_i = int(np.argmax(fused))
        return {
            "image": _d(p_img),
            "text": _d(p_txt),
            "fused": _d(fused),
            "top": (keys[top_i], float(fused[top_i])),
        }


def _demo_cli():
    """Chạy thử trên vài mẫu đầu của manifest để kiểm chứng nhanh."""
    import csv
    z = ZeroShotEmotion()
    print(f"[info] text_encoder={z.text_mode} | cảm xúc: {C.EMOTION_KEYS}")
    try:
        with open(C.MANIFEST_CSV, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))[:5]
    except FileNotFoundError:
        print("[!] Chưa có manifest. Chạy 'python -m src.download_data' trước.")
        return
    for r in rows:
        try:
            im = Image.open(C.ROOT / r["image"]).convert("RGB")
        except Exception:
            im = None
        out = z.predict(im, r["text"])
        ranked = sorted(out["fused"].items(), key=lambda kv: -kv[1])
        top3 = ", ".join(f"{k}={v:.2f}" for k, v in ranked[:3])
        print(f"\n[id {r['id']}] text: {r['text'][:70]!r}")
        print(f"   3-lớp gốc = {C.LABELS[int(r['label'])]:8s} | emotion (fuse) -> {top3}")


if __name__ == "__main__":
    _demo_cli()
