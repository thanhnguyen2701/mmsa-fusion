"""Trích xuất đặc trưng CLIP cho ảnh và text, rồi cache ra .npz.

Ý tưởng (Challenge 1 - Representation + Challenge 5 - Transference):
  - Dùng CLIP (openai/clip-vit-base-patch32) làm unimodal encoder ĐÃ HUẤN LUYỆN sẵn
    (transference: tận dụng tri thức từ mô hình lớn, không train lại encoder).
  - Ảnh  -> get_image_features -> vector 512 chiều
  - Text -> get_text_features  -> vector 512 chiều
  - Hai không gian này đã được CLIP "coordinate" (huấn luyện contrastive) nên
    rất thích hợp để minh họa fusion/coordination.

Embedding được cache lại => các thí nghiệm fusion về sau chạy trong vài giây.

Chạy:  python -m src.extract_features
"""
import csv
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config as C


def load_manifest():
    with open(C.MANIFEST_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _as_tensor(out):
    """transformers>=5 trả về BaseModelOutputWithPooling; <5 trả về Tensor."""
    if torch.is_tensor(out):
        return out
    return out.pooler_output


@torch.no_grad()
def main():
    if C.FEATURE_NPZ.exists():
        print(f"[skip] đã có cache: {C.FEATURE_NPZ.name}")
        return

    rows = load_manifest()
    print(f"[load] {len(rows)} mẫu từ manifest")

    print(f"[model] tải CLIP: {C.CLIP_MODEL} (lần đầu sẽ tải ~600MB) ...")
    model = CLIPModel.from_pretrained(C.CLIP_MODEL).to(C.DEVICE).eval()
    proc = CLIPProcessor.from_pretrained(C.CLIP_MODEL)

    img_feats, txt_feats, labels, ids = [], [], [], []
    bs = 16
    for start in range(0, len(rows), bs):
        batch = rows[start:start + bs]
        images, texts = [], []
        for r in batch:
            try:
                im = Image.open(C.ROOT / r["image"]).convert("RGB")
            except Exception:
                im = Image.new("RGB", (224, 224), (128, 128, 128))
            images.append(im)
            # CLIP text encoder giới hạn 77 token -> cắt bớt
            texts.append((r["text"] or "no text")[:300])

        # Ảnh
        pin = proc(images=images, return_tensors="pt").to(C.DEVICE)
        imf = _as_tensor(model.get_image_features(**pin))
        # Text
        ptn = proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(C.DEVICE)
        txf = _as_tensor(model.get_text_features(**ptn))

        img_feats.append(imf.cpu().numpy())
        txt_feats.append(txf.cpu().numpy())
        labels.extend(int(r["label"]) for r in batch)
        ids.extend(r["id"] for r in batch)
        print(f"\r[encode] {min(start+bs, len(rows))}/{len(rows)}", end="", flush=True)

    img = np.concatenate(img_feats).astype(np.float32)
    txt = np.concatenate(txt_feats).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    ids = np.array(ids)
    print(f"\n[shape] image={img.shape} text={txt.shape} labels={y.shape}")

    np.savez_compressed(C.FEATURE_NPZ, image=img, text=txt, label=y, ids=ids)
    print(f"[ok] lưu {C.FEATURE_NPZ}")


if __name__ == "__main__":
    main()
