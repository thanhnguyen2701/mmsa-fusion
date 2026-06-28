"""Demo Gradio cho model CLIP đã FINETUNE (tải về từ Kaggle).

Khác app.py (dùng CLIP đóng băng + fusion head trên đặc trưng cache), app này nạp
một checkpoint end-to-end: CLIP (đã finetune) + gated fusion head trong cùng 1 file.

Chuẩn bị:
  1. Train trên Kaggle bằng notebooks/train_finetune_kaggle.ipynb
  2. Tải file artifact (mặc định tên `mmsa_clip_finetuned.pt`) về máy
  3. Đặt vào thư mục results/ (hoặc trỏ qua biến môi trường MMSA_FT_CKPT)

Chạy:  python -m src.app_finetuned   (mở http://127.0.0.1:7862)
"""
import os

import torch
import gradio as gr

from . import config as C
from .finetuned_model import load_finetuned

CKPT_PATH = os.environ.get("MMSA_FT_CKPT", str(C.RESULT_DIR / "mmsa_clip_finetuned.pt"))

if not os.path.exists(CKPT_PATH):
    raise SystemExit(
        f"Không tìm thấy checkpoint finetune: {CKPT_PATH}\n"
        "Hãy train trên Kaggle (notebooks/train_finetune_kaggle.ipynb), tải file "
        "mmsa_clip_finetuned.pt về và đặt vào results/, hoặc set MMSA_FT_CKPT."
    )

print(f"[load] checkpoint finetune: {CKPT_PATH}")
_model, _proc, _meta = load_finetuned(CKPT_PATH, device="cpu")
_labels = _meta.get("labels", C.LABELS)
print(f"[ok] model={_meta.get('clip_model_name')} | finetune={_meta.get('finetune_mode')} "
      f"| labels={_labels}")


@torch.no_grad()
def predict(image, text):
    if image is None:
        return {l: 0.0 for l in _labels}, "Vui lòng tải lên một ảnh."
    enc = _proc(text=[text or "no text"], images=[image.convert("RGB")],
                return_tensors="pt", padding=True, truncation=True, max_length=77)
    logits = _model(enc["pixel_values"], enc["input_ids"], enc["attention_mask"])
    probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
    conf = {_labels[i]: float(probs[i]) for i in range(len(_labels))}

    note = f"Model finetune ({_meta.get('finetune_mode', '?')})"
    if _model._last_gate is not None:
        g = _model._last_gate
        note += f" | gate ANH={g:.2f}, TEXT={1-g:.2f} (nghiêng về {'ANH' if g > 0.5 else 'TEXT'})"
    return conf, note


with gr.Blocks(title="MMSA - CLIP Finetuned Demo") as demo:
    gr.Markdown("# Multimodal Sentiment - CLIP **đã finetune**\n"
                "Encoder CLIP được huấn luyện cùng fusion head (end-to-end) trên MVSA-Single.")
    with gr.Row():
        with gr.Column():
            inp_img = gr.Image(type="pil", label="Ảnh")
            inp_txt = gr.Textbox(label="Text / caption", lines=2,
                                 placeholder="Ví dụ: What a beautiful morning!")
            btn = gr.Button("Dự đoán cảm xúc", variant="primary")
        with gr.Column():
            out_lbl = gr.Label(num_top_classes=3, label="Xác suất cảm xúc")
            out_note = gr.Markdown()
    btn.click(predict, [inp_img, inp_txt], [out_lbl, out_note])

if __name__ == "__main__":
    demo.launch()
