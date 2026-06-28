"""Demo Gradio: nhập ẢNH + TEXT -> dự đoán cảm xúc (Negative/Neutral/Positive).

Pipeline:  ảnh+text -> CLIP encoder (đóng băng) -> StandardScaler -> fusion head.
Hiển thị xác suất 3 lớp và (nếu là gated_fusion) giá trị cổng gate cho biết
mô hình đang dựa nhiều hơn vào ẢNH hay TEXT.

Chạy:  python -m src.app   (mở http://127.0.0.1:7860)
"""
import pickle
import numpy as np
import torch
import gradio as gr
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config as C
from . import fusion_models as M

print("[load] CLIP + fusion head ...")
_clip = CLIPModel.from_pretrained(C.CLIP_MODEL).eval()
_proc = CLIPProcessor.from_pretrained(C.CLIP_MODEL)

_ckpt = torch.load(C.RESULT_DIR / "demo_model.pt", map_location="cpu", weights_only=False)
_model = M.build(_ckpt["name"])
_model.load_state_dict(_ckpt["state_dict"])
_model.eval()
with open(C.RESULT_DIR / "scalers.pkl", "rb") as f:
    _scalers = pickle.load(f)


def _as_tensor(out):
    return out if torch.is_tensor(out) else out.pooler_output


@torch.no_grad()
def _embed(image: Image.Image, text: str):
    pin = _proc(images=[image.convert("RGB")], return_tensors="pt")
    imf = _as_tensor(_clip.get_image_features(**pin)).numpy()
    ptn = _proc(text=[text or "no text"], return_tensors="pt", padding=True, truncation=True, max_length=77)
    txf = _as_tensor(_clip.get_text_features(**ptn)).numpy()
    return imf.astype(np.float32), txf.astype(np.float32)


@torch.no_grad()
def predict(image, text):
    if image is None:
        return {l: 0.0 for l in C.LABELS}, "Vui lòng tải lên một ảnh."
    imf, txf = _embed(image, text)
    Xi = torch.tensor(_scalers["image"].transform(imf).astype(np.float32))
    Xt = torch.tensor(_scalers["text"].transform(txf).astype(np.float32))
    out = _model(Xi, Xt)
    if isinstance(_model, M.LateFusion):
        probs = out.exp().squeeze(0).numpy()   # late trả về log-prob
    else:
        probs = torch.softmax(out, dim=-1).squeeze(0).numpy()
    conf = {C.LABELS[i]: float(probs[i]) for i in range(C.NUM_CLASSES)}

    note = f"Mô hình: {_ckpt['name']}"
    if hasattr(_model, "_last_gate") and _model._last_gate is not None:
        g = _model._last_gate
        note += f" | gate ANH={g:.2f}, TEXT={1-g:.2f} (mô hình nghiêng về {'ANH' if g>0.5 else 'TEXT'})"
    return conf, note


EXAMPLES_NOTE = (
    "Kéo thả một ảnh và nhập caption/tweet đi kèm. Mô hình dùng CLIP (đóng băng) "
    "để mã hoá hai modality rồi fusion head dự đoán cảm xúc tổng hợp."
)

with gr.Blocks(title="Multimodal Sentiment - Fusion Demo") as demo:
    gr.Markdown("# Multimodal Sentiment Analysis (Fusion)\n"
                "Dự án môn **Multimodal Machine Learning** - dataset MVSA-Single, đặc trưng CLIP.")
    gr.Markdown(EXAMPLES_NOTE)
    with gr.Row():
        with gr.Column():
            inp_img = gr.Image(type="pil", label="Ảnh")
            inp_txt = gr.Textbox(label="Text / caption", lines=2, placeholder="Ví dụ: What a beautiful morning!")
            btn = gr.Button("Dự đoán cảm xúc", variant="primary")
        with gr.Column():
            out_lbl = gr.Label(num_top_classes=3, label="Xác suất cảm xúc")
            out_note = gr.Markdown()
    btn.click(predict, [inp_img, inp_txt], [out_lbl, out_note])

if __name__ == "__main__":
    demo.launch()
