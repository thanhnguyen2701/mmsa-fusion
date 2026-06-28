"""Demo Gradio: nhập ẢNH + TEXT -> dự đoán CẢM XÚC CHI TIẾT (zero-shot CLIP).

Khác với app.py (3 lớp Negative/Neutral/Positive, có train), demo này dự đoán cảm
xúc chi tiết (vui/buồn/giận/sợ/ngạc nhiên/ghê tởm/trung tính) bằng CLIP zero-shot,
nên KHÔNG cần train hay file model nào. Hiển thị thêm phân tích riêng ẢNH và TEXT.

Chạy:  python -m src.app_emotion   (mở http://127.0.0.1:7861)
"""
import gradio as gr

from . import config as C
from .zeroshot_emotion import ZeroShotEmotion

print("[load] CLIP zero-shot emotion ...")
_z = ZeroShotEmotion()

# key (tiếng Anh) -> nhãn hiển thị tiếng Việt
_VI = {e["key"]: e["vi"] for e in C.EMOTIONS}


def _to_label(prob_dict):
    if prob_dict is None:
        return {}
    return {f"{_VI[k]} ({k})": v for k, v in prob_dict.items()}


def predict(image, text):
    if image is None and not (text and text.strip()):
        return {}, {}, {}, "Vui lòng tải lên ảnh và/hoặc nhập text."
    out = _z.predict(image, text or "")
    top_key, top_p = out["top"]
    note = (f"**Cảm xúc nổi bật: {_VI[top_key]} ({top_key})** - {top_p*100:.1f}%  \n"
            f"Fuse late với trọng số ẢNH={C.EMOTION_IMG_WEIGHT:.2f}, "
            f"TEXT={1-C.EMOTION_IMG_WEIGHT:.2f}. "
            "Cột ẢNH/TEXT cho thấy modality nào dẫn dắt cảm xúc nào (zero-shot, không train).")
    return _to_label(out["fused"]), _to_label(out["image"]), _to_label(out["text"]), note


with gr.Blocks(title="Multimodal Emotion - Zero-shot CLIP") as demo:
    gr.Markdown("# Dự đoán cảm xúc chi tiết (Zero-shot CLIP)\n"
                "Dự án môn **Multimodal Machine Learning**. Thay vì chỉ 3 lớp "
                "Negative/Neutral/Positive, demo này dự đoán **cảm xúc chi tiết** "
                "(Ekman 6 + neutral) bằng cách so embedding ảnh/text với mô tả cảm xúc "
                "trong không gian chung của CLIP - không cần train.  \n"
                "Hỗ trợ nhập **tiếng Việt** (CLIP đa ngữ). Ví dụ: "
                "*'Hôm nay tôi rất vui, một buổi sáng tuyệt vời!'*")
    with gr.Row():
        with gr.Column():
            inp_img = gr.Image(type="pil", label="Ảnh")
            inp_txt = gr.Textbox(label="Text / caption (tiếng Việt hoặc tiếng Anh)", lines=2,
                                 placeholder="Ví dụ: Không thể tin được, thật bất ngờ!")
            btn = gr.Button("Dự đoán cảm xúc", variant="primary")
        with gr.Column():
            out_fused = gr.Label(num_top_classes=5, label="Cảm xúc (fuse ảnh + text)")
            out_note = gr.Markdown()
    with gr.Row():
        out_img = gr.Label(num_top_classes=4, label="Chỉ từ ẢNH")
        out_txt = gr.Label(num_top_classes=4, label="Chỉ từ TEXT")
    btn.click(predict, [inp_img, inp_txt], [out_fused, out_img, out_txt, out_note])

if __name__ == "__main__":
    demo.launch(server_port=7861)
