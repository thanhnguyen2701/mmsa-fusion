"""Kiến trúc CLIP finetune end-to-end + gated fusion head.

Khác với pipeline gốc (CLIP đóng băng + linear probe trên đặc trưng cache), file này
định nghĩa một model HỌC TỪ ĐẦU CẢ encoder: CLIP có thể được mở băng (partial/full)
và huấn luyện cùng fusion head bằng GPU (trên Kaggle).

QUAN TRỌNG: định nghĩa class ở đây phải KHỚP HỆT class trong notebook
`notebooks/train_finetune_kaggle.ipynb` thì checkpoint tải về mới load được.
Artifact lưu kèm metadata (clip_model_name, hidden, dropout, labels) nên hàm
`load_finetuned()` có thể dựng lại đúng kiến trúc mà không cần đoán tham số.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from transformers import CLIPModel, CLIPProcessor
except Exception:  # transformers là dependency tuỳ chọn cho nhánh finetune
    CLIPModel = CLIPProcessor = None


class GatedFusionCLIP(nn.Module):
    """CLIP encoder (finetunable) + gated fusion -> logits cảm xúc.

    finetune:
      - "frozen"  : đóng băng toàn bộ CLIP, chỉ học fusion head (end-to-end nhưng
                    encoder không đổi - tương đương baseline nhưng không cache).
      - "partial" : mở băng `unfreeze_layers` lớp transformer trên cùng của CẢ hai
                    encoder + hai projection (khuyến nghị cho dữ liệu nhỏ).
      - "full"    : mở băng toàn bộ CLIP (cần regularize/early-stop kỹ).
    """

    def __init__(self, clip_model_name: str = "openai/clip-vit-base-patch32",
                 n_classes: int = 3, hidden: int = 256, dropout: float = 0.3,
                 finetune: str = "partial", unfreeze_layers: int = 3):
        super().__init__()
        if CLIPModel is None:
            raise ImportError("Cần cài `transformers` để dùng GatedFusionCLIP.")
        self.clip = CLIPModel.from_pretrained(clip_model_name)
        self.clip_model_name = clip_model_name
        d = self.clip.config.projection_dim

        self.proj_img = nn.Linear(d, hidden)
        self.proj_txt = nn.Linear(d, hidden)
        self.gate = nn.Sequential(nn.Linear(2 * d, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))
        self._last_gate = None
        self.configure_finetune(finetune, unfreeze_layers)

    def configure_finetune(self, mode: str, k: int = 3) -> None:
        """Đặt requires_grad cho CLIP (không đổi cấu trúc nên không ảnh hưởng load)."""
        for p in self.clip.parameters():
            p.requires_grad = (mode == "full")
        if mode in ("full", "frozen"):
            return
        if mode == "partial":
            for p in self.clip.visual_projection.parameters():
                p.requires_grad = True
            for p in self.clip.text_projection.parameters():
                p.requires_grad = True
            for layer in self.clip.vision_model.encoder.layers[-k:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for layer in self.clip.text_model.encoder.layers[-k:]:
                for p in layer.parameters():
                    p.requires_grad = True

    def _encode(self, pixel_values, input_ids, attention_mask):
        # Tự tính embedding CLIP joint-space (512-d) thay vì get_*_features:
        # một số phiên bản transformers khiến get_image_features trả về object
        # BaseModelOutputWithPooling thay vì tensor -> tính tay cho ổn định mọi version.
        v = self.clip.vision_model(pixel_values=pixel_values)
        t = self.clip.text_model(input_ids=input_ids, attention_mask=attention_mask)
        v_pool = getattr(v, "pooler_output", None)
        t_pool = getattr(t, "pooler_output", None)
        v_pool = v_pool if v_pool is not None else v[1]
        t_pool = t_pool if t_pool is not None else t[1]
        zi = self.clip.visual_projection(v_pool)
        zt = self.clip.text_projection(t_pool)
        return zi, zt

    def forward(self, pixel_values, input_ids, attention_mask):
        zi, zt = self._encode(pixel_values, input_ids, attention_mask)
        hi = self.proj_img(zi)
        ht = self.proj_txt(zt)
        g = self.gate(torch.cat([zi, zt], dim=-1))
        self._last_gate = g.detach().mean().item()
        z = self.norm(g * hi + (1 - g) * ht)
        return self.head(z)


def load_finetuned(ckpt_path, device: str = "cpu"):
    """Nạp checkpoint finetune (.pt) -> (model eval, processor, metadata).

    Checkpoint là dict do notebook lưu, gồm: clip_model_name, hidden, dropout,
    n_classes, labels, model_state_dict.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GatedFusionCLIP(
        clip_model_name=ckpt["clip_model_name"],
        n_classes=ckpt.get("n_classes", 3),
        hidden=ckpt.get("hidden", 256),
        dropout=ckpt.get("dropout", 0.3),
        finetune="frozen",   # chế độ không ảnh hưởng cấu trúc -> load_state_dict OK
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    proc = CLIPProcessor.from_pretrained(ckpt["clip_model_name"])
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, proc, meta
