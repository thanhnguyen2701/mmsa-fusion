"""Các mô hình fusion - làm rõ Challenge 1 (Representation): Fusion.

Tất cả mô hình nhận đặc trưng CLIP ĐÓNG BĂNG (512-d cho mỗi modality) và học
một bộ phân loại nhỏ bên trên (linear probe / MLP). Đây là kiểu thiết kế
"pretrained encoder + fusion head" phổ biến trong multimodal ML.

Các chiến lược (theo slide môn học - Lecture 3.1 Multimodal Fusion):
  1. UnimodalHead      : chỉ 1 modality (baseline text-only / image-only)
  2. EarlyFusion       : nối (concat) 2 vector -> MLP  (early/joint fusion)
  3. AdditiveFusion    : z = f_img(img) + f_txt(text) ở mức logits, KHÔNG có số hạng
                         tương tác chéo (slide 42 "Additive Fusion"). Dùng làm MỐC
                         additive để đo phần tương tác phi cộng tính - synergy (slide 59-62).
  4. LateFusion        : 2 bộ phân loại riêng -> trung bình xác suất (decision-level)
  5. GatedAttentionFusion : học trọng số gate cho từng modality (additive có điều khiển)
  6. TensorFusion      : outer-product (bilinear) bắt tương tác multiplicative
                         (rút gọn từ Tensor Fusion Network, Zadeh et al. 2017) - slide 43-44
  7. LowRankFusion     : phân rã tensor trọng số thành nhân tử riêng từng modality (rank R)
                         -> tham số TUYẾN TÍNH thay vì (k+1)^2, giữ tương tác multiplicative
                         mà không overfit (Liu et al., ACL 2018 "LMF") - slide 45-51.
  8. CrossAttentionFusion : coi [img, text] như chuỗi 2 token, multi-head self-attention
                         cho hai modality attend lẫn nhau (Multimodal Transformer thu gọn).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def _mlp(in_dim, hidden, out_dim, dropout):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class UnimodalHead(nn.Module):
    """Baseline 1 modality: linear probe / MLP trên 1 vector đặc trưng."""

    def __init__(self, modality: str, dim=C.EMB_DIM, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        assert modality in ("image", "text")
        self.modality = modality
        self.net = _mlp(dim, hidden, n_classes, dropout)

    def forward(self, image, text):
        x = image if self.modality == "image" else text
        return self.net(x)


class EarlyFusion(nn.Module):
    """Early/joint fusion: concat([image, text]) -> MLP."""

    def __init__(self, dim=C.EMB_DIM, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.net = _mlp(2 * dim, hidden, n_classes, dropout)

    def forward(self, image, text):
        return self.net(torch.cat([image, text], dim=-1))


class AdditiveFusion(nn.Module):
    """Additive fusion (slide 42): z = f_img(image) + f_txt(text) ở mức LOGITS.

    Mỗi modality có nhánh riêng, cộng logits -> KHÔNG có số hạng tương tác chéo
    (multiplicative). Đây là MỐC additive "thuần" để định lượng phần tương tác
    phi cộng tính (non-additive interaction / synergy) mà các mô hình có tương
    tác chéo bắt được: synergy ≈ perf(mô hình có cross-term) − perf(additive).
    """

    def __init__(self, dim=C.EMB_DIM, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.img_branch = _mlp(dim, hidden, n_classes, dropout)
        self.txt_branch = _mlp(dim, hidden, n_classes, dropout)

    def forward(self, image, text):
        return self.img_branch(image) + self.txt_branch(text)   # logits -> CrossEntropy


class LateFusion(nn.Module):
    """Late/decision fusion: 2 nhánh riêng, trung bình logits (sau softmax)."""

    def __init__(self, dim=C.EMB_DIM, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.img_branch = _mlp(dim, hidden, n_classes, dropout)
        self.txt_branch = _mlp(dim, hidden, n_classes, dropout)

    def forward(self, image, text):
        pi = F.softmax(self.img_branch(image), dim=-1)
        pt = F.softmax(self.txt_branch(text), dim=-1)
        p = 0.5 * (pi + pt)
        return torch.log(p + 1e-8)   # trả về log-prob để dùng NLL/CE ổn định


class GatedAttentionFusion(nn.Module):
    """Gated fusion: học gate g in [0,1] để trộn có điều khiển giữa 2 modality.

    z = g * h_img + (1 - g) * h_txt,  với g phụ thuộc cả hai modality.
    Làm rõ ý niệm 'modality dominance/modulation' trong slide.
    """

    def __init__(self, dim=C.EMB_DIM, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.proj_img = nn.Linear(dim, hidden)
        self.proj_txt = nn.Linear(dim, hidden)
        self.gate = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.Sigmoid())
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))
        self._last_gate = None

    def forward(self, image, text):
        hi = self.proj_img(image)
        ht = self.proj_txt(text)
        g = self.gate(torch.cat([image, text], dim=-1))
        self._last_gate = g.detach().mean().item()
        z = g * hi + (1 - g) * ht
        return self.head(z)


class TensorFusion(nn.Module):
    """Tensor (bilinear) fusion rút gọn: bắt tương tác MULTIPLICATIVE giữa 2 modality.

    Thay vì outer-product đầy đủ (rất lớn), ta chiếu mỗi modality xuống k chiều
    rồi lấy tích ngoài k x k -> bắt tương tác bậc 2 (Zadeh et al., TFN 2017).
    Có thêm số hạng bậc 1 (đơn modality) qua việc thêm hằng số 1.
    """

    def __init__(self, dim=C.EMB_DIM, k=32, hidden=C.HIDDEN_DIM,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.k = k
        self.proj_img = nn.Linear(dim, k)
        self.proj_txt = nn.Linear(dim, k)
        # +1 cho mỗi nhánh để giữ số hạng bậc 1 (bias-augmented outer product)
        self.head = _mlp((k + 1) * (k + 1), hidden, n_classes, dropout)

    def forward(self, image, text):
        hi = torch.cat([self.proj_img(image), torch.ones(image.size(0), 1, device=image.device)], dim=-1)
        ht = torch.cat([self.proj_txt(text), torch.ones(text.size(0), 1, device=text.device)], dim=-1)
        # outer product -> (B, k+1, k+1) -> flatten
        outer = torch.einsum("bi,bj->bij", hi, ht).flatten(1)
        return self.head(outer)


class LowRankFusion(nn.Module):
    """Low-rank Multimodal Fusion - LMF (Liu et al., ACL 2018) - slide 45-51.

    Bản LOW-RANK của tensor fusion. Tensor fusion học một tensor trọng số tác động
    lên outer-product (k+1)x(k+1) -> bùng nổ tham số. LMF phân rã tensor đó thành
    R nhân tử riêng cho từng modality:

        z = sum_{r=1..R} ( (h_img · W_img^r) ⊙ (h_txt · W_txt^r) ) + b

    với h_m = [proj_m(x_m); 1] (bias-augmented). Nhờ phân rã, số tham số tương tác
    chỉ còn TUYẾN TÍNH theo k (R·(k+1)·C cho mỗi modality) thay vì bậc hai như tensor
    fusion -> vẫn bắt tương tác multiplicative nhưng hợp với dữ liệu nhỏ (chống overfit).
    """

    def __init__(self, dim=C.EMB_DIM, k=64, rank=4, hidden=None,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.rank = rank
        self.proj_img = nn.Linear(dim, k)
        self.proj_txt = nn.Linear(dim, k)
        self.drop = nn.Dropout(dropout)
        # nhân tử low-rank: (rank, k+1, n_classes) cho mỗi modality
        self.img_factor = nn.Parameter(torch.empty(rank, k + 1, n_classes))
        self.txt_factor = nn.Parameter(torch.empty(rank, k + 1, n_classes))
        self.bias = nn.Parameter(torch.zeros(n_classes))
        nn.init.xavier_normal_(self.img_factor)
        nn.init.xavier_normal_(self.txt_factor)

    def forward(self, image, text):
        B = image.size(0)
        pi = self.drop(F.relu(self.proj_img(image)))
        pt = self.drop(F.relu(self.proj_txt(text)))
        ones = torch.ones(B, 1, device=image.device)
        hi = torch.cat([pi, ones], dim=-1)   # (B, k+1)
        ht = torch.cat([pt, ones], dim=-1)
        # (B, k+1) x (rank, k+1, C) -> (rank, B, C)
        zi = torch.einsum("bk,rkc->rbc", hi, self.img_factor)
        zt = torch.einsum("bk,rkc->rbc", ht, self.txt_factor)
        z = (zi * zt).sum(0) + self.bias     # gộp theo rank -> (B, C)
        return z


class CrossAttentionFusion(nn.Module):
    """Cross-attention (Multimodal Transformer thu gọn) - slide "Multimodal Transformers".

    Coi hai vector CLIP như một CHUỖI 2 token [tok_img, tok_txt] rồi cho qua một lớp
    multi-head self-attention: mỗi modality được phép "chú ý" (attend) sang modality kia,
    nên token ảnh sau attention đã trộn thông tin từ text và ngược lại. Đây là dạng tương
    tác chéo *có điều kiện theo nội dung* (content-based), khác với gate (1 trọng số) hay
    tensor (tích ngoài cố định).

        [img;txt] (2 token, d) ─► MHA + residual + LayerNorm ─► FFN + residual + LN
                                ─► pool 2 token ─► classifier

    Vì đặc trưng đã đóng băng và chuỗi chỉ dài 2, lớp này rất nhẹ (chạy tốt trên CPU)
    nhưng vẫn minh hoạ đúng cơ chế attention của multimodal transformer.
    """

    def __init__(self, dim=C.EMB_DIM, d_model=C.ATTN_DIM, n_heads=C.ATTN_HEADS,
                 n_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        self.proj_img = nn.Linear(dim, d_model)
        self.proj_txt = nn.Linear(dim, d_model)
        # embedding phân biệt modality (giống positional/segment embedding)
        self.modality_emb = nn.Parameter(torch.zeros(2, d_model))
        nn.init.normal_(self.modality_emb, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, image, text):
        ti = self.proj_img(image) + self.modality_emb[0]
        tt = self.proj_txt(text) + self.modality_emb[1]
        seq = torch.stack([ti, tt], dim=1)            # (B, 2, d_model)
        a, _ = self.attn(seq, seq, seq)               # self-attention chéo 2 modality
        seq = self.norm1(seq + a)                     # residual + LN
        seq = self.norm2(seq + self.ffn(seq))         # FFN + residual + LN
        z = seq.mean(dim=1)                           # pool 2 token
        return self.head(z)


MODEL_REGISTRY = {
    "image_only": lambda: UnimodalHead("image"),
    "text_only": lambda: UnimodalHead("text"),
    "early_fusion": EarlyFusion,
    "additive_fusion": AdditiveFusion,
    "late_fusion": LateFusion,
    "gated_fusion": GatedAttentionFusion,
    "tensor_fusion": TensorFusion,
    "lowrank_fusion": LowRankFusion,
    "crossattn_fusion": CrossAttentionFusion,
}


def build(name: str) -> nn.Module:
    return MODEL_REGISTRY[name]()
