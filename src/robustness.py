"""Độ bền với thiếu phương thức (Missing-Modality Robustness).

Liên hệ slide Lecture 3.1 - "Adaptability to Missing Modalities" (slide 21) và
"Heterogeneity in Noise: Studying Robustness / Missing Modalities" (slide 97-98).

Cách đo: huấn luyện mỗi mô hình fusion bình thường (đủ 2 modality) bằng Stratified
5-fold CV, NHƯNG lúc đánh giá ta che (zero-out) một modality để mô phỏng nó BỊ THIẾU,
rồi đo độ rớt accuracy / macro-F1 so với khi đủ 2 modality.

Lưu ý: đặc trưng được StandardScaler chuẩn hoá (mean≈0), nên "zero-out" = thay
modality vắng mặt bằng vector trung bình của tập train (mốc tự nhiên cho "không có
thông tin"). Kết quả cho biết fusion nào *bền* khi triển khai thực tế (một nguồn lỗi).

Đọc đặc trưng đã cache. Chạy:  python -m src.robustness
"""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import fusion_models as M
from .train_eval import set_seed, load_features, train_one

# Chỉ các mô hình ĐA phương thức mới có ý nghĩa khi che modality.
FUSION_MODELS = ["early_fusion", "additive_fusion", "late_fusion",
                 "gated_fusion", "tensor_fusion", "lowrank_fusion", "crossattn_fusion"]
# Các điều kiện test: giữ cả hai / chỉ ảnh (che text) / chỉ text (che ảnh).
CONDITIONS = ["both", "image_only_input", "text_only_input"]


def predict(model, Xi, Xt):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xi), torch.tensor(Xt)).argmax(-1).numpy()


def mask(Xi, Xt, condition):
    """Trả về (image, text) sau khi che modality để mô phỏng thiếu phương thức.
    Đặc trưng đã chuẩn hoá -> modality vắng mặt = vector 0 (≈ trung bình train)."""
    xi, xt = Xi.copy(), Xt.copy()
    if condition == "image_only_input":   # giữ ảnh, che text
        xt = np.zeros_like(xt)
    elif condition == "text_only_input":  # giữ text, che ảnh
        xi = np.zeros_like(xi)
    return xi, xt


def run_model(name: str, img: np.ndarray, txt: np.ndarray, y: np.ndarray):
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    scores = {c: {"acc": [], "mf1": []} for c in CONDITIONS}

    for tr, va in skf.split(img, y):
        si = StandardScaler().fit(img[tr]); st = StandardScaler().fit(txt[tr])
        Xi_tr = np.asarray(si.transform(img[tr]), dtype=np.float32)
        Xi_va = np.asarray(si.transform(img[va]), dtype=np.float32)
        Xt_tr = np.asarray(st.transform(txt[tr]), dtype=np.float32)
        Xt_va = np.asarray(st.transform(txt[va]), dtype=np.float32)

        counts = np.bincount(y[tr], minlength=C.NUM_CLASSES).astype(np.float32)
        cw = torch.tensor(counts.sum() / (C.NUM_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)

        set_seed(C.SEED)
        model = M.build(name)
        model = train_one(model, Xi_tr, Xt_tr, y[tr], Xi_va, Xt_va, y[va], cw)

        for c in CONDITIONS:
            mi, mt = mask(Xi_va, Xt_va, c)
            pred = predict(model, mi, mt)
            scores[c]["acc"].append(accuracy_score(y[va], pred))
            scores[c]["mf1"].append(f1_score(y[va], pred, average="macro", zero_division=0))

    cond = {c: {"acc": float(np.mean(scores[c]["acc"])),
                "mf1": float(np.mean(scores[c]["mf1"]))} for c in CONDITIONS}
    # độ rớt accuracy so với 'both' (điểm %)
    full = cond["both"]["acc"]
    out = {
        "model": name,
        **cond,
        "drop_when_text_missing": round((full - cond["image_only_input"]["acc"]) * 100, 2),
        "drop_when_image_missing": round((full - cond["text_only_input"]["acc"]) * 100, 2),
        "worst_case_acc": round(min(cond["image_only_input"]["acc"],
                                    cond["text_only_input"]["acc"]) * 100, 2),
    }
    return out


def main():
    set_seed(C.SEED)
    img, txt, y = load_features()
    results = {}
    for name in FUSION_MODELS:
        print(f"=== {name} ===")
        r = run_model(name, img, txt, y)
        results[name] = r
        print(f"  both={r['both']['acc']*100:5.2f}  |  "
              f"chỉ-ảnh(che text)={r['image_only_input']['acc']*100:5.2f}  |  "
              f"chỉ-text(che ảnh)={r['text_only_input']['acc']*100:5.2f}  |  "
              f"rớt(text mất)={r['drop_when_text_missing']:+.2f}  rớt(ảnh mất)={r['drop_when_image_missing']:+.2f}")

    out_json = C.RESULT_DIR / "robustness.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] lưu -> {out_json.name}")

    # ----- Biểu đồ: accuracy theo 3 điều kiện -----
    names = list(results.keys())
    x = np.arange(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (cond, lbl, color) in enumerate([
        ("both", "Đủ 2 modality", "#4C72B0"),
        ("image_only_input", "Chỉ ảnh (mất text)", "#DD8452"),
        ("text_only_input", "Chỉ text (mất ảnh)", "#55A868"),
    ]):
        vals = [results[n][cond]["acc"] * 100 for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=9)
    ax.set_ylabel("Accuracy (%) - 5-fold CV")
    ax.set_title("Độ bền với THIẾU PHƯƠNG THỨC: che 1 modality lúc test\n"
                 "(khoảng cách so với 'đủ 2 modality' = độ nhạy với mất phương thức)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_fig = C.RESULT_DIR / "fig_robustness.png"
    fig.savefig(out_fig, dpi=130)
    plt.close(fig)
    print(f"[ok] {out_fig.name}")


if __name__ == "__main__":
    main()
