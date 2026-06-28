"""Tạo biểu đồ cho báo cáo.

1. So sánh Accuracy / Weighted-F1 / Macro-F1 giữa các mô hình (có error bar).
2. Confusion matrix của mô hình fusion tốt nhất.
3. t-SNE không gian đặc trưng (image / text / concat) tô màu theo nhãn.
4. Coordination: phân bố độ tương đồng cosine CLIP giữa ảnh và text của cùng
   một mẫu so với cặp ngẫu nhiên (minh hoạ "modality coordination").

Chạy:  python -m src.visualize
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from . import config as C


def load():
    metrics = json.loads((C.RESULT_DIR / "metrics.json").read_text(encoding="utf-8"))
    d = np.load(C.FEATURE_NPZ, allow_pickle=True)
    return metrics, d["image"], d["text"], d["label"]


def plot_comparison(metrics):
    from .train_eval import MODEL_ORDER
    order = [m for m in MODEL_ORDER if m in metrics]
    names = [m.replace("_", "\n") for m in order]
    x = np.arange(len(order))
    w = 0.27

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, (key, lbl, color) in enumerate([
        ("acc", "Accuracy", "#4C72B0"),
        ("wf1", "Weighted-F1", "#DD8452"),
        ("mf1", "Macro-F1", "#55A868"),
    ]):
        means = [metrics[m][f"{key}_mean"] * 100 for m in order]
        stds = [metrics[m][f"{key}_std"] * 100 for m in order]
        bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=lbl, color=color)
        for b, mv in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, mv + 0.4, f"{mv:.1f}",
                    ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("% (5-fold CV)")
    ax.set_title("So sánh các chiến lược Fusion - MVSA-Single (đặc trưng CLIP đóng băng)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = C.RESULT_DIR / "fig_comparison.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name}")


def plot_confusion(metrics):
    # chọn mô hình có macro-F1 tốt nhất
    best = max(metrics, key=lambda m: metrics[m]["mf1_mean"])
    cm = np.array(metrics[best]["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(C.NUM_CLASSES)); ax.set_yticks(range(C.NUM_CLASSES))
    ax.set_xticklabels(C.LABELS); ax.set_yticklabels(C.LABELS)
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    ax.set_title(f"Confusion matrix - {best}\n(chuẩn hoá theo hàng)")
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n({int(cm[i,j])})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    out = C.RESULT_DIR / "fig_confusion.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name} (mô hình tốt nhất: {best})")


def plot_tsne(img, txt, y):
    fused = np.concatenate([img, txt], axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#C44E52", "#8172B3", "#55A868"]
    for ax, (title, X) in zip(axes, [("Ảnh (CLIP)", img), ("Text (CLIP)", txt), ("Early fusion (concat)", fused)]):
        Z = TSNE(n_components=2, init="pca", perplexity=30, random_state=C.SEED).fit_transform(X)
        for c in range(C.NUM_CLASSES):
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.6, color=colors[c], label=C.LABELS[c])
        ax.set_title(title); ax.legend(fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("t-SNE không gian đặc trưng theo nhãn cảm xúc")
    fig.tight_layout()
    out = C.RESULT_DIR / "fig_tsne.png"
    fig.savefig(out, dpi=120); plt.close(fig)
    print(f"[ok] {out.name}")


def plot_coordination(img, txt):
    """Cosine giữa ảnh-text của CÙNG mẫu (paired) vs cặp ngẫu nhiên (random)."""
    def l2n(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
    I, T = l2n(img), l2n(txt)
    paired = np.sum(I * T, axis=1)
    rng = np.random.RandomState(C.SEED)
    perm = rng.permutation(len(T))
    random = np.sum(I * T[perm], axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(paired, bins=40, alpha=0.6, label=f"Cặp đúng (ảnh-text cùng mẫu), mean={paired.mean():.3f}", color="#4C72B0")
    ax.hist(random, bins=40, alpha=0.6, label=f"Cặp ngẫu nhiên, mean={random.mean():.3f}", color="#C44E52")
    ax.set_xlabel("Cosine similarity (không gian CLIP)"); ax.set_ylabel("Số mẫu")
    ax.set_title("Modality Coordination: CLIP kéo ảnh & text đúng cặp lại gần nhau")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = C.RESULT_DIR / "fig_coordination.png"
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name} (paired={paired.mean():.3f} vs random={random.mean():.3f})")


def main():
    metrics, img, txt, y = load()
    plot_comparison(metrics)
    plot_confusion(metrics)
    plot_coordination(img, txt)
    plot_tsne(img, txt, y)
    print("[done] tất cả biểu đồ ở results/")


if __name__ == "__main__":
    main()
