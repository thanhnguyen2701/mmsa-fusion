"""Calibration — mô hình có 'tự tin đúng mức' không? (góc Quantification).

Một mô hình *được hiệu chỉnh tốt* (well-calibrated): trong số các mẫu nó dự đoán với độ
tin cậy ~0.8 thì khoảng ~80% thực sự đúng. Accuracy/F1 không nói lên điều này — một mô
hình có thể đúng 70% nhưng luôn "hô" 0.99 (quá tự tin), gây hại khi cần ngưỡng quyết định.

Ta đo **Expected Calibration Error (ECE)**: chia các dự đoán theo độ tin cậy (max softmax)
vào `C.ECE_BINS` bin, mỗi bin so sánh |độ-chính-xác − độ-tin-cậy-trung-bình|, lấy trung
bình có trọng số theo số mẫu. ECE = 0 là hiệu chỉnh hoàn hảo. Kèm **reliability diagram**.

Dùng OOF probabilities (`results/oof_predictions.npz`) — xác suất trên dữ liệu mô hình
CHƯA thấy lúc train, nên ECE phản ánh đúng hành vi tổng quát hoá.

Chạy:  python -m src.calibration
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .logging_utils import _force_utf8_console
from .train_eval import MODEL_ORDER


def ece_and_bins(proba, y, n_bins=C.ECE_BINS):
    """Trả về (ECE, danh sách bin) với conf = max prob, đúng = argmax==y."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    N = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # bin cuối bao gồm cận phải (conf == 1.0)
        m = (conf > lo) & (conf <= hi) if hi < 1.0 else (conf > lo) & (conf <= hi + 1e-9)
        cnt = int(m.sum())
        if cnt == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "count": 0,
                         "acc": None, "conf": None})
            continue
        acc_b = float(correct[m].mean())
        conf_b = float(conf[m].mean())
        ece += (cnt / N) * abs(acc_b - conf_b)
        bins.append({"lo": float(lo), "hi": float(hi), "count": cnt,
                     "acc": acc_b, "conf": conf_b})
    return float(ece), bins


def load_oof():
    d = np.load(C.RESULT_DIR / "oof_predictions.npz", allow_pickle=True)
    y = d["y_true"].astype(int)
    probas = {name: d[f"{name}__proba"]
              for name in MODEL_ORDER if f"{name}__proba" in d.files}
    return y, probas


def plot_reliability_grid(order, results, out):
    n = len(order)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, order):
        bins = results[name]["bins"]
        ece = results[name]["ece"]
        centers = [(b["lo"] + b["hi"]) / 2 for b in bins]
        accs = [b["acc"] if b["acc"] is not None else np.nan for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)  # đường hiệu chỉnh hoàn hảo
        ax.bar(centers, accs, width=1.0 / len(bins) * 0.9, color="#4C72B0",
               alpha=0.75, edgecolor="white")
        ax.plot(centers, accs, "o-", color="#C44E52", markersize=3, linewidth=1)
        ax.set_title(f"{name}\nECE={ece*100:.1f}%", fontsize=9)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Độ tin cậy", fontsize=8); ax.set_ylabel("Độ chính xác", fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Reliability diagram (OOF) — dưới đường chéo = quá tự tin (overconfident)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name}")


def plot_ece_bar(order, results, out):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    eces = [results[m]["ece"] * 100 for m in order]
    x = np.arange(len(order))
    bars = ax.bar(x, eces, color="#DD8452", width=0.6)
    for b, e in zip(bars, eces):
        ax.text(b.get_x() + b.get_width() / 2, e + 0.1, f"{e:.1f}", ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([m.replace("_", "\n") for m in order], fontsize=8)
    ax.set_ylabel("ECE (%) — càng thấp càng tốt")
    ax.set_title(f"Expected Calibration Error ({C.ECE_BINS} bin, OOF)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name}")


def main():
    _force_utf8_console()
    oof_path = C.RESULT_DIR / "oof_predictions.npz"
    if not oof_path.exists():
        raise SystemExit("Chưa có results/oof_predictions.npz — chạy `python -m src.train_eval` trước.")
    y, probas = load_oof()
    order = [m for m in MODEL_ORDER if m in probas]

    results = {}
    print("=" * 50)
    print(f"CALIBRATION (ECE, {C.ECE_BINS} bin, OOF)")
    print("-" * 50)
    for name in order:
        ece, bins = ece_and_bins(probas[name], y)
        results[name] = {"ece": ece, "bins": bins}
        print(f"{name:<18} ECE = {ece*100:5.2f}%")
    print("=" * 50)

    out_json = C.RESULT_DIR / "calibration.json"
    out_json.write_text(json.dumps(
        {"ece_bins": C.ECE_BINS,
         "ece": {m: round(results[m]["ece"] * 100, 2) for m in order},
         "detail": {m: results[m]["bins"] for m in order}},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] lưu -> {out_json.name}")

    plot_reliability_grid(order, results, C.RESULT_DIR / "fig_calibration.png")
    plot_ece_bar(order, results, C.RESULT_DIR / "fig_ece.png")


if __name__ == "__main__":
    main()
