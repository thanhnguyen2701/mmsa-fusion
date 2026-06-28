"""Kiểm định thống kê cho so sánh các mô hình fusion (bootstrap, numpy thuần).

Báo cáo trước đây kết luận "mô hình A tốt hơn B" chỉ dựa trên chênh lệch trung bình,
trong khi độ lệch chuẩn giữa các fold (~4-8 điểm) rất lớn so với chênh lệch. Module này
trả lời câu hỏi: **chênh lệch đó có ý nghĩa thống kê không?**

Cách làm — **paired bootstrap trên tập out-of-fold (OOF)**:
  - `train_eval.py` đã lưu, cho từng mô hình, dự đoán OOF cho cả 487 mẫu (mỗi mẫu được
    dự đoán đúng một lần, khi nó ở fold validation -> không rò rỉ dữ liệu).
  - Vì mọi mô hình dự đoán trên CÙNG 487 mẫu, ta resample *cùng một bộ chỉ số mẫu* cho
    cả hai mô hình (paired). Với mỗi resample (có hoàn lại), tính hiệu metric(A) − metric(B).
  - Lặp `C.N_BOOTSTRAP` lần -> phân phối hiệu -> khoảng tin cậy 95% (percentile) và
    p-value hai phía = 2·min(P(hiệu ≤ 0), P(hiệu ≥ 0)).
  - Nếu CI không chứa 0 (tương đương p < 0.05) -> chênh lệch CÓ ý nghĩa.

Cũng tính CI bootstrap cho macro-F1 / accuracy của từng mô hình (để vẽ thanh sai số).

Đọc `results/oof_predictions.npz` (chạy `python -m src.train_eval` trước).
Chạy:  python -m src.significance
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

from . import config as C
from .logging_utils import _force_utf8_console
from .train_eval import MODEL_ORDER

LABELS_RANGE = list(range(C.NUM_CLASSES))


def _metric(y, pred, kind):
    """Điểm metric trên tập gốc (dùng sklearn cho khớp chính xác với metrics.json)."""
    if kind == "macro_f1":
        return float(f1_score(y, pred, average="macro", labels=LABELS_RANGE, zero_division=0))
    return float(accuracy_score(y, pred))


def _boot_metric(y, pred, boot_idx, kind):
    """Metric trên TỪNG mẫu bootstrap, VECTOR HOÁ (không vòng lặp Python).

    Mỗi hàng `boot_idx` là một resample; ta gather chỉ thị nhị phân theo chỉ số rồi cộng
    -> đếm TP/FP/FN (macro-F1) hoặc số đúng (accuracy) cho cả `n_boot` resample cùng lúc.
    Trả về mảng (n_boot,). Nhanh hơn gọi sklearn mỗi resample hàng nghìn lần.
    """
    if kind == "accuracy":
        correct = (pred == y).astype(np.float64)
        return correct[boot_idx].mean(axis=1)
    # macro_f1
    n_boot = boot_idx.shape[0]
    f1_sum = np.zeros(n_boot, dtype=np.float64)
    for c in range(C.NUM_CLASSES):
        yc = (y == c)
        pc = (pred == c)
        tp = (yc & pc).astype(np.float64)[boot_idx].sum(axis=1)
        fp = (~yc & pc).astype(np.float64)[boot_idx].sum(axis=1)
        fn = (yc & ~pc).astype(np.float64)[boot_idx].sum(axis=1)
        denom = 2 * tp + fp + fn
        f1_sum += np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return f1_sum / C.NUM_CLASSES


def load_oof():
    d = np.load(C.RESULT_DIR / "oof_predictions.npz", allow_pickle=True)
    y = d["y_true"].astype(int)
    preds = {name: d[f"{name}__pred"].astype(int)
             for name in MODEL_ORDER if f"{name}__pred" in d.files}
    return y, preds


def bootstrap_indices(n, n_boot, rng):
    """Ma trận (n_boot, n) chỉ số resample có hoàn lại — dùng CHUNG cho mọi mô hình (paired)."""
    return rng.integers(0, n, size=(n_boot, n))


def model_ci(y, pred, boot_idx, kind):
    """CI bootstrap cho metric của một mô hình."""
    vals = _boot_metric(y, pred, boot_idx, kind)
    lo, hi = np.percentile(vals, [100 * C.CI_ALPHA / 2, 100 * (1 - C.CI_ALPHA / 2)])
    return _metric(y, pred, kind), float(lo), float(hi)


def paired_test(y, pred_a, pred_b, boot_idx, kind):
    """Paired bootstrap cho hiệu metric(A) − metric(B) (cùng bộ resample -> paired)."""
    diffs = _boot_metric(y, pred_a, boot_idx, kind) - _boot_metric(y, pred_b, boot_idx, kind)
    obs = _metric(y, pred_a, kind) - _metric(y, pred_b, kind)
    lo, hi = np.percentile(diffs, [100 * C.CI_ALPHA / 2, 100 * (1 - C.CI_ALPHA / 2)])
    # p-value hai phía: tỷ lệ mẫu bootstrap nằm về phía 0 ngược dấu observed
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    p = float(min(1.0, p))
    return {"diff": float(obs), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": p, "significant": bool(lo > 0 or hi < 0)}


def plot_ci(order, cis, kind, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(order))
    means = [cis[m][0] * 100 for m in order]
    los = [(cis[m][0] - cis[m][1]) * 100 for m in order]
    his = [(cis[m][2] - cis[m][0]) * 100 for m in order]
    ax.errorbar(means, y, xerr=[los, his], fmt="o", color="#4C72B0",
                ecolor="#C44E52", capsize=4, markersize=6)
    for yi, m in zip(y, order):
        ax.text(cis[m][2] * 100 + 0.4, yi, f"{cis[m][0]*100:.1f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel(f"{kind} (%) — OOF, CI 95% bootstrap")
    ax.set_title(f"{kind}: ước lượng điểm + khoảng tin cậy 95% (bootstrap {C.N_BOOTSTRAP}×)\n"
                 "CI chồng lấn ⇒ chênh lệch KHÔNG chắc có ý nghĩa")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name}")


def plot_pvalue_matrix(order, pmat, out):
    n = len(order)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2, 1.1 * n + 1))
    M = np.array(pmat, dtype=float)
    im = ax.imshow(np.clip(M, 0, 0.2), cmap="RdYlGn_r", vmin=0, vmax=0.2)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(order, fontsize=8)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=8, color="gray")
            else:
                p = M[i, j]
                star = "*" if p < 0.05 else ""
                ax.text(j, i, f"{p:.2f}{star}", ha="center", va="center", fontsize=7,
                        color="black")
    ax.set_title("p-value (paired bootstrap) cho hiệu macro-F1 hàng − cột\n"
                 "* = p<0.05 (khác biệt có ý nghĩa). Xanh = p nhỏ.")
    fig.colorbar(im, fraction=0.046, label="p-value (cắt ở 0.2)")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    print(f"[ok] {out.name}")


def main():
    _force_utf8_console()
    oof_path = C.RESULT_DIR / "oof_predictions.npz"
    if not oof_path.exists():
        raise SystemExit("Chưa có results/oof_predictions.npz — chạy `python -m src.train_eval` trước.")
    y, preds = load_oof()
    order = [m for m in MODEL_ORDER if m in preds]
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    boot_idx = bootstrap_indices(len(y), C.N_BOOTSTRAP, rng)

    summary = {"n_samples": int(len(y)), "n_bootstrap": C.N_BOOTSTRAP, "ci": "95%"}

    # ----- CI cho từng mô hình -----
    for kind in ("macro_f1", "accuracy"):
        cis = {m: model_ci(y, preds[m], boot_idx, kind) for m in order}
        summary[f"{kind}_ci"] = {m: {"point": round(cis[m][0] * 100, 2),
                                     "ci_low": round(cis[m][1] * 100, 2),
                                     "ci_high": round(cis[m][2] * 100, 2)} for m in order}
        plot_ci(order, cis, kind, C.RESULT_DIR / f"fig_significance_ci_{kind}.png")

    # ----- Paired test mọi cặp (macro-F1) -----
    print("\n" + "=" * 74)
    print("PAIRED BOOTSTRAP — hiệu macro-F1 (mô hình A − B) trên OOF")
    print("-" * 74)
    pmat = [[1.0 if i == j else None for j in range(len(order))] for i in range(len(order))]
    pairs = {}
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i == j:
                continue
            r = paired_test(y, preds[a], preds[b], boot_idx, "macro_f1")
            pmat[i][j] = r["p_value"]
            if i < j:
                tag = "  ✓ có ý nghĩa" if r["significant"] else ""
                print(f"{a:>16} vs {b:<16} Δ={r['diff']*100:+6.2f}  "
                      f"CI95=[{r['ci_low']*100:+6.2f},{r['ci_high']*100:+6.2f}]  "
                      f"p={r['p_value']:.3f}{tag}")
                pairs[f"{a}__vs__{b}"] = {k: (round(v * 100, 2) if k in ("diff", "ci_low", "ci_high")
                                              else v) for k, v in r.items()}
    print("=" * 74)
    summary["pairwise_macro_f1"] = pairs

    plot_pvalue_matrix(order, pmat, C.RESULT_DIR / "fig_significance_matrix.png")

    out_json = C.RESULT_DIR / "significance.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] lưu -> {out_json.name}")

    # Cảnh báo trực quan: có cặp nào trong top thực sự khác nhau không?
    n_sig = sum(1 for v in pairs.values() if v["significant"])
    print(f"\n[kết luận] {n_sig}/{len(pairs)} cặp mô hình có khác biệt macro-F1 CÓ ý nghĩa (p<0.05).")


if __name__ == "__main__":
    main()
