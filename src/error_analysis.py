"""Error analysis định tính — vì sao lớp Positive (56 mẫu) hay bị nhầm?

Confusion matrix cho biết *bao nhiêu* mẫu bị nhầm, nhưng không cho biết *vì sao*. Module
này lấy các mẫu **Positive bị dự đoán sai** (true = Positive, pred ≠ Positive) từ dự đoán
OOF của mô hình tốt nhất, rồi ghép ảnh + caption thật để xem định tính: ảnh trung tính,
tweet mỉa mai/đa nghĩa, emoji... — đúng tinh thần "hiểu lỗi" thay vì chỉ báo cáo con số.

Xuất:
  - `results/fig_error_positive.png` — montage ảnh + caption + nhãn thực/dự đoán.
  - `results/error_analysis.md` — bảng liệt kê để dán vào báo cáo.

Đọc OOF (`results/oof_predictions.npz`) + `data/manifest.csv`.
Chạy:  python -m src.error_analysis
"""
import json
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from . import config as C
from .logging_utils import _force_utf8_console
from .train_eval import MODEL_ORDER

MAX_SHOW = 12          # số mẫu lỗi tối đa đưa lên montage
POSITIVE = C.LABELS.index("Positive")


def pick_best_model(preds):
    """Mô hình macro-F1 tốt nhất theo metrics.json (khớp với confusion matrix figure)."""
    mpath = C.RESULT_DIR / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        cand = [k for k in m if k in preds]
        if cand:
            return max(cand, key=lambda k: m[k]["mf1_mean"])
    return next(iter(preds))


def load():
    d = np.load(C.RESULT_DIR / "oof_predictions.npz", allow_pickle=True)
    ids = d["ids"] if "ids" in d.files else None
    y = d["y_true"].astype(int)
    preds = {name: d[f"{name}__pred"].astype(int)
             for name in MODEL_ORDER if f"{name}__pred" in d.files}
    # ids của mẫu (cùng thứ tự với features) — lấy từ feature npz nếu OOF không lưu
    if ids is None:
        f = np.load(C.FEATURE_NPZ, allow_pickle=True)
        ids = f["ids"]
    man = pd.read_csv(C.MANIFEST_CSV, dtype={"id": str})
    man_by_id = {str(r.id): r for r in man.itertuples()}
    return ids.astype(str), y, preds, man_by_id


def main():
    _force_utf8_console()
    if not (C.RESULT_DIR / "oof_predictions.npz").exists():
        raise SystemExit("Chưa có results/oof_predictions.npz — chạy `python -m src.train_eval` trước.")
    ids, y, preds, man_by_id = load()
    model = pick_best_model(preds)
    pred = preds[model]

    # các mẫu Positive bị nhầm
    mis = np.where((y == POSITIVE) & (pred != POSITIVE))[0]
    n_pos = int((y == POSITIVE).sum())
    print(f"[error] mô hình={model} | Positive bị nhầm: {len(mis)}/{n_pos} "
          f"({100*len(mis)/max(n_pos,1):.0f}%)")

    rows = []
    for i in mis:
        r = man_by_id.get(ids[i])
        rows.append({
            "id": ids[i],
            "text": (r.text if r is not None else ""),
            "image": (r.image if r is not None else ""),
            "true": C.LABELS[y[i]],
            "pred": C.LABELS[pred[i]],
        })

    # ----- markdown -----
    md = [f"# Error analysis — lớp Positive (mô hình: `{model}`)\n",
          f"Positive bị nhầm: **{len(mis)}/{n_pos}** mẫu. Bảng dưới liệt kê (OOF).\n",
          "| id | dự đoán | caption |", "|---|---|---|"]
    for r in rows:
        cap = (r["text"] or "").replace("|", "\\|").replace("\n", " ")[:120]
        md.append(f"| {r['id']} | {r['pred']} | {cap} |")
    out_md = C.RESULT_DIR / "error_analysis.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[ok] {out_md.name}")

    # ----- montage ảnh -----
    show = rows[:MAX_SHOW]
    if show:
        cols = 4
        nrows = (len(show) + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(4 * cols, 4.2 * nrows))
        axes = np.atleast_1d(axes).ravel()
        for ax, r in zip(axes, show):
            try:
                img = Image.open(C.ROOT / r["image"]).convert("RGB")
                ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, "(không mở được ảnh)", ha="center", va="center")
            ax.set_xticks([]); ax.set_yticks([])
            cap = textwrap.fill(r["text"] or "(không có text)", width=38)[:160]
            ax.set_title(f"id={r['id']} | thực: {r['true']} → dự đoán: {r['pred']}",
                         fontsize=8, color="#C44E52")
            ax.set_xlabel(cap, fontsize=7)
        for ax in axes[len(show):]:
            ax.axis("off")
        fig.suptitle(f"Mẫu Positive bị nhầm (mô hình {model}, OOF) — "
                     "thường do ảnh trung tính / tweet mỉa mai, đa nghĩa", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out_fig = C.RESULT_DIR / "fig_error_positive.png"
        fig.savefig(out_fig, dpi=120); plt.close(fig)
        print(f"[ok] {out_fig.name}")


if __name__ == "__main__":
    main()
