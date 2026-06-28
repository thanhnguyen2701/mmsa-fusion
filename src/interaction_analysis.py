"""Định lượng tương tác phi cộng tính (non-additive interaction / synergy).

Liên hệ slide Lecture 3.1 - "Measuring Non-Additive Interactions" (slide 59-62) và
"Taxonomy of Interaction Responses" (slide 14-16). Ý tưởng đo lường:

    synergy(model) ≈ Perf(mô hình CÓ tương tác chéo) − Perf(mô hình additive thuần)

- "additive thuần" = `additive_fusion` (z = f_img + f_txt ở mức logits): theo định
  nghĩa KHÔNG có số hạng tương tác chéo giữa hai modality.
- Mô hình có tương tác chéo: early / gated / tensor / lowrank (concat-MLP hoặc
  multiplicative đều cho phép cross-term).

Ta cũng tách hai mức "lợi ích":
  * multimodal_gain = Perf(additive) − Perf(unimodal tốt nhất)
        -> phần lợi ích cộng tính (redundancy + uniqueness gộp lại) khi thêm modality 2.
  * synergy_gain    = Perf(mô hình) − Perf(additive)
        -> phần CHỈ có được nhờ tương tác phi cộng tính (emergence / enhancement).

Đọc `results/metrics.json` (điểm) + `results/oof_predictions.npz` (để tính khoảng tin cậy
bootstrap cho synergy). Chạy `python -m src.train_eval` trước.

QUAN TRỌNG: synergy ở đây nhỏ (~±1-3 điểm) so với độ lệch chuẩn giữa fold (~6-8 điểm).
Vì vậy ta KHÔNG chỉ báo điểm mà còn tính **khoảng tin cậy 95% bằng paired bootstrap**
(trên OOF). Nếu CI chứa 0 thì synergy KHÔNG khác 0 có ý nghĩa — và đó chính là kết luận
trung thực kiểu Quantification: "không phát hiện synergy", chứ không thổi phồng dấu của
một con số nằm trong nhiễu.

Chạy:  python -m src.interaction_analysis
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .logging_utils import _force_utf8_console

# Mô hình additive thuần (mốc tham chiếu) và các mô hình có tương tác chéo.
ADDITIVE_REF = "additive_fusion"
UNIMODAL = ["image_only", "text_only"]
INTERACTION_MODELS = ["early_fusion", "gated_fusion", "tensor_fusion",
                      "lowrank_fusion", "crossattn_fusion"]
METRIC = "mf1"   # dùng macro-F1 (công bằng giữa các lớp mất cân bằng)


def _load_oof():
    """Trả về (y, {model: pred}) nếu có OOF, ngược lại None."""
    p = C.RESULT_DIR / "oof_predictions.npz"
    if not p.exists():
        return None
    from .train_eval import MODEL_ORDER
    d = np.load(p, allow_pickle=True)
    y = d["y_true"].astype(int)
    preds = {n: d[f"{n}__pred"].astype(int) for n in MODEL_ORDER if f"{n}__pred" in d.files}
    return y, preds


def _synergy_ci(y, pred_model, pred_add):
    """Paired bootstrap CI (95%) cho hiệu macro-F1(model) − macro-F1(additive), đơn vị điểm %."""
    from .significance import paired_test, bootstrap_indices
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    boot = bootstrap_indices(len(y), C.N_BOOTSTRAP, rng)
    r = paired_test(y, pred_model, pred_add, boot, "macro_f1")
    return r["ci_low"] * 100, r["ci_high"] * 100, r["p_value"], r["significant"]


def main():
    _force_utf8_console()
    path = C.RESULT_DIR / "metrics.json"
    if not path.exists():
        raise SystemExit("Chưa có results/metrics.json — chạy `python -m src.train_eval` trước.")
    m = json.loads(path.read_text(encoding="utf-8"))

    def perf(name):
        return m[name][f"{METRIC}_mean"] * 100

    if ADDITIVE_REF not in m:
        raise SystemExit(f"Thiếu '{ADDITIVE_REF}' trong metrics.json — chạy lại train_eval "
                         "(đã thêm additive_fusion vào danh sách model).")

    best_uni_name = max((u for u in UNIMODAL if u in m), key=perf)
    uni = perf(best_uni_name)
    add = perf(ADDITIVE_REF)
    multimodal_gain = add - uni

    oof = _load_oof()   # (y, preds) hoặc None

    rows = []
    for name in INTERACTION_MODELS:
        if name not in m:
            continue
        p = perf(name)
        row = {
            "model": name,
            "macro_f1": round(p, 2),
            "synergy_gain_vs_additive": round(p - add, 2),  # >0: tương tác chéo có ích
        }
        if oof is not None and name in oof[1] and ADDITIVE_REF in oof[1]:
            lo, hi, pv, sig = _synergy_ci(oof[0], oof[1][name], oof[1][ADDITIVE_REF])
            row["synergy_ci95"] = [round(lo, 2), round(hi, 2)]
            row["p_value"] = round(pv, 3)
            row["significant"] = sig
        rows.append(row)

    summary = {
        "metric": "macro_f1 (%)",
        "best_unimodal": {"model": best_uni_name, "macro_f1": round(uni, 2)},
        "additive_reference": {"model": ADDITIVE_REF, "macro_f1": round(add, 2)},
        "multimodal_gain_additive_over_unimodal": round(multimodal_gain, 2),
        "note": "synergy kèm CI95 paired-bootstrap; significant=False nghĩa là CI chứa 0 "
                "(không phát hiện synergy khác 0 có ý nghĩa).",
        "interaction_models": rows,
    }
    out_json = C.RESULT_DIR / "interaction.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # ----- In bảng -----
    print("=" * 84)
    print("ĐO TƯƠNG TÁC PHI CỘNG TÍNH (Non-Additive Interaction / Synergy)")
    print("Metric: macro-F1 (%)  |  mốc additive =", ADDITIVE_REF)
    print("-" * 84)
    print(f"Unimodal tốt nhất ({best_uni_name:<11}) : {uni:6.2f}")
    print(f"Additive thuần   ({ADDITIVE_REF:<11}) : {add:6.2f}"
          f"   (multimodal gain cộng tính = {multimodal_gain:+.2f})")
    print("-" * 84)
    has_ci = any("synergy_ci95" in r for r in rows)
    header = f"{'Mô hình (có cross-term)':<22}{'macro-F1':>10}{'synergy':>10}"
    if has_ci:
        header += f"{'CI95 synergy':>20}{'p':>8}{'có ý nghĩa?':>13}"
    print(header)
    for r in rows:
        line = f"{r['model']:<22}{r['macro_f1']:>10.2f}{r['synergy_gain_vs_additive']:>+10.2f}"
        if "synergy_ci95" in r:
            lo, hi = r["synergy_ci95"]
            line += f"   [{lo:+6.2f},{hi:+6.2f}]{r['p_value']:>8.3f}"
            line += f"{'CÓ' if r['significant'] else 'không':>13}"
        print(line)
    print("=" * 84)
    if has_ci:
        n_sig = sum(1 for r in rows if r.get("significant"))
        print(f"[kết luận] {n_sig}/{len(rows)} mô hình có synergy KHÁC 0 có ý nghĩa (CI không chứa 0).")
        if n_sig == 0:
            print("           → trên MVSA-Single, tương tác ảnh–text chủ yếu CỘNG TÍNH/dư thừa.")
    print(f"[ok] lưu -> {out_json.name}")

    # ----- Biểu đồ (kèm error bar CI nếu có) -----
    fig, ax = plt.subplots(figsize=(9.5, 5))
    names = [r["model"] for r in rows]
    syn = [r["synergy_gain_vs_additive"] for r in rows]
    colors = ["#55A868" if s >= 0 else "#C44E52" for s in syn]
    x = np.arange(len(names))
    if has_ci:
        lo = np.array([r["synergy_ci95"][0] for r in rows])
        hi = np.array([r["synergy_ci95"][1] for r in rows])
        yerr = np.vstack([np.array(syn) - lo, hi - np.array(syn)])
        bars = ax.bar(x, syn, color=colors, width=0.55, yerr=yerr, capsize=4,
                      error_kw={"ecolor": "#333333", "elinewidth": 1})
    else:
        bars = ax.bar(x, syn, color=colors, width=0.55)
    for b, r in zip(bars, rows):
        s = r["synergy_gain_vs_additive"]
        txt = f"{s:+.2f}"
        if "significant" in r and not r["significant"]:
            txt += " (ns)"   # not significant
        top = (r["synergy_ci95"][1] if has_ci else s)
        ax.text(b.get_x() + b.get_width() / 2, top + 0.15, txt,
                ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=9)
    ax.set_ylabel("Synergy gain so với additive (điểm macro-F1)")
    title = "Tương tác PHI CỘNG TÍNH bắt được\n(>0: cross-term có ích; <0: thừa tham số → overfit)"
    if has_ci:
        title += "  |  thanh = CI95 bootstrap; 'ns' = CI chứa 0"
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_fig = C.RESULT_DIR / "fig_interaction.png"
    fig.savefig(out_fig, dpi=130)
    plt.close(fig)
    print(f"[ok] {out_fig.name}")


if __name__ == "__main__":
    main()
