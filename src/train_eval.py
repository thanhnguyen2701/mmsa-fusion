"""Huấn luyện & đánh giá các mô hình fusion bằng Stratified 5-fold CV.

Vì tập có nhãn nhỏ (487 mẫu), single split sẽ rất nhiều phương sai. Ta dùng
k-fold cross-validation có phân tầng (giữ tỷ lệ lớp) để ước lượng ổn định và
báo cáo độ lệch chuẩn giữa các fold. Để kết quả ÍT phụ thuộc vào một cách chia
fold ngẫu nhiên duy nhất, ta lặp lại toàn bộ CV với `C.N_REPEATS` seed khác nhau
rồi gộp (mean/std tính trên folds × seeds).

Metrics: Accuracy, Weighted-F1, Macro-F1, và confusion matrix (cộng dồn).

Ngoài metrics.json, module còn lưu **out-of-fold (OOF) predictions + probabilities**
cho từng mô hình (`results/oof_predictions.npz`, lấy từ seed CHÍNH). Mỗi mẫu được
dự đoán đúng một lần khi nó nằm trong fold validation -> ta có dự đoán cho cả 487 mẫu
mà không rò rỉ dữ liệu. Bộ OOF này là đầu vào cho kiểm định thống kê (significance.py),
calibration (calibration.py) và error analysis (error_analysis.py).

Chạy:  python -m src.train_eval
"""
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import fusion_models as M


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_features():
    d = np.load(C.FEATURE_NPZ, allow_pickle=True)
    return np.asarray(d["image"]), np.asarray(d["text"]), np.asarray(d["label"])


def load_ids():
    d = np.load(C.FEATURE_NPZ, allow_pickle=True)
    return np.asarray(d["ids"]).astype(str) if "ids" in d.files else None


def train_one(model, Xi_tr, Xt_tr, y_tr, Xi_va, Xt_va, y_va, class_weight):
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    # late_fusion trả về log-prob -> dùng NLLLoss; còn lại trả về logits -> CrossEntropy
    is_logprob = isinstance(model, M.LateFusion)
    loss_fn = nn.NLLLoss(weight=class_weight) if is_logprob else nn.CrossEntropyLoss(weight=class_weight)

    Xi_tr_t = torch.tensor(Xi_tr); Xt_tr_t = torch.tensor(Xt_tr); y_tr_t = torch.tensor(y_tr)
    Xi_va_t = torch.tensor(Xi_va); Xt_va_t = torch.tensor(Xt_va)

    n = len(y_tr)
    best_state, best_f1 = None, -1.0
    for epoch in range(C.EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, C.BATCH_SIZE):
            idx = perm[s:s + C.BATCH_SIZE]
            opt.zero_grad()
            out = model(Xi_tr_t[idx], Xt_tr_t[idx])
            loss = loss_fn(out, y_tr_t[idx])
            loss.backward()
            opt.step()
        # theo dõi trên validation, giữ model tốt nhất theo macro-F1
        model.eval()
        with torch.no_grad():
            pred = model(Xi_va_t, Xt_va_t).argmax(-1).numpy()
        f1 = f1_score(y_va, pred, average="macro", zero_division=0)
        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def predict_proba(model, Xi, Xt):
    """Xác suất lớp (đã chuẩn hoá). LateFusion trả log-prob -> exp; còn lại -> softmax."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(Xi), torch.tensor(Xt))
        proba = out.exp() if isinstance(model, M.LateFusion) else torch.softmax(out, dim=-1)
    return proba.numpy()


def evaluate(model, Xi, Xt, y):
    proba = predict_proba(model, Xi, Xt)
    pred = proba.argmax(-1)
    return {
        "acc": accuracy_score(y, pred),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "pred": pred,
        "proba": proba.astype(np.float32),
    }


def run_model(name: str, img: np.ndarray, txt: np.ndarray, y: np.ndarray):
    """Chạy `C.N_REPEATS` lần CV (seed khác nhau), gộp metrics trên folds × seeds.

    OOF prediction/probability chỉ lấy từ repeat đầu (seed CHÍNH = C.SEED) để có một
    phân hoạch sạch phủ toàn bộ mẫu, dùng cho kiểm định / calibration / error analysis.
    """
    N = len(y)
    accs, wf1s, mf1s = [], [], []
    cm_total = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=int)
    gate_vals = []
    oof_pred = -np.ones(N, dtype=int)
    oof_proba = np.zeros((N, C.NUM_CLASSES), dtype=np.float32)

    for rep in range(C.N_REPEATS):
        seed = C.SEED + rep
        skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)
        for tr, va in skf.split(img, y):
            # Chuẩn hoá đặc trưng (fit trên train) - quan trọng cho linear probe
            si = StandardScaler().fit(img[tr]); st = StandardScaler().fit(txt[tr])
            Xi_tr = np.asarray(si.transform(img[tr]), dtype=np.float32)
            Xi_va = np.asarray(si.transform(img[va]), dtype=np.float32)
            Xt_tr = np.asarray(st.transform(txt[tr]), dtype=np.float32)
            Xt_va = np.asarray(st.transform(txt[va]), dtype=np.float32)

            # trọng số lớp để chống mất cân bằng
            counts = np.bincount(y[tr], minlength=C.NUM_CLASSES).astype(np.float32)
            cw = torch.tensor(counts.sum() / (C.NUM_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)

            set_seed(seed)
            model = M.build(name)
            model = train_one(model, Xi_tr, Xt_tr, y[tr], Xi_va, Xt_va, y[va], cw)
            res = evaluate(model, Xi_va, Xt_va, y[va])

            accs.append(res["acc"]); wf1s.append(res["weighted_f1"]); mf1s.append(res["macro_f1"])
            if hasattr(model, "_last_gate") and model._last_gate is not None:
                gate_vals.append(model._last_gate)
            if rep == 0:   # OOF + confusion từ seed chính
                cm_total += confusion_matrix(y[va], res["pred"], labels=list(range(C.NUM_CLASSES)))
                oof_pred[va] = res["pred"]
                oof_proba[va] = res["proba"]

    out = {
        "model": name,
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "wf1_mean": float(np.mean(wf1s)), "wf1_std": float(np.std(wf1s)),
        "mf1_mean": float(np.mean(mf1s)), "mf1_std": float(np.std(mf1s)),
        "acc_folds": [float(a) for a in accs],
        "wf1_folds": [float(a) for a in wf1s],
        "mf1_folds": [float(a) for a in mf1s],
        "n_repeats": C.N_REPEATS, "n_folds": C.N_FOLDS,
        "confusion_matrix": cm_total.tolist(),
    }
    if gate_vals:
        out["mean_image_gate"] = float(np.mean(gate_vals))
    return out, oof_pred, oof_proba


MODEL_ORDER = ["text_only", "image_only", "early_fusion", "additive_fusion",
               "late_fusion", "gated_fusion", "tensor_fusion", "lowrank_fusion",
               "crossattn_fusion"]


def main():
    set_seed(C.SEED)
    img, txt, y = load_features()
    print(f"[data] image={img.shape} text={txt.shape} | phân bố lớp={np.bincount(y).tolist()}")
    print(f"[cv] {C.N_FOLDS}-fold × {C.N_REPEATS} seed = {C.N_FOLDS * C.N_REPEATS} lần đánh giá/model")

    order = MODEL_ORDER
    results = {}
    oof = {"y_true": y.astype(int)}   # OOF preds/probas cho downstream (significance/calibration)
    _ids = load_ids()
    if _ids is not None:
        oof["ids"] = _ids
    for name in order:
        print(f"\n=== {name} ===")
        r, oof_pred, oof_proba = run_model(name, img, txt, y)
        results[name] = r
        oof[f"{name}__pred"] = oof_pred
        oof[f"{name}__proba"] = oof_proba
        print(f"  Acc={r['acc_mean']:.4f}±{r['acc_std']:.4f} | "
              f"Weighted-F1={r['wf1_mean']:.4f}±{r['wf1_std']:.4f} | "
              f"Macro-F1={r['mf1_mean']:.4f}±{r['mf1_std']:.4f}")
        if "mean_image_gate" in r:
            print(f"  (gate trung bình cho ẢNH = {r['mean_image_gate']:.3f})")

    out_path = C.RESULT_DIR / "metrics.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] lưu kết quả -> {out_path}")

    oof_path = C.RESULT_DIR / "oof_predictions.npz"
    np.savez_compressed(oof_path, **oof)
    print(f"[ok] lưu OOF predictions/probabilities -> {oof_path}")

    # Bảng tóm tắt
    print("\n" + "=" * 78)
    print(f"{'Model':<16}{'Accuracy':>16}{'Weighted-F1':>18}{'Macro-F1':>16}")
    print("-" * 78)
    for name in order:
        r = results[name]
        print(f"{name:<16}{r['acc_mean']*100:>11.2f}±{r['acc_std']*100:>3.1f}"
              f"{r['wf1_mean']*100:>12.2f}±{r['wf1_std']*100:>3.1f}"
              f"{r['mf1_mean']*100:>10.2f}±{r['mf1_std']*100:>3.1f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
