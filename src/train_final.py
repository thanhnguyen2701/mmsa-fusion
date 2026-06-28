"""Huấn luyện mô hình fusion tốt nhất trên TOÀN BỘ 487 mẫu và lưu lại cho demo.

Khác với train_eval (đánh giá bằng CV), file này tạo một artifact dùng để
suy luận thực tế trong app Gradio: gồm state_dict của fusion head + 2 scaler
(image/text) + tên mô hình.

Chạy:  python -m src.train_final  [ten_mo_hinh]   (mặc định: gated_fusion)
"""
import sys
import pickle
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import fusion_models as M
from . import train_eval as TE


def main(name="gated_fusion"):
    d = np.load(C.FEATURE_NPZ, allow_pickle=True)
    img, txt, y = np.asarray(d["image"]), np.asarray(d["text"]), np.asarray(d["label"])

    si = StandardScaler().fit(img)
    st = StandardScaler().fit(txt)
    Xi = np.asarray(si.transform(img), dtype=np.float32)
    Xt = np.asarray(st.transform(txt), dtype=np.float32)

    counts = np.bincount(y, minlength=C.NUM_CLASSES).astype(np.float32)
    cw = torch.tensor(counts.sum() / (C.NUM_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)

    TE.set_seed(C.SEED)
    model = M.build(name)
    # dùng chính train data làm validation (chỉ để chọn epoch tốt) - đây là model cuối
    model = TE.train_one(model, Xi, Xt, y, Xi, Xt, y, cw)

    artifact = C.RESULT_DIR / "demo_model.pt"
    torch.save({"name": name, "state_dict": model.state_dict()}, artifact)
    with open(C.RESULT_DIR / "scalers.pkl", "wb") as f:
        pickle.dump({"image": si, "text": st}, f)
    print(f"[ok] lưu mô hình demo ({name}) -> {artifact.name} + scalers.pkl")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gated_fusion")
