"""Tải TỰ ĐỘNG model finetune từ Kaggle về thư mục results/ (dùng Kaggle API).

Thay cho việc vào tab Output bấm download thủ công. Dùng `kaggle kernels output`
để kéo toàn bộ output của notebook (gồm file .pt) về máy.

CHUẨN BỊ MỘT LẦN:
  1. pip install kaggle
  2. Vào kaggle.com -> Account -> "Create New API Token" -> tải kaggle.json
  3. Đặt kaggle.json vào:  Windows: %USERPROFILE%\\.kaggle\\kaggle.json
                           Linux/Mac: ~/.kaggle/kaggle.json

CÁCH CHẠY:
  # slug = <username>/<kernel-slug> (thấy trên URL notebook Kaggle)
  python -m src.fetch_kaggle_model <username>/train-finetune-kaggle
  python -m src.fetch_kaggle_model <username>/train-finetune-binary-kaggle

Sau khi tải xong, chạy demo:
  python -m src.app_finetuned                         # bản 3 lớp
  MMSA_FT_CKPT=results/mmsa_clip_binary.pt python -m src.app_finetuned   # bản nhị phân
"""
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from . import config as C


def _check_kaggle_cli() -> None:
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "Chưa có CLI 'kaggle'. Cài: pip install kaggle\n"
            "Rồi đặt API token kaggle.json (xem hướng dẫn đầu file)."
        )


def fetch(kernel: str, dest: Path = C.RESULT_DIR) -> list[Path]:
    """Kéo output của một kernel Kaggle về `dest`, trả về danh sách file .pt tải được."""
    _check_kaggle_cli()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[kaggle] tải output của '{kernel}' -> {dest} ...")
    before = {p.name for p in dest.glob("*.pt")}
    try:
        subprocess.run(["kaggle", "kernels", "output", kernel, "-p", str(dest)], check=True)
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"Kaggle CLI lỗi (mã {e.returncode}). Kiểm tra: slug đúng chưa, "
            "notebook đã chạy xong & lưu version chưa, kaggle.json hợp lệ chưa."
        )
    pts = sorted(dest.glob("*.pt"))
    new = [p for p in pts if p.name not in before]
    return new or pts


def _summarize(path: Path) -> None:
    """In nhanh metadata trong checkpoint (không nạp cả model)."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        print(f"  [warn] không đọc được {path.name}: {e}")
        return
    keys = ("labels", "finetune_mode", "n_samples", "val_acc", "val_macro_f1", "task")
    meta = {k: ckpt[k] for k in keys if k in ckpt}
    size = path.stat().st_size / 1e6
    print(f"  • {path.name} ({size:.1f} MB) | {meta}")


def main(argv=None):
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        raise SystemExit(
            "Thiếu kernel slug. Ví dụ:\n"
            "  python -m src.fetch_kaggle_model <username>/train-finetune-kaggle"
        )
    all_new = []
    for kernel in args:
        all_new += fetch(kernel)

    pt_files = sorted(set(C.RESULT_DIR.glob("*.pt")))
    print(f"\n[ok] file .pt trong {C.RESULT_DIR}:")
    for p in pt_files:
        _summarize(p)
    print("\nChạy demo:  python -m src.app_finetuned")
    print("(bản nhị phân: đặt MMSA_FT_CKPT=results/mmsa_clip_binary.pt)")


if __name__ == "__main__":
    main()
