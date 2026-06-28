"""Tải dataset MVSA-Single từ HuggingFace và dựng manifest các mẫu có nhãn.

MVSA-Single gốc có 4869 cặp ảnh-text. Repo HuggingFace `xwycyj/MVSA-Single`
chỉ cung cấp NHÃN đáng tin cậy cho 487 mẫu trong `test.json` (do các annotator
đồng thuận). Đây là tập có nhãn duy nhất khớp đúng ID ảnh/text -> ta dùng 487
mẫu này làm tập có giám sát và đánh giá bằng 5-fold cross-validation.

Chạy:  python -m src.download_data
"""
import json
import urllib.request
import zipfile
import csv
import sys

from . import config as C


def _download(url: str, dest, desc: str):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {desc} đã tồn tại: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"[tải ] {desc} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        chunk = 1 << 20
        with open(dest, "wb") as f:
            while True:
                b = r.read(chunk)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if total:
                    pct = got / total * 100
                    sys.stdout.write(f"\r       {got/1e6:7.1f}/{total/1e6:7.1f} MB ({pct:5.1f}%)")
                    sys.stdout.flush()
    print(f"\n[ok  ] lưu {dest.name}")


def _read_text(path) -> str:
    """Đọc tweet text, bỏ qua lỗi encoding (dữ liệu Twitter có nhiều emoji/byte lạ)."""
    for enc in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=enc, errors="ignore").strip().replace("\n", " ")
        except Exception:
            continue
    return ""


def main():
    zip_path = C.DATA_DIR / "data.zip"
    json_path = C.DATA_DIR / "test.json"

    _download(C.DATA_ZIP_URL, zip_path, "MVSA-Single data.zip (~211 MB)")
    _download(C.TEST_JSON_URL, json_path, "test.json (nhãn)")

    # Giải nén
    marker = C.RAW_DIR / "1.jpg"
    if not marker.exists():
        print("[giải nén] data.zip ...")
        with zipfile.ZipFile(zip_path) as z:
            for m in z.namelist():
                # các entry dạng 'data/123.jpg' -> bỏ tiền tố 'data/'
                if m.endswith("/"):
                    continue
                name = m.split("/")[-1]
                if not name:
                    continue
                with z.open(m) as src, open(C.RAW_DIR / name, "wb") as dst:
                    dst.write(src.read())
        print(f"[ok ] giải nén vào {C.RAW_DIR}")
    else:
        print(f"[skip] đã giải nén trước đó tại {C.RAW_DIR}")

    # Dựng manifest từ 487 mẫu có nhãn
    labels = json.loads(json_path.read_text(encoding="utf-8"))
    rows = []
    miss = 0
    for idd, info in labels.items():
        img = C.RAW_DIR / f"{idd}.jpg"
        txt = C.RAW_DIR / f"{idd}.txt"
        if not (img.exists() and txt.exists()):
            miss += 1
            continue
        rows.append({
            "id": idd,
            "text": _read_text(txt),
            "image": str(img.relative_to(C.ROOT)).replace("\\", "/"),
            "label": int(info["label"]),
            "text_label": int(info["text_label"]),
            "img_label": int(info["img_label"]),
        })

    rows.sort(key=lambda r: int(r["id"]))
    with open(C.MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "image", "label", "text_label", "img_label"])
        w.writeheader()
        w.writerows(rows)

    dist = {C.LABELS[i]: sum(1 for r in rows if r["label"] == i) for i in range(C.NUM_CLASSES)}
    print(f"\n[manifest] {len(rows)} mẫu có nhãn (thiếu file: {miss}) -> {C.MANIFEST_CSV.name}")
    print(f"[phân bố ] {dist}")


if __name__ == "__main__":
    main()
