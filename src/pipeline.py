"""Orchestrator: chạy TOÀN BỘ luồng đồ án bằng một lệnh.

Luồng chuẩn (đúng thứ tự phụ thuộc):

    download → features → evaluate → interaction → robustness → visualize → train_final

Mỗi bước là một stage độc lập, có thể chọn/loại/chạy-từ tuỳ ý. Các bước nặng và
mang tính cache (download, features) tự bỏ qua nếu artifact đã tồn tại; với cờ
`--skip-existing` thì mọi stage có sẵn output cũng được bỏ qua (rerun nhanh).

Ví dụ:
    python -m src.pipeline                      # chạy đủ pipeline
    python -m src.pipeline --list               # liệt kê các stage
    python -m src.pipeline --only evaluate visualize
    python -m src.pipeline --from evaluate       # chạy từ 'evaluate' tới hết
    python -m src.pipeline --skip train_final    # bỏ huấn luyện model demo
    python -m src.pipeline --skip-existing       # bỏ qua stage đã có output
    python -m src.pipeline --model lowrank_fusion  # model cho demo (train_final)

Exit code: 0 nếu mọi stage chạy được (kể cả bị skip); != 0 nếu có stage lỗi.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config as C
from .logging_utils import get_logger

log = get_logger("pipeline")


# --------------------------------------------------------------------------- #
# Định nghĩa các stage
# --------------------------------------------------------------------------- #
@dataclass
class Stage:
    name: str
    description: str
    run: Callable[[argparse.Namespace], None]
    outputs: list[Path] = field(default_factory=list)

    def is_cached(self) -> bool:
        """True nếu mọi output của stage đã tồn tại (và khác rỗng)."""
        return bool(self.outputs) and all(
            p.exists() and p.stat().st_size > 0 for p in self.outputs
        )


# Các hàm chạy stage import LAZY để `--list`/`--help` không kéo torch/transformers.
def _run_download(args):
    from . import download_data
    download_data.main()


def _run_features(args):
    from . import extract_features
    extract_features.main()


def _run_evaluate(args):
    from . import train_eval
    train_eval.main()


def _run_interaction(args):
    from . import interaction_analysis
    interaction_analysis.main()


def _run_significance(args):
    from . import significance
    significance.main()


def _run_calibration(args):
    from . import calibration
    calibration.main()


def _run_error_analysis(args):
    from . import error_analysis
    error_analysis.main()


def _run_robustness(args):
    from . import robustness
    robustness.main()


def _run_visualize(args):
    from . import visualize
    visualize.main()


def _run_train_final(args):
    from . import train_final
    train_final.main(args.model)


STAGES: list[Stage] = [
    Stage("download", "Tải MVSA-Single + dựng manifest 487 mẫu", _run_download,
          [C.MANIFEST_CSV]),
    Stage("features", "Trích & cache đặc trưng CLIP (512-d/modality)", _run_features,
          [C.FEATURE_NPZ]),
    Stage("evaluate", "k-fold×seed CV cho 9 mô hình fusion -> metrics.json + OOF", _run_evaluate,
          [C.RESULT_DIR / "metrics.json", C.RESULT_DIR / "oof_predictions.npz"]),
    Stage("significance", "Kiểm định thống kê (paired bootstrap) giữa các model", _run_significance,
          [C.RESULT_DIR / "significance.json", C.RESULT_DIR / "fig_significance_matrix.png"]),
    Stage("interaction", "Đo synergy + CI bootstrap (phi cộng tính)", _run_interaction,
          [C.RESULT_DIR / "interaction.json", C.RESULT_DIR / "fig_interaction.png"]),
    Stage("calibration", "ECE + reliability diagram (mô hình tự tin đúng mức?)", _run_calibration,
          [C.RESULT_DIR / "calibration.json", C.RESULT_DIR / "fig_calibration.png"]),
    Stage("error_analysis", "Phân tích định tính lớp Positive bị nhầm", _run_error_analysis,
          [C.RESULT_DIR / "error_analysis.md", C.RESULT_DIR / "fig_error_positive.png"]),
    Stage("robustness", "Độ bền khi thiếu phương thức", _run_robustness,
          [C.RESULT_DIR / "robustness.json", C.RESULT_DIR / "fig_robustness.png"]),
    Stage("visualize", "Biểu đồ so sánh/confusion/t-SNE/coordination", _run_visualize,
          [C.RESULT_DIR / "fig_comparison.png"]),
    Stage("train_final", "Huấn luyện model demo trên toàn bộ dữ liệu", _run_train_final,
          [C.RESULT_DIR / "demo_model.pt", C.RESULT_DIR / "scalers.pkl"]),
]
STAGE_BY_NAME = {s.name: s for s in STAGES}
STAGE_NAMES = [s.name for s in STAGES]


# --------------------------------------------------------------------------- #
# Chọn tập stage theo tham số CLI
# --------------------------------------------------------------------------- #
def select_stages(args) -> list[Stage]:
    names = STAGE_NAMES
    if args.only:
        names = [n for n in STAGE_NAMES if n in args.only]
    elif args.from_stage:
        i = STAGE_NAMES.index(args.from_stage)
        names = STAGE_NAMES[i:]
    if args.skip:
        names = [n for n in names if n not in args.skip]
    return [STAGE_BY_NAME[n] for n in names]


def _validate_names(parser, args):
    from .fusion_models import MODEL_REGISTRY
    unknown = [n for n in (args.only or []) + (args.skip or [])
               if n not in STAGE_BY_NAME]
    if unknown:
        parser.error(f"stage không hợp lệ: {unknown}. Hợp lệ: {STAGE_NAMES}")
    if args.from_stage and args.from_stage not in STAGE_BY_NAME:
        parser.error(f"--from không hợp lệ: {args.from_stage}. Hợp lệ: {STAGE_NAMES}")
    if args.model not in MODEL_REGISTRY:
        parser.error(f"--model không hợp lệ: {args.model}. Hợp lệ: {list(MODEL_REGISTRY)}")


# --------------------------------------------------------------------------- #
# Chạy
# --------------------------------------------------------------------------- #
def _log_env():
    import importlib
    log.info("Môi trường: Python %s | %s", platform.python_version(), platform.platform())
    for mod in ("torch", "transformers", "sklearn", "numpy"):
        try:
            v = importlib.import_module(mod).__version__
            log.info("  %-13s %s", mod, v)
        except Exception:
            log.info("  %-13s (chưa cài / không import được)", mod)


def run_pipeline(args) -> int:
    stages = select_stages(args)
    if not stages:
        log.warning("Không có stage nào được chọn.")
        return 0

    log.info("=" * 64)
    log.info("MMSA-FUSION PIPELINE | %d stage: %s",
             len(stages), " -> ".join(s.name for s in stages))
    log.info("=" * 64)
    _log_env()

    results = []   # (stage, status, seconds)
    failed = False
    for stage in stages:
        if args.skip_existing and stage.is_cached():
            log.info("[SKIP] %-12s (output đã tồn tại): %s",
                     stage.name, stage.description)
            results.append((stage.name, "skip", 0.0))
            continue

        log.info("-" * 64)
        log.info("[RUN ] %-12s %s", stage.name, stage.description)
        t0 = time.perf_counter()
        try:
            stage.run(args)
            dt = time.perf_counter() - t0
            log.info("[DONE] %-12s (%.1fs)", stage.name, dt)
            results.append((stage.name, "ok", dt))
        except Exception as exc:  # noqa: BLE001 - báo cáo rồi quyết định dừng/tiếp
            dt = time.perf_counter() - t0
            log.exception("[FAIL] %-12s sau %.1fs: %s", stage.name, dt, exc)
            results.append((stage.name, "fail", dt))
            failed = True
            if not args.keep_going:
                log.error("Dừng pipeline (dùng --keep-going để chạy tiếp các stage sau).")
                break

    _print_summary(results)
    return 1 if failed else 0


def _print_summary(results):
    total = sum(dt for _, _, dt in results)
    log.info("=" * 64)
    log.info("TỔNG KẾT PIPELINE")
    log.info("%-14s %-6s %10s", "stage", "status", "time(s)")
    log.info("-" * 64)
    icon = {"ok": "✓", "skip": "−", "fail": "✗"}
    for name, status, dt in results:
        log.info("%-14s %-6s %10.1f  %s", name, status, dt, icon.get(status, "?"))
    log.info("-" * 64)
    log.info("Tổng thời gian chạy: %.1fs", total)
    log.info("Artifact ở: %s", C.RESULT_DIR)
    log.info("=" * 64)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Chạy toàn bộ pipeline MMSA-Fusion (download → ... → demo).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Stage: " + " ".join(STAGE_NAMES),
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--only", nargs="+", metavar="STAGE",
                   help="chỉ chạy các stage này")
    g.add_argument("--from", dest="from_stage", metavar="STAGE",
                   help="chạy từ stage này tới hết")
    p.add_argument("--skip", nargs="+", metavar="STAGE", default=[],
                   help="loại các stage này")
    p.add_argument("--skip-existing", action="store_true",
                   help="bỏ qua stage đã có output (rerun nhanh)")
    p.add_argument("--keep-going", action="store_true",
                   help="gặp lỗi vẫn chạy tiếp các stage sau (mặc định: dừng)")
    p.add_argument("--model", default="gated_fusion",
                   help="model dùng cho train_final/demo (mặc định: gated_fusion)")
    p.add_argument("--list", action="store_true",
                   help="liệt kê các stage rồi thoát")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        print("Các stage của pipeline (theo thứ tự):\n")
        for i, s in enumerate(STAGES, 1):
            cached = " [đã có output]" if s.is_cached() else ""
            print(f"  {i}. {s.name:<12} - {s.description}{cached}")
        return 0

    _validate_names(parser, args)
    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
