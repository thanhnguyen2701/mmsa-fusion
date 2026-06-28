"""Cấu hình logging tập trung cho toàn pipeline.

- Ghi đồng thời ra console và file `results/pipeline.log`.
- Ép stdout/stderr về UTF-8 (cần thiết trên Windows console cp1252 vì log có
  tiếng Việt và ký tự đặc biệt -> tránh UnicodeEncodeError).
"""
import logging
import sys

from . import config as C

_DEFAULT_LOGFILE = C.RESULT_DIR / "pipeline.log"


def _force_utf8_console() -> None:
    """Đặt stdout/stderr về UTF-8 nếu môi trường (vd Windows) chưa dùng UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        reconfig = getattr(stream, "reconfigure", None)
        if callable(reconfig):
            try:
                reconfig(encoding="utf-8")
            except (ValueError, OSError):
                pass  # một số stream (pipe đã đóng/redirect) không cho đổi - bỏ qua


def get_logger(name: str = "pipeline", logfile=_DEFAULT_LOGFILE,
               level: int = logging.INFO) -> logging.Logger:
    """Trả về logger đã cấu hình (idempotent - gọi nhiều lần không nhân handler)."""
    _force_utf8_console()
    logger = logging.getLogger(name)
    if logger.handlers:                       # đã cấu hình trước đó
        return logger
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if logfile is not None:
        try:
            fh = logging.FileHandler(logfile, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            logger.warning("Không mở được file log %s — chỉ ghi ra console.", logfile)

    return logger
