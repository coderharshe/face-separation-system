"""
utils/file_ops.py — Safe, cross-platform file operations for the clustering pipeline.

All file moves/copies go through here so error handling is centralised.
"""
import shutil
from pathlib import Path
from loguru import logger


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_copy(src: Path, dst_dir: Path, overwrite: bool = True) -> Path:
    """
    Copy *src* into *dst_dir*.  Returns the destination path.

    If a file with the same name already exists in *dst_dir* and
    *overwrite* is False, a numeric suffix is appended to avoid collision.
    """
    ensure_dir(dst_dir)
    dst = dst_dir / src.name

    if not overwrite and dst.exists():
        stem, suffix = src.stem, src.suffix
        counter = 1
        while dst.exists():
            dst = dst_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    shutil.copy2(str(src), str(dst))
    logger.debug(f"Copied  {src.name}  →  {dst_dir.name}/")
    return dst


def safe_move(src: Path, dst_dir: Path, overwrite: bool = True) -> Path:
    """
    Move *src* into *dst_dir*.  Returns the destination path.

    Falls back to copy+delete if the rename crosses filesystem boundaries.
    """
    ensure_dir(dst_dir)
    dst = dst_dir / src.name

    if not overwrite and dst.exists():
        stem, suffix = src.stem, src.suffix
        counter = 1
        while dst.exists():
            dst = dst_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    try:
        src.rename(dst)
    except OSError:
        # Cross-device move — fall back to copy + delete
        shutil.copy2(str(src), str(dst))
        src.unlink()

    logger.debug(f"Moved   {src.name}  →  {dst_dir.name}/")
    return dst


def supported_image(path: Path) -> bool:
    """Return True if *path* has a recognised image extension."""
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
