"""
main.py — CLI entry point for the Face Clustering System.

Usage
─────
  Basic run (uses all defaults from config.py):
      python main.py

  Custom epsilon (more strict → more clusters):
      python main.py --eps 0.35

  Use GPU acceleration:
      python main.py --gpu

  Move files instead of copying (faster, saves disk):
      python main.py --move

  Clear the face database and re-process everything:
      python main.py --reset

  Full help:
      python main.py --help
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

from loguru import logger

from config import Config
from utils.logger import setup_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="face-cluster",
        description=(
            "Google-Photos-grade face clustering system.\n"
            "Detects ALL faces in every image, clusters them by identity\n"
            "(ArcFace + DBSCAN), and organises output into per-person folders."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Clustering ─────────────────────────────────────────────────────────────
    cluster = parser.add_argument_group("Clustering")
    cluster.add_argument(
        "--eps",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "DBSCAN cosine-distance threshold (default: 0.40).\n"
            "Lower  → stricter matching, more clusters.\n"
            "Higher → looser matching, fewer clusters."
        ),
    )
    cluster.add_argument(
        "--min-samples",
        type=int,
        default=None,
        metavar="INT",
        help="Minimum face count to form a person cluster (default: 2).",
    )

    # ── Model / hardware ───────────────────────────────────────────────────────
    model = parser.add_argument_group("Model / Hardware")
    model.add_argument(
        "--gpu",
        action="store_true",
        help="Use first CUDA GPU (ctx_id=0). Default: CPU.",
    )
    model.add_argument(
        "--model",
        default=None,
        choices=["buffalo_l", "buffalo_s"],
        help=(
            "InsightFace model pack to use (default: buffalo_l).\n"
            "buffalo_l = best accuracy, ~500 MB download.\n"
            "buffalo_s = faster, smaller, slightly lower accuracy."
        ),
    )
    model.add_argument(
        "--det-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Minimum detection confidence [0–1] (default: 0.35).",
    )

    # ── File handling ──────────────────────────────────────────────────────────
    files = parser.add_argument_group("File handling")
    files.add_argument(
        "--move",
        action="store_true",
        help="Move images instead of copying (faster, frees input/ space).",
    )
    files.add_argument(
        "--no-exemplars",
        action="store_true",
        help="Skip saving exemplar face crops to exemplars/.",
    )

    # ── Database ───────────────────────────────────────────────────────────────
    db = parser.add_argument_group("Database")
    db.add_argument(
        "--reset",
        action="store_true",
        help=(
            "Clear the face database and re-process all images from scratch.\n"
            "User-assigned folder names are preserved."
        ),
    )

    # ── Paths ──────────────────────────────────────────────────────────────────
    paths = parser.add_argument_group("Paths")
    paths.add_argument(
        "--input",
        type=Path,
        default=None,
        metavar="DIR",
        help="Override the input directory (default: input/).",
    )
    paths.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help="Override the output directory (default: output/).",
    )

    # ── Logging ────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level console output.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write a detailed log to this file.",
    )

    return parser


def apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    """Apply CLI argument overrides onto the Config object."""
    if args.eps is not None:
        cfg.eps = args.eps
    if args.min_samples is not None:
        cfg.min_samples = args.min_samples
    if args.gpu:
        cfg.ctx_id = 0
    if args.model is not None:
        cfg.model_name = args.model
    if args.det_threshold is not None:
        cfg.det_threshold = args.det_threshold
    if args.move:
        cfg.copy_mode = False
    if args.no_exemplars:
        cfg.save_face_crops = False
    if args.input is not None:
        cfg.input_dir = Path(args.input)
    if args.output is not None:
        cfg.output_dir = Path(args.output)


def main() -> int:
    # Force UTF-8 on Windows so Unicode log characters never crash the terminal
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args()

    # ── Logging ────────────────────────────────────────────────────────────────
    setup_logger(
        log_level="DEBUG" if args.debug else "INFO",
        log_file=args.log_file,
    )

    # ── Config ─────────────────────────────────────────────────────────────────
    cfg = Config()
    apply_overrides(cfg, args)

    logger.info("Face Clustering System  —  Google-Photos-grade pipeline")
    logger.info(f"  Input dir    : {cfg.input_dir}")
    logger.info(f"  Output dir   : {cfg.output_dir}")
    logger.info(f"  Model        : {cfg.model_name}")
    logger.info(f"  Device       : {'GPU' if cfg.ctx_id >= 0 else 'CPU'}")
    logger.info(f"  eps          : {cfg.eps}  |  min_samples: {cfg.min_samples}")
    logger.info(f"  File mode    : {'MOVE' if not cfg.copy_mode else 'COPY'}")

    # ── Validate inputs ────────────────────────────────────────────────────────
    if not cfg.input_dir.exists():
        logger.error(f"Input directory not found: {cfg.input_dir}")
        return 1

    # ── Optional reset ─────────────────────────────────────────────────────────
    if args.reset:
        from core.database import FaceDatabase
        logger.warning("--reset requested: clearing face database …")
        db = FaceDatabase(cfg.db_dir)
        db.clear()
        db.save()
        logger.info("Database cleared. Re-processing all images.")

    # ── Run pipeline ───────────────────────────────────────────────────────────
    # Import here so model loading only happens when we're ready to run
    from pipeline.processor import FaceClusteringPipeline

    t0 = time.perf_counter()
    try:
        pipeline = FaceClusteringPipeline(cfg)
        pipeline.run()
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130
    except Exception as exc:
        logger.exception(f"Pipeline failed: {exc}")
        return 1

    elapsed = time.perf_counter() - t0
    logger.info(f"Total time: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
