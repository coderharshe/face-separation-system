"""
core/detector.py — Face detection + ArcFace embedding via InsightFace.

InsightFace's buffalo_l model pack bundles:
  • RetinaFace  — state-of-the-art face detector with 5-point landmark output
  • ArcFace R100 — 99.77% LFW accuracy; embeddings already L2-normalised

The FaceDetector class is a thin, typed wrapper that:
  1. Loads the model once at construction time.
  2. Accepts a BGR numpy image (as returned by cv2.imread).
  3. Returns a list of DetectedFace dataclasses — one per face in the image.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from loguru import logger


@dataclass
class DetectedFace:
    """All information extracted for a single face in one image."""
    embedding: np.ndarray    # 512-d ArcFace embedding, L2-normalised (unit vector)
    bbox: tuple              # (x1, y1, x2, y2) in pixel coordinates
    det_score: float         # RetinaFace detection confidence [0, 1]
    face_crop: np.ndarray    # Aligned & cropped face (112×112, RGB) for saving


class FaceDetector:
    """
    Wraps InsightFace FaceAnalysis for detection + embedding in a single call.

    Usage:
        detector = FaceDetector()
        faces = detector.detect(bgr_image)
        for face in faces:
            embedding = face.embedding  # np.ndarray shape (512,)
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        ctx_id: int = -1,
        det_size: tuple = (640, 640),
        det_threshold: float = 0.35,
        max_faces: int = 30,
    ) -> None:
        """
        Args:
            model_name:    InsightFace model pack name.
            ctx_id:        -1 = CPU, 0 = first CUDA/ROCm GPU.
            det_size:      Detection network input resolution.
            det_threshold: Minimum detection score (lower → more faces found).
            max_faces:     Hard cap on faces returned per image.
        """
        from insightface.app import FaceAnalysis  # lazy import — keeps startup fast

        self.det_threshold = det_threshold
        self.max_faces = max_faces

        logger.info(f"Loading InsightFace model pack '{model_name}' …")
        logger.info("(First run downloads ~500 MB to ~/.insightface — please wait)")

        self._app = FaceAnalysis(
            name=model_name,
            allowed_modules=["detection", "recognition"],
        )
        self._app.prepare(ctx_id=ctx_id, det_size=det_size)
        logger.info("InsightFace ready ✓")

    # ──────────────────────────────────────────────────────────────────────────
    def detect(self, bgr_image: np.ndarray) -> List[DetectedFace]:
        """
        Detect all faces in *bgr_image* and return their ArcFace embeddings.

        The image is passed at full resolution — no pre-scaling — so small
        faces are not lost before detection.

        Args:
            bgr_image: BGR uint8 numpy array (standard cv2.imread output).

        Returns:
            List of DetectedFace objects, sorted by detection score (best first).
            Returns an empty list if no faces are found.
        """
        if bgr_image is None or bgr_image.size == 0:
            logger.warning("detect() received an empty / invalid image — skipping.")
            return []

        raw_faces = self._app.get(bgr_image)

        results: List[DetectedFace] = []
        for face in raw_faces:
            # ── Guard: low-confidence detections ─────────────────────────────
            if face.det_score < self.det_threshold:
                continue
            # ── Guard: embedding may be None if recognition failed ────────────
            if face.embedding is None:
                logger.debug("Face detected but embedding is None — skipping.")
                continue

            # ── L2-normalise → unit vector (cosine similarity = dot product) ──
            emb = face.embedding.astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm < 1e-6:
                logger.debug("Zero-norm embedding encountered — skipping.")
                continue
            emb = emb / norm

            # ── Crop aligned face for saving as exemplar ──────────────────────
            x1, y1, x2, y2 = map(int, face.bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(bgr_image.shape[1], x2)
            y2 = min(bgr_image.shape[0], y2)
            crop_bgr = bgr_image[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB) if crop_bgr.size > 0 else crop_bgr

            results.append(
                DetectedFace(
                    embedding=emb,
                    bbox=(x1, y1, x2, y2),
                    det_score=float(face.det_score),
                    face_crop=crop_rgb,
                )
            )

        # Sort best detections first, cap at max_faces
        results.sort(key=lambda f: f.det_score, reverse=True)
        return results[: self.max_faces]
