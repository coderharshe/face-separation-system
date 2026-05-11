"""
core/database.py — Persistent face embedding database.

Stores all face records across runs so that:
  1. Images are never re-processed (fast incremental runs).
  2. Person identities survive between sessions (Google-Photos-style memory).
  3. User-assigned labels (folder renames) are preserved.

Storage layout  (.facedb/):
  embeddings.npy     — float32 array (N, 512), one row per detected face
  metadata.json      — list of N dicts: {image_path, face_index, bbox, det_score, cluster_id}
  centroids.json     — {person_name: centroid_list}  — identity anchors across runs
  name_map.json      — {auto_name: user_label}       — user's custom folder names
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


# ─── Schema for one face record ───────────────────────────────────────────────
class FaceRecord:
    """A single detected face, stored in the database."""
    __slots__ = ("image_path", "face_index", "bbox", "det_score", "cluster_id")

    def __init__(
        self,
        image_path: str,
        face_index: int,
        bbox: Tuple[int, int, int, int],
        det_score: float,
        cluster_id: Optional[int] = None,
    ) -> None:
        self.image_path = image_path
        self.face_index = face_index
        self.bbox = bbox
        self.det_score = det_score
        self.cluster_id = cluster_id  # None until clustering is done

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "face_index": self.face_index,
            "bbox": list(self.bbox),
            "det_score": self.det_score,
            "cluster_id": self.cluster_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FaceRecord":
        return cls(
            image_path=d["image_path"],
            face_index=d["face_index"],
            bbox=tuple(d["bbox"]),
            det_score=d["det_score"],
            cluster_id=d.get("cluster_id"),
        )


# ─── Database class ───────────────────────────────────────────────────────────
class FaceDatabase:
    """
    Append-only face embedding store with JSON metadata and numpy embeddings.

    All mutations go through add_faces() and update_cluster_ids().
    Call save() after any mutation to persist to disk.
    """

    _EMBEDDINGS_FILE = "embeddings.npy"
    _METADATA_FILE = "metadata.json"
    _CENTROIDS_FILE = "centroids.json"
    _NAME_MAP_FILE = "name_map.json"

    def __init__(self, db_dir: Path) -> None:
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self._embeddings: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self._records: List[FaceRecord] = []
        self._centroids: Dict[str, List[float]] = {}  # person_name → centroid
        self._name_map: Dict[str, str] = {}           # auto_name   → user_label

        self._load()

    # ── Paths ──────────────────────────────────────────────────────────────────
    @property
    def _emb_path(self) -> Path:
        return self.db_dir / self._EMBEDDINGS_FILE

    @property
    def _meta_path(self) -> Path:
        return self.db_dir / self._METADATA_FILE

    @property
    def _centroids_path(self) -> Path:
        return self.db_dir / self._CENTROIDS_FILE

    @property
    def _name_map_path(self) -> Path:
        return self.db_dir / self._NAME_MAP_FILE

    # ── Load / Save ────────────────────────────────────────────────────────────
    def _load(self) -> None:
        """Load all persisted data from disk (silently handles missing files)."""
        if self._emb_path.exists():
            self._embeddings = np.load(str(self._emb_path))
            logger.debug(f"Loaded {len(self._embeddings)} embeddings from database.")
        if self._meta_path.exists():
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._records = [FaceRecord.from_dict(r) for r in raw]
        if self._centroids_path.exists():
            self._centroids = json.loads(self._centroids_path.read_text(encoding="utf-8"))
            logger.debug(f"Loaded {len(self._centroids)} person centroid(s).")
        if self._name_map_path.exists():
            self._name_map = json.loads(self._name_map_path.read_text(encoding="utf-8"))

    def save(self) -> None:
        """Persist all data to disk atomically."""
        np.save(str(self._emb_path), self._embeddings)
        self._meta_path.write_text(
            json.dumps([r.to_dict() for r in self._records], indent=2),
            encoding="utf-8",
        )
        self._centroids_path.write_text(
            json.dumps(self._centroids, indent=2),
            encoding="utf-8",
        )
        self._name_map_path.write_text(
            json.dumps(self._name_map, indent=2),
            encoding="utf-8",
        )
        logger.debug(f"Database saved ({len(self._records)} face records).")

    # ── Queries ────────────────────────────────────────────────────────────────
    def is_processed(self, image_path: str) -> bool:
        """Return True if *image_path* is already in the database."""
        return any(r.image_path == image_path for r in self._records)

    def get_processed_paths(self) -> set:
        """Return the set of all image paths already in the database."""
        return {r.image_path for r in self._records}

    def get_all_embeddings(self) -> np.ndarray:
        """Return all stored embeddings as a (N, 512) float32 array."""
        return self._embeddings.copy()

    def get_all_records(self) -> List[FaceRecord]:
        """Return all stored face records."""
        return list(self._records)

    def get_centroids(self) -> Dict[str, np.ndarray]:
        """Return stored person centroids as {name: np.ndarray}."""
        return {k: np.array(v, dtype=np.float32) for k, v in self._centroids.items()}

    def get_name_map(self) -> Dict[str, str]:
        """Return the user-defined label map {auto_name: user_label}."""
        return dict(self._name_map)

    def __len__(self) -> int:
        return len(self._records)

    # ── Mutations ──────────────────────────────────────────────────────────────
    def add_faces(
        self,
        image_path: str,
        embeddings: List[np.ndarray],
        bboxes: List[Tuple[int, int, int, int]],
        det_scores: List[float],
    ) -> None:
        """
        Append newly detected faces for *image_path* to the database.

        Does NOT save — call save() when you're ready to flush to disk.
        """
        new_embs = np.array(embeddings, dtype=np.float32)  # (k, 512)
        self._embeddings = np.vstack([self._embeddings, new_embs]) if len(self._embeddings) else new_embs

        for i, (bbox, score) in enumerate(zip(bboxes, det_scores)):
            self._records.append(
                FaceRecord(
                    image_path=image_path,
                    face_index=i,
                    bbox=bbox,
                    det_score=score,
                )
            )

    def update_cluster_ids(self, labels: np.ndarray) -> None:
        """
        Store DBSCAN cluster labels back into the face records.

        *labels* must have the same length as the total number of records.
        """
        assert len(labels) == len(self._records), (
            f"Label count mismatch: got {len(labels)}, expected {len(self._records)}."
        )
        for record, label in zip(self._records, labels):
            record.cluster_id = int(label)

    def update_centroids(self, centroids: Dict[str, List[float]]) -> None:
        """Replace the stored person centroids (after re-clustering)."""
        self._centroids = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in centroids.items()}

    def update_name_map(self, name_map: Dict[str, str]) -> None:
        """Merge *name_map* into the stored mapping (preserves existing labels)."""
        self._name_map.update(name_map)

    def clear(self) -> None:
        """Wipe all face data (but preserve name_map so user labels survive)."""
        self._embeddings = np.empty((0, 512), dtype=np.float32)
        self._records = []
        self._centroids = {}
        logger.warning("Database cleared (name map preserved).")
