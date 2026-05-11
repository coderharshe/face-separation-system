"""
pipeline/processor.py — Main orchestration pipeline.

This is the "brain" of the system.  It connects:
  FaceDetector → FaceDatabase → FaceClusterer → file system

Processing phases
─────────────────
Phase 1  DETECT
  Walk every image in input/.
  Skip images already in the database (incremental mode).
  Detect ALL faces in each image (not just the "main" face).
  Append embeddings + metadata to the database.

Phase 2  CLUSTER
  Run DBSCAN on ALL embeddings in the database (old + new combined).
  Labels are re-computed globally so identities stay consistent.
  Match new cluster centroids against stored centroids so that
  person names carry over between runs.

Phase 3  ORGANISE
  For every image, collect the cluster IDs of all detected faces.
  Copy / move the image into EACH matching person folder.
  (A group photo appears in every person's folder — exactly like Google Photos.)
  Images with no detected face go to no_face/.
  Faces that didn't match any cluster (DBSCAN noise) go to unknown/.

Phase 4  EXEMPLARS
  For each cluster, save the most representative face crop to exemplars/.
  File is named <person_folder_name>.jpg so the user can easily label people.
"""
from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

from config import Config
from core.clusterer import FaceClusterer
from core.database import FaceDatabase
from core.detector import DetectedFace, FaceDetector
from utils.file_ops import ensure_dir, safe_copy, safe_move, supported_image


class FaceClusteringPipeline:
    """
    End-to-end face clustering pipeline.

    Instantiate once, call run() to process images.
    """

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._detector = FaceDetector(
            model_name=cfg.model_name,
            ctx_id=cfg.ctx_id,
            det_size=cfg.det_size,
            det_threshold=cfg.det_threshold,
            max_faces=cfg.max_faces_per_image,
        )
        self._clusterer = FaceClusterer(eps=cfg.eps, min_samples=cfg.min_samples)
        self._db = FaceDatabase(cfg.db_dir)

        # Ensure output directories exist
        ensure_dir(cfg.output_dir)
        ensure_dir(cfg.exemplars_dir)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute all four pipeline phases."""
        logger.info("═" * 60)
        logger.info("  Face Clustering Pipeline  —  Start")
        logger.info("═" * 60)

        new_face_crops: Dict[str, List[np.ndarray]] = {}  # image_path → [crop, …]

        self._phase_detect(new_face_crops)
        name_map = self._phase_cluster()
        self._phase_organise(name_map)
        if self.cfg.save_face_crops:
            self._phase_exemplars(new_face_crops, name_map)

        logger.info("═" * 60)
        logger.info("  Pipeline complete.  Check output/ for results.")
        logger.info("═" * 60)

    # ──────────────────────────────────────────────────────────────────────────
    # Phase 1 — Detect
    # ──────────────────────────────────────────────────────────────────────────

    def _phase_detect(self, face_crops_out: Dict[str, List[np.ndarray]]) -> None:
        """Detect faces in all new images and populate the database."""
        logger.info("── Phase 1: Detecting faces ──────────────────────────────")

        all_images = sorted(
            p for p in self.cfg.input_dir.iterdir() if supported_image(p)
        )
        if not all_images:
            logger.warning(f"No images found in {self.cfg.input_dir}. Nothing to do.")
            return

        processed_paths = self._db.get_processed_paths()
        new_images = [p for p in all_images if str(p) not in processed_paths]

        logger.info(f"Total images : {len(all_images)}")
        logger.info(f"Already in DB: {len(all_images) - len(new_images)}  (skipped)")
        logger.info(f"To process   : {len(new_images)}")

        no_face_dir = self.cfg.output_dir / self.cfg.no_face_folder_name
        new_embeddings_batch: List[np.ndarray] = []
        new_bboxes_batch: List = []
        new_scores_batch: List = []
        new_paths_batch: List[str] = []

        for img_path in tqdm(new_images, desc="Detecting", unit="img"):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                logger.warning(f"Could not read image: {img_path.name} — skipping.")
                continue

            faces: List[DetectedFace] = self._detector.detect(bgr)

            if not faces:
                # No face found — move/copy to no_face/
                logger.debug(f"No face: {img_path.name}")
                _transfer(img_path, no_face_dir, self.cfg.copy_mode)
                continue

            # Store ALL faces detected in this image
            embeddings = [f.embedding for f in faces]
            bboxes = [f.bbox for f in faces]
            scores = [f.det_score for f in faces]
            crops = [f.face_crop for f in faces]

            self._db.add_faces(str(img_path), embeddings, bboxes, scores)
            face_crops_out[str(img_path)] = crops

            logger.debug(f"{img_path.name}: {len(faces)} face(s) detected.")

        # Flush to disk
        self._db.save()
        logger.info(f"Detection complete. Database now has {len(self._db)} face record(s).")

    # ──────────────────────────────────────────────────────────────────────────
    # Phase 2 — Cluster
    # ──────────────────────────────────────────────────────────────────────────

    def _phase_cluster(self) -> Dict[str, str]:
        """
        Cluster all embeddings with DBSCAN and return the name map
        (auto_name → display_name).
        """
        logger.info("── Phase 2: Clustering embeddings ────────────────────────")

        embeddings = self._db.get_all_embeddings()
        if len(embeddings) == 0:
            logger.warning("No embeddings in database — skipping clustering.")
            return {}

        # ── DBSCAN ────────────────────────────────────────────────────────────
        labels = self._clusterer.fit(embeddings)
        self._db.update_cluster_ids(labels)

        # ── Compute centroids ─────────────────────────────────────────────────
        new_centroids = self._clusterer.compute_centroids(embeddings, labels)

        # ── Match to stored person identities ─────────────────────────────────
        old_centroids = self._db.get_centroids()
        id_to_name, _ = self._clusterer.match_centroids(new_centroids, old_centroids)

        # ── Assign names to unmatched clusters ────────────────────────────────
        prefix = self.cfg.person_folder_prefix
        used_names: Set[str] = set(id_to_name.values()) | set(old_centroids.keys())
        counter = 0
        for cid in sorted(new_centroids.keys()):
            if cid not in id_to_name:
                while f"{prefix}{counter}" in used_names:
                    counter += 1
                id_to_name[cid] = f"{prefix}{counter}"
                used_names.add(f"{prefix}{counter}")
                counter += 1

        logger.info(f"Person folders: {sorted(id_to_name.values())}")

        # ── Persist centroids with their assigned names ────────────────────────
        named_centroids = {id_to_name[cid]: vec for cid, vec in new_centroids.items()}
        self._db.update_centroids(named_centroids)

        # ── Build display name map (auto_name → user_label if set) ────────────
        stored_name_map = self._db.get_name_map()
        display_map: Dict[str, str] = {}
        for cid, auto_name in id_to_name.items():
            display_map[auto_name] = stored_name_map.get(auto_name, auto_name)

        self._db.save()
        return display_map  # {auto_name: display_name}

    # ──────────────────────────────────────────────────────────────────────────
    # Phase 3 — Organise
    # ──────────────────────────────────────────────────────────────────────────

    def _phase_organise(self, name_map: Dict[str, str]) -> None:
        """
        Copy / move every input image into the correct person folder(s).

        A photo containing Person A and Person B will appear in BOTH folders.
        This mirrors Google Photos' "same photo in multiple people's albums" behaviour.
        """
        logger.info("── Phase 3: Organising output folders ────────────────────")

        records = self._db.get_all_records()
        prefix = self.cfg.person_folder_prefix

        # Build a map: image_path → set of cluster labels for all faces in it
        image_to_clusters: Dict[str, Set[int]] = defaultdict(set)
        for r in records:
            if r.cluster_id is not None:
                image_to_clusters[r.image_path].add(r.cluster_id)

        # ── Rebuild old_centroids map so we can look up name by cluster id ────
        # id_to_name is not directly available here, so rebuild from centroids
        centroid_names = list(self._db.get_centroids().keys())

        # We need cluster_id → person_name mapping.
        # Since DBSCAN labels are 0-based integers and we matched them in _phase_cluster,
        # re-derive from the records themselves.
        cluster_id_to_name = _derive_cluster_id_to_name(records, name_map, prefix)

        copied = 0
        skipped = 0
        unknown_dir = self.cfg.output_dir / self.cfg.unknown_folder_name

        for img_path_str, cluster_ids in tqdm(image_to_clusters.items(), desc="Organising", unit="img"):
            img_path = Path(img_path_str)
            if not img_path.exists():
                skipped += 1
                continue

            destination_dirs: Set[Path] = set()

            for cid in cluster_ids:
                if cid == -1:
                    destination_dirs.add(unknown_dir)
                else:
                    person_name = cluster_id_to_name.get(cid)
                    if person_name:
                        display_name = name_map.get(person_name, person_name)
                        destination_dirs.add(self.cfg.output_dir / display_name)

            if not destination_dirs:
                destination_dirs.add(unknown_dir)

            for dst_dir in destination_dirs:
                _transfer(img_path, dst_dir, self.cfg.copy_mode)
                copied += 1

        logger.info(f"Organised {copied} image→folder assignment(s). ({skipped} missing skipped)")

    # ──────────────────────────────────────────────────────────────────────────
    # Phase 4 — Exemplars
    # ──────────────────────────────────────────────────────────────────────────

    def _phase_exemplars(
        self,
        new_face_crops: Dict[str, List[np.ndarray]],
        name_map: Dict[str, str],
    ) -> None:
        """
        Save the most representative face crop for each cluster to exemplars/.

        Only newly processed images are considered (existing exemplars are kept).
        """
        logger.info("── Phase 4: Saving exemplar face crops ───────────────────")

        # We now allow exemplars to be generated from disk if they aren't in memory
        # so we don't return early here.

        records = self._db.get_all_records()
        embeddings = self._db.get_all_embeddings()
        labels = np.array([r.cluster_id for r in records], dtype=np.int32)
        centroids = self._db.get_centroids()
        prefix = self.cfg.person_folder_prefix

        # cluster_id → centroid vec
        cluster_id_to_name = _derive_cluster_id_to_name(records, name_map, prefix)
        name_to_centroid = {v: np.array(centroids[v], dtype=np.float32)
                            for v in centroids if isinstance(centroids[v], list) or isinstance(centroids[v], np.ndarray)}

        best_indices = self._clusterer.best_exemplar_indices(
            embeddings, labels,
            {cid: name_to_centroid[name] for cid, name in cluster_id_to_name.items()
             if name in name_to_centroid}
        )

        saved = 0
        for cluster_id, best_idx in best_indices.items():
            rec = records[best_idx]
            img_path = rec.image_path
            face_idx = rec.face_index

            person_name = cluster_id_to_name.get(cluster_id, f"{prefix}{cluster_id}")
            display_name = name_map.get(person_name, person_name)
            dst = self.cfg.exemplars_dir / f"{display_name}.jpg"

            if img_path in new_face_crops and face_idx < len(new_face_crops[img_path]):
                crop_rgb = new_face_crops[img_path][face_idx]
                crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            else:
                bgr = cv2.imread(img_path)
                if bgr is None:
                    continue
                # Simple bbox crop with 20% margin
                x1, y1, x2, y2 = map(int, rec.bbox)
                h, w = bgr.shape[:2]
                m = int(0.2 * max(x2 - x1, y2 - y1))
                x1, y1 = max(0, x1 - m), max(0, y1 - m)
                x2, y2 = min(w, x2 + m), min(h, y2 + m)
                crop_bgr = bgr[y1:y2, x1:x2]

            cv2.imwrite(str(dst), crop_bgr)
            saved += 1
            logger.debug(f"Exemplar saved: {dst.name}")

        logger.info(f"Saved {saved} exemplar face crop(s) to exemplars/")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _transfer(src: Path, dst_dir: Path, copy: bool) -> None:
    """Copy or move *src* to *dst_dir*."""
    if copy:
        safe_copy(src, dst_dir, overwrite=True)
    else:
        safe_move(src, dst_dir, overwrite=True)


def _derive_cluster_id_to_name(
    records,
    name_map: Dict[str, str],
    prefix: str,
) -> Dict[int, str]:
    """
    Reconstruct the cluster_id → auto_name mapping from the records and name_map.

    Since DBSCAN labels are arbitrary integers, we derive person names by
    checking which auto_name (e.g. 'person_0') is in the name_map and
    corresponds to each cluster_id seen in the records.
    """
    # Collect all unique cluster_ids (excluding noise)
    cluster_ids = sorted({r.cluster_id for r in records if r.cluster_id is not None and r.cluster_id >= 0})

    # The name_map keys are the auto_names like 'person_0', 'person_1', …
    # Sort them to derive the mapping (they were assigned in cluster_id order)
    auto_names = sorted(name_map.keys())

    # Build mapping: cluster_id → auto_name (positional alignment)
    result: Dict[int, str] = {}
    for cid, auto_name in zip(cluster_ids, auto_names):
        result[cid] = auto_name

    return result
