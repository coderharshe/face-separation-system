"""
core/clusterer.py — DBSCAN-based face clustering with cosine distance.

Why DBSCAN over Affinity Propagation (the old approach)?
  • No need to guess a 'preference' hyper-parameter.
  • Handles noise natively: faces that don't match anyone become label -1.
  • O(n log n) with ball-tree index vs O(n²) for Affinity Propagation.
  • Works correctly on L2-normalised embeddings with cosine distance.

Cosine distance interpretation for ArcFace embeddings:
  • 0.00–0.30  →  highly likely the same person
  • 0.30–0.50  →  uncertain / borderline
  • 0.50–1.00  →  almost certainly different people
  • eps = 0.40 is a solid default for event / wedding / family photos
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from loguru import logger
from sklearn.cluster import DBSCAN


class FaceClusterer:
    """
    Clusters a set of L2-normalised face embeddings into person identities.

    Each call to `fit()` is stateless — call it on the full embedding matrix
    (new + historical) to get globally-consistent cluster labels.
    """

    def __init__(self, eps: float = 0.40, min_samples: int = 2) -> None:
        """
        Args:
            eps:         Maximum cosine distance between two faces to be
                         considered neighbours (same cluster).
            min_samples: Minimum number of face occurrences to form a cluster.
                         Faces appearing fewer times → label -1 (unknown).
        """
        self.eps = eps
        self.min_samples = min_samples

    # ──────────────────────────────────────────────────────────────────────────
    def fit(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Run DBSCAN clustering on *embeddings*.

        Args:
            embeddings: Float32 array of shape (N, 512).
                        Must be L2-normalised (unit vectors).

        Returns:
            Integer label array of shape (N,).
            Labels ≥ 0 are person clusters; -1 means 'unknown / noise'.
        """
        n = len(embeddings)
        if n == 0:
            logger.warning("fit() called with 0 embeddings — nothing to cluster.")
            return np.array([], dtype=np.int32)

        if n == 1:
            # Only one face — it can't form a cluster with min_samples ≥ 2.
            logger.warning("Only 1 embedding — assigning to 'unknown'.")
            return np.array([-1], dtype=np.int32)

        logger.info(f"Clustering {n} face embeddings  (eps={self.eps}, min_samples={self.min_samples}) …")

        db = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric="cosine",
            algorithm="brute",  # ball_tree doesn't support cosine metric
            n_jobs=-1,              # Use all CPU cores
        )
        labels: np.ndarray = db.fit_predict(embeddings).astype(np.int32)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        logger.info(
            f"Clustering complete: {n_clusters} person cluster(s), "
            f"{n_noise} unmatched face(s) → 'unknown'."
        )
        return labels

    # ──────────────────────────────────────────────────────────────────────────
    def compute_centroids(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """
        Compute the mean embedding (centroid) for each cluster.

        Returns a dict mapping cluster_id → centroid (512-d, L2-normalised).
        Cluster -1 (noise) is excluded.
        """
        centroids: Dict[int, np.ndarray] = {}
        for cluster_id in np.unique(labels):
            if cluster_id == -1:
                continue
            mask = labels == cluster_id
            mean_vec = embeddings[mask].mean(axis=0)
            norm = np.linalg.norm(mean_vec)
            if norm > 1e-6:
                mean_vec = mean_vec / norm
            centroids[int(cluster_id)] = mean_vec
        return centroids

    # ──────────────────────────────────────────────────────────────────────────
    def best_exemplar_indices(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        centroids: Dict[int, np.ndarray],
    ) -> Dict[int, int]:
        """
        For each cluster, find the index of the face embedding closest to the
        cluster centroid — this is the most "representative" face for that person.

        Returns a dict mapping cluster_id → index into *embeddings*.
        """
        best: Dict[int, int] = {}
        for cluster_id, centroid in centroids.items():
            mask = np.where(labels == cluster_id)[0]
            cluster_embs = embeddings[mask]          # (k, 512)
            cosine_sims = cluster_embs @ centroid    # dot product = cosine sim (unit vectors)
            local_best = int(np.argmax(cosine_sims))
            best[cluster_id] = int(mask[local_best])
        return best

    # ──────────────────────────────────────────────────────────────────────────
    def match_centroids(
        self,
        new_centroids: Dict[int, np.ndarray],
        old_centroids: Dict[str, np.ndarray],
        threshold: float = 0.45,
    ) -> Tuple[Dict[int, str], Dict[str, np.ndarray]]:
        """
        Match new cluster centroids to previously known person identities.

        This is what allows persistent naming across multiple runs:
        if centroid A from this run is close to centroid X from a previous run,
        person A inherits X's name.

        Args:
            new_centroids: cluster_id → centroid from current run.
            old_centroids: person_name → centroid from database.
            threshold:     Maximum cosine distance to consider a match.

        Returns:
            (new_id_to_name, unmatched_old_centroids)
        """
        new_id_to_name: Dict[int, str] = {}
        old_names = list(old_centroids.keys())
        old_vecs = np.array(list(old_centroids.values())) if old_centroids else np.empty((0, 512))

        for new_id, new_vec in new_centroids.items():
            if len(old_vecs) == 0:
                break
            sims = old_vecs @ new_vec                    # cosine similarities
            dists = 1.0 - sims                           # cosine distances
            best_idx = int(np.argmin(dists))
            if dists[best_idx] < threshold:
                new_id_to_name[new_id] = old_names[best_idx]

        matched_names = set(new_id_to_name.values())
        unmatched_old = {k: v for k, v in old_centroids.items() if k not in matched_names}
        return new_id_to_name, unmatched_old
