"""
config.py — Central configuration for the Face Clustering System.

All tunable parameters live here. No magic numbers scattered through the codebase.
"""
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).parent


@dataclass
class Config:
    # ─── Directories ──────────────────────────────────────────────────────────
    input_dir: Path = field(default_factory=lambda: BASE_DIR / "input")
    output_dir: Path = field(default_factory=lambda: BASE_DIR / "output")
    exemplars_dir: Path = field(default_factory=lambda: BASE_DIR / "exemplars")
    db_dir: Path = field(default_factory=lambda: BASE_DIR / ".facedb")

    # ─── Detection Model ──────────────────────────────────────────────────────
    # InsightFace model pack to use.
    #   'buffalo_l' → best accuracy (ArcFace R100, ~99.77% LFW), ~500 MB download
    #   'buffalo_s' → faster / lighter (~100 MB download)
    model_name: str = "buffalo_l"

    # Detection input resolution. Larger = better recall for small/distant faces.
    det_size: tuple = (640, 640)

    # Minimum detection confidence. Lower = more faces found (fewer misses).
    # Range: 0.0–1.0. 0.35 is a good balance for event/party photos.
    det_threshold: float = 0.35

    # Device: -1 = CPU (default), 0 = first CUDA GPU, 1 = second GPU …
    ctx_id: int = -1

    # ─── DBSCAN Clustering ────────────────────────────────────────────────────
    # eps  : cosine-distance threshold for "same person".
    #        Same person → cosine dist ≈ 0.15–0.35
    #        Different   → cosine dist ≈ 0.55–1.0
    #   Tune this if results are wrong:
    #     • Too many folders (over-splitting)  → increase eps (e.g. 0.45)
    #     • Different people in same folder   → decrease eps (e.g. 0.35)
    eps: float = 0.40

    # Minimum face occurrences to form a named person cluster.
    # Faces that appear < min_samples times → "unknown" folder.
    min_samples: int = 2

    # ─── Processing Behaviour ─────────────────────────────────────────────────
    # True  = COPY images to output (safe, originals preserved)
    # False = MOVE images to output (faster, saves disk space)
    copy_mode: bool = True

    # Absolute maximum faces extracted per image (safety guard for crowd shots).
    max_faces_per_image: int = 30

    # Save a representative face crop per cluster to exemplars/ for easy labeling.
    save_face_crops: bool = True

    # ─── Output Naming ────────────────────────────────────────────────────────
    unknown_folder_name: str = "unknown"   # DBSCAN noise points (label == -1)
    no_face_folder_name: str = "no_face"   # Images with zero detected faces
    person_folder_prefix: str = "person_"  # Auto-prefix before cluster ID

    def __post_init__(self) -> None:
        """Coerce all path fields to Path objects after dataclass init."""
        self.input_dir = Path(self.input_dir)
        self.output_dir = Path(self.output_dir)
        self.exemplars_dir = Path(self.exemplars_dir)
        self.db_dir = Path(self.db_dir)
