# Face Clustering System — Setup & Usage

> **Google-Photos-grade** face clustering.  
> Uses **ArcFace** (InsightFace buffalo_l) for recognition and **DBSCAN** for clustering.  
> Detects **every face** in every photo — group photos appear in all relevant person folders.

---

## 1. Installation

```bash
# Create and activate venv (one-time)
python -m venv venv
.\venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

> **First run** downloads the ArcFace model (~500 MB) to `~/.insightface/models/`.  
> GPU users: replace `onnxruntime` with `onnxruntime-gpu` in requirements.txt.

---

## 2. Add Your Photos

Place all images into the **`input/`** folder.  
Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`

---

## 3. Run

```bash
# Standard run (CPU, copy mode — originals preserved)
python main.py

# Strict matching (more person folders, less chance of mixing)
python main.py --eps 0.35

# Loose matching (fewer folders, good for small datasets)
python main.py --eps 0.45

# Move files instead of copying (faster, saves disk space)
python main.py --move

# Use GPU (CUDA) for faster detection
python main.py --gpu

# Re-process everything from scratch
python main.py --reset

# Full list of options
python main.py --help
```

---

## 4. Results

| Folder | Contents |
|---|---|
| `output/person_0/`, `person_1/` … | Photos grouped by person |
| `output/unknown/` | Faces that didn't cluster (appeared < 2 times) |
| `output/no_face/` | Images where no face was detected |
| `exemplars/` | Best face crop per person — use to identify who is who |
| `.facedb/` | Internal database (don't delete unless using `--reset`) |

---

## 5. Label People

1. Open `exemplars/` — each `.jpg` shows the most representative face for that cluster.
2. Rename the corresponding `output/person_N/` folder to the person's name (e.g., `Raj`).
3. Run again with new photos — the system will remember which cluster is "Raj" automatically.

---

## 6. Tuning Guide

| Problem | Fix |
|---|---|
| Different people in the same folder | Lower `--eps` (try `0.35`) |
| Same person split across multiple folders | Raise `--eps` (try `0.45`) |
| Too many people in `unknown/` | Lower `--min-samples` to `1` |
| Faces missed in group photos | Lower `--det-threshold` to `0.25` |

---

## 7. Project Structure

```
face-clustering-system/
├── main.py                  # CLI entry point
├── config.py                # All tunable parameters
├── requirements.txt
├── core/
│   ├── detector.py          # InsightFace: RetinaFace + ArcFace
│   ├── clusterer.py         # DBSCAN with cosine distance
│   └── database.py          # Persistent embedding store
├── pipeline/
│   └── processor.py         # 4-phase orchestration pipeline
├── utils/
│   ├── file_ops.py          # Safe copy/move helpers
│   └── logger.py            # Loguru setup
├── input/                   # ← put your photos here
├── output/                  # ← sorted results appear here
├── exemplars/               # ← representative face crops
└── .facedb/                 # Internal database (auto-managed)
```
