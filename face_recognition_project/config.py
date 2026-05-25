"""
config.py — Central configuration for the Face Recognition project.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(PROJECT_ROOT, "known_faces")
EMBEDDINGS_PATH = os.path.join(PROJECT_ROOT, "embeddings", "face_embeddings.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# ── InsightFace Model ────────────────────────────────────────────────
MODEL_NAME = "buffalo_l"          # InsightFace detection + ArcFace recognition
DET_SIZE = (640, 640)             # Input size for detection
THRESHOLD = 0.35                  # Cosine-similarity threshold (0..1)
                                  #   Lower  → more false-positives
                                  #   Higher → more UNKNOWN

# ── Real-time / Performance ──────────────────────────────────────────
PROCESS_EVERY_N_FRAMES = 5        # Skip N-1 frames for smoother webcam
GPU_SUPPORT = True                # Set to False to force CPU (ctx_id=-1)
