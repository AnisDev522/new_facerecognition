"""
face_engine.py — Core face detection & recognition engine using InsightFace.
"""

import os
import pickle
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis

import config


# ── Cosine similarity helper ─────────────────────────────────────────
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity between two 1-D vectors (range 0..1 for L2-normed)."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ── FaceEngine ───────────────────────────────────────────────────────
class FaceEngine:
    """
    Wrapper around InsightFace FaceAnalysis for detection, embedding
    extraction, known-face loading, and recognition.
    """

    def __init__(self):
        self.app: Optional[FaceAnalysis] = None
        self.known_embeddings: List[np.ndarray] = []   # list of normalised embeddings
        self.known_names: List[str] = []               # parallel list of person names
        self.loaded = False

    # ── 1. Initialise InsightFace ────────────────────────────────────
    def init_model(self) -> None:
        """Initialise the InsightFace FaceAnalysis app."""
        ctx_id = 0 if config.GPU_SUPPORT else -1
        self.app = FaceAnalysis(
            name=config.MODEL_NAME,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ctx_id == 0 else ["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=ctx_id, det_size=config.DET_SIZE)
        print(f"[FaceEngine] Model '{config.MODEL_NAME}' ready (ctx_id={ctx_id}).")

    # ── 2. Detect faces ──────────────────────────────────────────────
    def get_faces(self, image: np.ndarray) -> list:
        """
        Return list of face objects from an OpenCV BGR image.
        Each face has .bbox, .kps, .det_score, .normed_embedding etc.
        """
        if self.app is None:
            raise RuntimeError("Model not initialised. Call init_model() first.")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.app.get(rgb)

    # ── 3. Extract normalised embedding ──────────────────────────────
    def get_embedding(self, face) -> Optional[np.ndarray]:
        """Return a normalised face embedding (or None if unavailable)."""
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            emb = getattr(face, "embedding", None)
            if emb is not None:
                emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb

    # ── 4. Load known embeddings from .pkl ───────────────────────────
    def load_known_embeddings(self, path: str = None) -> None:
        """Load embeddings dict from a pickle file."""
        path = path or config.EMBEDDINGS_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Embeddings file not found: {path}\n"
                "Run 'python register_faces.py' first."
            )

        with open(path, "rb") as f:
            data = pickle.load(f)

        self.known_embeddings = []
        self.known_names = []

        for name, embeddings in data.items():
            for emb in embeddings:
                self.known_embeddings.append(emb / (np.linalg.norm(emb) + 1e-8))
                self.known_names.append(name)

        self.loaded = True
        unique = len(set(self.known_names))
        print(f"[FaceEngine] Loaded {len(self.known_embeddings)} embeddings for {unique} person(s).")

    # ── 5. Recognise a single embedding ──────────────────────────────
    def recognize(
        self, face_embedding: np.ndarray
    ) -> Tuple[str, float]:
        """
        Compare face_embedding against all known embeddings.
        Returns (name, best_score).  Name is "UNKNOWN" if best_score < threshold.
        """
        if not self.loaded or len(self.known_embeddings) == 0:
            return "UNKNOWN", 0.0

        best_name = "UNKNOWN"
        best_score = -1.0

        for emb, name in zip(self.known_embeddings, self.known_names):
            score = cosine_similarity(face_embedding, emb)
            if score > best_score:
                best_score = score
                best_name = name

        if best_score < config.THRESHOLD:
            best_name = "UNKNOWN"

        return best_name, round(best_score, 4)

    # ── 6. Draw results onto image ───────────────────────────────────
    def draw_results(
        self,
        image: np.ndarray,
        results: List[Dict],
    ) -> np.ndarray:
        """
        Draw bounding boxes, names & scores on a copy of `image`.
        `results` is a list of dicts with keys: bbox, name, score.
        """
        canvas = image.copy()
        for r in results:
            x1, y1, x2, y2 = map(int, r["bbox"])
            name = r["name"]
            score = r["score"]

            # colour: green for known, red for UNKNOWN
            color = (0, 255, 0) if name != "UNKNOWN" else (0, 0, 255)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            label = f"{name} ({score:.2f})"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                canvas,
                (x1, y1 - th - 10),
                (x1 + tw, y1),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                canvas,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        return canvas

    # ── 7. Full pipeline for a single image ──────────────────────────
    def process_image(self, image: np.ndarray) -> List[Dict]:
        """Detect → recognise → return list of result dicts."""
        faces = self.get_faces(image)
        results = []
        for face in faces:
            emb = self.get_embedding(face)
            if emb is None:
                continue
            name, score = self.recognize(emb)
            results.append({
                "bbox": face.bbox,
                "name": name,
                "score": score,
            })
        return results
