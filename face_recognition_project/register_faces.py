"""
register_faces.py — Scan known_faces/ and build face embeddings.
Usage: python register_faces.py
"""

import os
import pickle
from typing import Dict, List

import cv2
import numpy as np
from tqdm import tqdm

import config
from face_engine import FaceEngine


def find_largest_face(faces: list):
    """Return the face with the largest bounding-box area, or None."""
    if not faces:
        return None
    best = faces[0]
    best_area = 0
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best = f
    return best


def register_faces() -> Dict[str, List[np.ndarray]]:
    """
    Walk known_faces/, detect faces, extract normalised embeddings.
    Returns { "Name": [emb1, emb2, ...], ... }
    """
    engine = FaceEngine()
    engine.init_model()

    known_data: Dict[str, List[np.ndarray]] = {}

    if not os.path.isdir(config.KNOWN_FACES_DIR):
        raise FileNotFoundError(f"known_faces folder not found: {config.KNOWN_FACES_DIR}")

    # Each sub-folder = one person
    person_dirs = [
        d for d in os.listdir(config.KNOWN_FACES_DIR)
        if os.path.isdir(os.path.join(config.KNOWN_FACES_DIR, d))
    ]

    if not person_dirs:
        raise RuntimeError(f"No person folders found inside {config.KNOWN_FACES_DIR}")

    print(f"Found {len(person_dirs)} person(s): {', '.join(person_dirs)}\n")

    for person_name in sorted(person_dirs):
        person_path = os.path.join(config.KNOWN_FACES_DIR, person_name)
        image_files = [
            f for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ]

        if not image_files:
            print(f"  ⚠ '{person_name}' — no images found, skipping.")
            continue

        embeddings: List[np.ndarray] = []
        success = 0

        for img_file in tqdm(image_files, desc=f"  {person_name}", unit="img"):
            img_path = os.path.join(person_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"    ⚠ Cannot read {img_file}, skipping.")
                continue

            try:
                faces = engine.get_faces(img)
            except Exception as exc:
                print(f"    ⚠ Error detecting faces in {img_file}: {exc}")
                continue

            if not faces:
                print(f"    ⚠ No face found in {img_file}, skipping.")
                continue

            face = find_largest_face(faces)
            emb = engine.get_embedding(face)
            if emb is None:
                print(f"    ⚠ No embedding for {img_file}, skipping.")
                continue

            embeddings.append(emb)
            success += 1

        if embeddings:
            known_data[person_name] = embeddings
        print(f"    ✔ {person_name}: {success}/{len(image_files)} images → {len(embeddings)} embedding(s)")

    if not known_data:
        raise RuntimeError("No valid embeddings were generated. Check your images.")

    # Save
    os.makedirs(os.path.dirname(config.EMBEDDINGS_PATH), exist_ok=True)
    with open(config.EMBEDDINGS_PATH, "wb") as f:
        pickle.dump(known_data, f)

    total_emb = sum(len(v) for v in known_data.values())
    print(f"\n✅ Saved {total_emb} embedding(s) for {len(known_data)} person(s) → {config.EMBEDDINGS_PATH}")
    return known_data


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        register_faces()
    except Exception as e:
        print(f"\n❌ Registration failed: {e}")
        exit(1)
