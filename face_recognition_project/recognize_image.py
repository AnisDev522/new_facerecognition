"""
recognize_image.py — Detect & recognise faces on a single image.
Usage: python recognize_image.py <path_to_image>
"""

import os
import sys

import cv2

import config
from face_engine import FaceEngine


def recognize_image(image_path: str) -> str:
    """
    Process one image: detect, recognise, draw results, save output.
    Returns the path to the output image.
    """
    # ── Validate input ───────────────────────────────────────────────
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image (corrupted / unsupported format): {image_path}")

    # ── Initialise engine + load known embeddings ────────────────────
    engine = FaceEngine()
    engine.init_model()
    engine.load_known_embeddings()

    # ── Process ──────────────────────────────────────────────────────
    results = engine.process_image(img)

    if not results:
        print("⚠️  No faces detected in the image.")
        return ""

    print(f"Detected {len(results)} face(s):")
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['name']}  — score={r['score']:.4f}  bbox={r['bbox']}")

    # ── Draw & save ──────────────────────────────────────────────────
    output = engine.draw_results(img, results)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(config.OUTPUT_DIR, f"{base}_recognized.jpg")
    cv2.imwrite(out_path, output)
    print(f"\n✅ Output saved → {out_path}")

    # ── Show (optional) ──────────────────────────────────────────────
    # Resize to fit screen (max 900 px height) while keeping aspect ratio
    h, w = output.shape[:2]
    max_height = 1800
    if h > max_height:
        scale = max_height / h
        new_w, new_h = int(w * scale), max_height
        output = cv2.resize(output, (new_w, new_h))

    cv2.namedWindow("Face Recognition — Image", cv2.WINDOW_NORMAL)
    cv2.imshow("Face Recognition — Image", output)
    print("Press any key to close the window.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return out_path


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: python {os.path.basename(__file__)} <image_path>")
        print(f"Example: python {os.path.basename(__file__)} test_images/test.jpg")
        sys.exit(1)

    try:
        recognize_image(sys.argv[1])
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
