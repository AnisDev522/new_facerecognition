"""
recognize_webcam.py — Real-time face recognition via webcam.
Usage: python recognize_webcam.py
"""

import time

import cv2

import config
from face_engine import FaceEngine


def recognize_webcam(camera_id: int = 0) -> None:
    """
    Open webcam, detect & recognise faces in real time.
    Press 'q' to quit.
    """
    # ── Initialise engine + load known embeddings ────────────────────
    engine = FaceEngine()
    engine.init_model()
    engine.load_known_embeddings()

    # ── Open camera ──────────────────────────────────────────────────
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam (id={camera_id}).")

    # Set a larger window from the start
    cv2.namedWindow("Face Recognition — Webcam", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Face Recognition — Webcam", 960, 720)

    print("🎥 Webcam started. Press 'q' to quit.")
    print(f"   Processing every {config.PROCESS_EVERY_N_FRAMES} frame(s).")

    frame_count = 0
    results_cache = []       # keep last results so display is smooth
    fps_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Failed to grab frame.")
            break

        frame_count += 1

        # ── Run detection every N frames ─────────────────────────────
        if frame_count % config.PROCESS_EVERY_N_FRAMES == 1:
            results_cache = engine.process_image(frame)

        # ── Draw cached results ──────────────────────────────────────
        display = engine.draw_results(frame, results_cache) if results_cache else frame

        # ── FPS counter ──────────────────────────────────────────────
        now = time.time()
        fps = 1.0 / (now - fps_time + 1e-8)
        fps_time = now
        cv2.putText(
            display, f"FPS: {fps:.1f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )

        cv2.imshow("Face Recognition — Webcam", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🛑 Webcam stopped.")


# ── CLI entry point ──────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        recognize_webcam()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        exit(1)
