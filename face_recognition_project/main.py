"""
main.py — Interactive menu for the Face Recognition project.
Usage: python main.py
"""

import os
import sys

# Add project root to path so sub-scripts can import config / face_engine
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def show_menu() -> str:
    """Print menu and return user choice."""
    print("\n" + "=" * 50)
    print("   Face Recognition — InsightFace + ArcFace")
    print("=" * 50)
    print("  1. Register faces (build embeddings)")
    print("  2. Recognize from image")
    print("  3. Recognize from webcam (real-time)")
    print("  0. Exit")
    print("-" * 50)
    return input("  Enter choice: ").strip()


def main():
    while True:
        choice = show_menu()

        if choice == "1":
            print("\n▶ Running register_faces.py ...\n")
            from register_faces import register_faces
            try:
                register_faces()
            except Exception as e:
                print(f"❌ {e}")

        elif choice == "2":
            img_path = input("  Enter image path: ").strip()
            if not img_path:
                print("⚠️  No path entered.")
                continue
            print(f"\n▶ Recognizing faces in '{img_path}' ...\n")
            from recognize_image import recognize_image
            try:
                recognize_image(img_path)
            except Exception as e:
                print(f"❌ {e}")

        elif choice == "3":
            print("\n▶ Starting webcam recognition ...\n")
            from recognize_webcam import recognize_webcam
            try:
                recognize_webcam()
            except Exception as e:
                print(f"❌ {e}")

        elif choice == "0":
            print("\n👋 Goodbye!")
            break

        else:
            print("\n⚠️  Invalid choice. Please enter 0-3.")


if __name__ == "__main__":
    main()
