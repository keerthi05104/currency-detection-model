
from pathlib import Path
import os

DATASET_DIR = Path("dataset/raw")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

print("Recursive dataset inspection started...\n")

if not DATASET_DIR.exists():
    print(f"Dataset folder not found: {DATASET_DIR.resolve()}")

else:
    total_images = 0

    for current_path, folders, files in os.walk(DATASET_DIR):
        current_path = Path(current_path)

        image_files = [
            file for file in files
            if Path(file).suffix.lower() in IMAGE_EXTENSIONS
        ]

        if image_files:
            relative_path = current_path.relative_to(DATASET_DIR)

            print(f"Folder: {relative_path}")
            print(f"Images: {len(image_files)}")
            print("-" * 35)

            total_images += len(image_files)

    print(f"\nTOTAL IMAGES: {total_images}")

    print("\nSample image paths:")

    sample_images = [
        path for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for image_path in sample_images[:10]:
        print(image_path)

    if total_images == 0:
        print("No supported image files found.")
        
print("\nInspection completed.")
