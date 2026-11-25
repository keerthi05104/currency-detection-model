
from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# Project and dataset paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "Indian Currency Dataset"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SAMPLES_PER_CLASS = 3
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


def inspect_dataset():
    if not DATASET_DIR.exists():
        print(f"Dataset not found: {DATASET_DIR}")
        return

    class_folders = sorted(
        [folder for folder in DATASET_DIR.iterdir() if folder.is_dir()],
        key=lambda folder: int(folder.name)
        if folder.name.isdigit() else float("inf")
    )

    samples_by_class = {}

    print("Preparing sample images...\n")

    # Select random images from every denomination
    for folder in class_folders:

        image_files = [
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"₹{folder.name}: {len(image_files)} images")

        if not image_files:
            print("No images found in this class.")
            continue

        samples = random.sample(
            image_files,
            min(SAMPLES_PER_CLASS, len(image_files))
        )

        samples_by_class[folder.name] = samples

    if not samples_by_class:
        print("\nNo images available for visualization.")
        return

    # Create visualization grid
    num_classes = len(samples_by_class)

    fig, axes = plt.subplots(
        num_classes,
        SAMPLES_PER_CLASS,
        figsize=(13, 3.2 * num_classes),
        squeeze=False
    )

    for row, (denomination, images) in enumerate(
        samples_by_class.items()
    ):

        for col in range(SAMPLES_PER_CLASS):

            ax = axes[row, col]
            ax.axis("off")

            if col >= len(images):
                continue

            image_path = images[col]

            try:
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    width, height = image.size

                    ax.imshow(image)

                    ax.set_title(
                        f"{image_path.name}\n{width} x {height}",
                        fontsize=8
                    )

            except Exception as error:
                ax.set_title(f"Unable to load image\n{error}", fontsize=8)

        axes[row, 0].set_ylabel(
            f"₹{denomination}",
            rotation=0,
            labelpad=35,
            fontsize=12
        )

    fig.suptitle(
        "Indian Currency Dataset - Visual Inspection",
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    # Display images
    plt.show()


if __name__ == "__main__":
    inspect_dataset()
