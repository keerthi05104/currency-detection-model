
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "raw"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Image configuration
IMAGE_SIZE = (128, 128)
CHANNELS = 3

# Training configuration
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001

# Reproducibility
SEED = 42

# Dataset split
VALIDATION_SPLIT = 0.20
TEST_SPLIT = 0.10
