
from pathlib import Path
import json
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT / "dataset" / "raw" / "Indian Currency Dataset"
)

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "currency_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# Exclude ₹2000
CLASS_NAMES = ["10", "20", "50", "100", "200", "500"]

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 20
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ==========================================
# 2. COLLECT DATASET IMAGES
# ==========================================

def collect_images():

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".webp", ".bmp"
    }

    image_paths = []
    image_labels = []

    print("\nCollecting currency images...\n")

    for label, denomination in enumerate(CLASS_NAMES):

        folder = DATASET_DIR / denomination

        if not folder.exists():
            raise FileNotFoundError(
                f"Missing denomination folder: {folder}"
            )

        files = [
            path for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in image_extensions
        ]

        if not files:
            raise ValueError(
                f"No images found for ₹{denomination}"
            )

        print(f"₹{denomination}: {len(files)} images")

        image_paths.extend(str(path) for path in files)
        image_labels.extend([label] * len(files))

    print(f"\nTotal selected images: {len(image_paths)}")

    return image_paths, image_labels


# ==========================================
# 3. SPLIT DATASET
# ==========================================

def split_dataset(image_paths, image_labels):

    train_paths = []
    train_labels = []

    val_paths = []
    val_labels = []

    test_paths = []
    test_labels = []

    rng = random.Random(SEED)

    for class_id, denomination in enumerate(CLASS_NAMES):

        class_samples = [
            path
            for path, label in zip(image_paths, image_labels)
            if label == class_id
        ]

        rng.shuffle(class_samples)

        total = len(class_samples)

        train_end = int(total * 0.70)
        val_end = train_end + int(total * 0.15)

        train_samples = class_samples[:train_end]
        val_samples = class_samples[train_end:val_end]
        test_samples = class_samples[val_end:]

        train_paths.extend(train_samples)
        train_labels.extend([class_id] * len(train_samples))

        val_paths.extend(val_samples)
        val_labels.extend([class_id] * len(val_samples))

        test_paths.extend(test_samples)
        test_labels.extend([class_id] * len(test_samples))

        print(
            f"₹{denomination} -> "
            f"Train: {len(train_samples)}, "
            f"Validation: {len(val_samples)}, "
            f"Test: {len(test_samples)}"
        )

    return (
        (train_paths, train_labels),
        (val_paths, val_labels),
        (test_paths, test_labels)
    )


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    return image, label


def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# ==========================================
# 5. BUILD MOBILENETV2 MODEL
# ==========================================

def build_model():

    # Load pretrained MobileNetV2
    base_model = keras.applications.MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    inputs = keras.Input(shape=(160, 160, 3))

    # Data augmentation
    x = layers.RandomRotation(0.04)(inputs)
    x = layers.RandomZoom(0.10)(x)

    # Convert pixel values from 0-255 to -1 to 1
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    # Extract visual features
    x = base_model(x, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(
        len(CLASS_NAMES),
        activation="softmax"
    )(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# 6. TRAIN MODEL
# ==========================================

def train_model():

    print("\nTensorFlow version:", tf.__version__)

    print("\nAvailable devices:")
    print(tf.config.list_physical_devices())

    image_paths, image_labels = collect_images()

    (
        (train_paths, train_labels),
        (val_paths, val_labels),
        (test_paths, test_labels)
    ) = split_dataset(image_paths, image_labels)

    print("\nDataset split:")
    print("Training:", len(train_paths))
    print("Validation:", len(val_paths))
    print("Testing:", len(test_paths))

    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_dataset(
        val_paths,
        val_labels
    )

    test_ds = create_dataset(
        test_paths,
        test_labels
    )

    print("\nBuilding MobileNetV2 model...")

    model = build_model()

    model.summary()

    callbacks = [

        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]

    print("\nStarting model training...\n")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Load the best validation checkpoint
    best_model = keras.models.load_model(MODEL_PATH)

    print("\nEvaluating on unseen test data...")

    test_loss, test_accuracy = best_model.evaluate(test_ds)

    print("\n========== TEST RESULTS ==========")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Save denomination mapping
    with open(CLASS_NAMES_PATH, "w") as file:
        json.dump(CLASS_NAMES, file, indent=4)

    print("\nModel saved:", MODEL_PATH)
    print("Class mapping saved:", CLASS_NAMES_PATH)

    return history


# ==========================================
# 7. EXECUTION
# ==========================================

if __name__ == "__main__":
    train_model()
