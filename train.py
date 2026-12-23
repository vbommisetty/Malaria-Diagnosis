"""Train a small CNN to tell parasitized red blood cells from healthy ones."""

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

DATA_URL = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
CLASSES = ["Uninfected", "Parasitized"]  # index 1 is the positive class


def download(data_dir):
    """Download and unpack the NIH dataset unless it is already there."""
    root = data_dir / "cell_images"
    if not root.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        archive = data_dir / "cell_images.zip"
        if not archive.exists():
            print("Downloading the dataset (about 350 MB)...")
            partial = archive.with_suffix(".part")
            urllib.request.urlretrieve(DATA_URL, partial)
            partial.rename(archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(data_dir)
    return root


def patient_id(path):
    """The patient prefix, e.g. 'C33P1' in C33P1thinF_IMG_2015..._cell_1.png."""
    match = re.match(r"C\d+P\d+", Path(path).name)
    return match.group() if match else Path(path).stem


def split_by_patient(root, seed=0):
    """Split 70/15/15 by patient, so no patient's cells land in two sets."""
    files = [(str(p), label) for label, name in enumerate(CLASSES)
             for p in sorted((root / name).glob("*.png"))]
    if not files:
        raise SystemExit(f"No images found in {root}")
    patients = sorted({patient_id(path) for path, _ in files})
    np.random.default_rng(seed).shuffle(patients)
    a, b = int(0.7 * len(patients)), int(0.85 * len(patients))
    group = {p: "train" if i < a else "val" if i < b else "test"
             for i, p in enumerate(patients)}
    splits = {"train": [], "val": [], "test": []}
    for path, label in files:
        splits[group[patient_id(path)]].append((path, label))
    return splits


def make_dataset(items, size, batch, shuffle=False, seed=0):
    paths, labels = zip(*items)

    def load(path, label):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        return tf.image.resize(image, (size, size)) / 255.0, label

    data = tf.data.Dataset.from_tensor_slices((list(paths), np.array(labels, "float32")))
    if shuffle:
        data = data.shuffle(len(paths), seed=seed)
    return data.map(load, tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(size):
    """Three convolution blocks and a dense layer, as in the original notebook."""
    model = tf.keras.Sequential([
        layers.Input((size, size, 3)),
        layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.RMSprop(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def score(labels, probabilities):
    labels, predicted = np.asarray(labels).astype(bool), np.asarray(probabilities) >= 0.5
    return {
        "accuracy": float(np.mean(predicted == labels)),
        "sensitivity": float(np.mean(predicted[labels])),
        "specificity": float(np.mean(~predicted[~labels])),
        "test_images": int(len(labels)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    splits = split_by_patient(download(args.data_dir), args.seed)
    print({name: len(items) for name, items in splits.items()})
    train = make_dataset(splits["train"], args.image_size, args.batch_size, True, args.seed)
    val = make_dataset(splits["val"], args.image_size, args.batch_size)
    test = make_dataset(splits["test"], args.image_size, args.batch_size)

    model = build_model(args.image_size)
    stop = tf.keras.callbacks.EarlyStopping("val_loss", patience=3, restore_best_weights=True)
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[stop], verbose=2)

    # The test set is used once, after the validation set has picked the epoch.
    labels = [label for _, label in splits["test"]]
    results = score(labels, model.predict(test, verbose=0).ravel())
    print(json.dumps(results, indent=2))
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    model.save("malaria_cnn.keras")


if __name__ == "__main__":
    main()
