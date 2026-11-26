"""
Train Accuracy: 0.9996 | Train Loss: 0.0332
Val Accuracy:   0.9907 | Val Loss:   0.0508
Test Accuracy:  0.9935 | Test Loss:  0.0506
Sklearn Test Accuracy: 0.9935
"""

import os
import json
import pickle
import random
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models, regularizers


# =========================
# CONFIG
# =========================

DATA_PATH = "dataset"
MODEL_PATH = "static/model"
os.makedirs(MODEL_PATH, exist_ok=True)

# Important: keep this explicit so the word model does NOT accidentally train on dataset/alphabet.
GESTURE_LABELS = [
    "HELLO", "GOODBYE", "THANK_YOU", "GOOD", "BAD", "LOVE", "WAIT", "SORRY",
    "PLEASE", "HELP", "WATER", "FOOD", "SLEEP", "BATHROOM", "PAIN", "I", "NEED",
    "NO_HAND"
]

SEED = 42
INPUT_DIM = 63

# More honest for webcam datasets collected in sequences.
# "block" = keeps consecutive samples together more than random split.
# "random" = classic random split, usually gives higher but less honest accuracy.
SPLIT_STRATEGY = "block"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Training augmentation only. Increase to 3 if you have little data.
AUGMENT_COPIES = 2

# If you want to limit samples per class, set an integer, e.g. 800.
MAX_SAMPLES_PER_CLASS = None

# To keep labels balanced, you can cap every class to the smallest class count.
# Usually keep False unless one class has far more samples than the others.
BALANCE_TO_MIN_CLASS = False


# =========================
# SEED
# =========================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# =========================
# HELPERS
# =========================

def numeric_sort_key(path: Path):
    """Sort 2.npy before 10.npy when possible."""
    stem = path.stem
    if stem.isdigit():
        return int(stem)
    return stem


def load_sample(path: Path):
    try:
        arr = np.load(path).astype(np.float32).reshape(-1)
        if arr.shape[0] != INPUT_DIM:
            return None
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            return None
        return arr
    except Exception:
        return None


def load_dataset_by_class():
    print("📂 Loading gesture dataset...")

    class_data = {}
    missing_labels = []

    for class_idx, label in enumerate(GESTURE_LABELS):
        folder = Path(DATA_PATH) / label
        if not folder.exists():
            missing_labels.append(label)
            print(f"   ⚠️ Missing folder: {folder}")
            continue

        files = sorted(folder.glob("*.npy"), key=numeric_sort_key)

        if MAX_SAMPLES_PER_CLASS is not None and len(files) > MAX_SAMPLES_PER_CLASS:
            rng = np.random.default_rng(SEED)
            files = list(rng.choice(files, size=MAX_SAMPLES_PER_CLASS, replace=False))
            files = sorted(files, key=numeric_sort_key)

        samples = []
        skipped = 0
        for file_path in files:
            sample = load_sample(file_path)
            if sample is None:
                skipped += 1
                continue
            samples.append((sample, class_idx, str(file_path)))

        class_data[class_idx] = samples
        print(f"   {label}: valid={len(samples)}, skipped={skipped}")

    if missing_labels:
        raise RuntimeError(f"Missing required label folders: {missing_labels}")

    counts = {idx: len(items) for idx, items in class_data.items()}
    if any(count < 5 for count in counts.values()):
        raise RuntimeError("Each class should have at least 5 valid samples. Collect more data first.")

    if BALANCE_TO_MIN_CLASS:
        min_count = min(counts.values())
        print(f"\n⚖️ Balancing all classes to {min_count} samples each")
        rng = np.random.default_rng(SEED)
        for idx, items in class_data.items():
            if len(items) > min_count:
                selected = rng.choice(len(items), size=min_count, replace=False)
                class_data[idx] = [items[i] for i in sorted(selected)]

    print("\n📊 Class distribution:")
    for idx, label in enumerate(GESTURE_LABELS):
        print(f"   {label}: {len(class_data[idx])}")

    return class_data


# =========================
# SPLITTING
# =========================

def split_class_samples(samples):
    """
    Returns train, val, test lists for one class.
    In block mode, samples stay in sorted order, which gives a more honest check
    when the dataset was collected as continuous webcam frames.
    """
    n = len(samples)

    if SPLIT_STRATEGY == "random":
        rng = np.random.default_rng(SEED)
        indices = np.arange(n)
        rng.shuffle(indices)
        samples = [samples[i] for i in indices]

    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    # Make sure each split gets at least 1 sample when possible.
    train = samples[:train_end]
    val = samples[train_end:val_end]
    test = samples[val_end:]

    if len(val) == 0 or len(test) == 0:
        raise RuntimeError("Not enough samples per class for train/val/test split.")

    return train, val, test


def build_splits(class_data):
    train_items, val_items, test_items = [], [], []

    for class_idx, samples in class_data.items():
        tr, va, te = split_class_samples(samples)
        train_items.extend(tr)
        val_items.extend(va)
        test_items.extend(te)

    # Shuffle final training order only.
    rng = np.random.default_rng(SEED)
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)

    def unpack(items):
        X = np.array([item[0] for item in items], dtype=np.float32)
        y = np.array([item[1] for item in items], dtype=np.int32)
        paths = [item[2] for item in items]
        return X, y, paths

    X_train, y_train, train_paths = unpack(train_items)
    X_val, y_val, val_paths = unpack(val_items)
    X_test, y_test, test_paths = unpack(test_items)

    print("\n📊 Split sizes:")
    print(f"   Train: {X_train.shape[0]}")
    print(f"   Val:   {X_val.shape[0]}")
    print(f"   Test:  {X_test.shape[0]}")

    return X_train, y_train, X_val, y_val, X_test, y_test


# =========================
# LEAKAGE CHECK
# =========================

def check_duplicate_overlap(X_train, X_val, X_test):
    def fingerprints(X):
        return set(tuple(row) for row in np.round(X, decimals=5))

    train_fp = fingerprints(X_train)
    val_fp = fingerprints(X_val)
    test_fp = fingerprints(X_test)

    tv = len(train_fp.intersection(val_fp))
    tt = len(train_fp.intersection(test_fp))
    vt = len(val_fp.intersection(test_fp))

    if tv or tt or vt:
        print("\n⚠️ Possible data leakage / repeated samples detected:")
        print(f"   Train-Val duplicates:  {tv}")
        print(f"   Train-Test duplicates: {tt}")
        print(f"   Val-Test duplicates:   {vt}")
        print("   If these numbers are high, your accuracy can look better than real life.")


# =========================
# AUGMENTATION
# =========================

def augment_landmarks(X, y, copies=AUGMENT_COPIES):
    """
    Augment only the training set.
    Input: 63 landmarks = 21 * (x,y,z)
    Adds small scale, shift, noise, and occasional horizontal flip.
    """
    if copies <= 0:
        return X, y

    print(f"\n🔁 Applying training-only augmentation: {copies} copies")

    X_all = [X]
    y_all = [y]
    n = X.shape[0]

    no_hand_idx = GESTURE_LABELS.index("NO_HAND") if "NO_HAND" in GESTURE_LABELS else None

    for _ in range(copies):
        landmarks = X.reshape(-1, 21, 3).copy()
        labels = y.copy()

        # Do not distort pure NO_HAND zero samples too much.
        augment_mask = np.ones(n, dtype=bool)
        if no_hand_idx is not None:
            augment_mask = labels != no_hand_idx

        # Scale around wrist landmark
        wrist = landmarks[:, 0:1, :]
        scale = np.random.normal(1.0, 0.045, size=(n, 1, 1)).astype(np.float32)
        landmarks[augment_mask] = wrist[augment_mask] + (landmarks[augment_mask] - wrist[augment_mask]) * scale[augment_mask]

        # Translation x/y
        shift_xy = np.random.normal(0.0, 0.018, size=(n, 1, 2)).astype(np.float32)
        landmarks[augment_mask, :, 0:2] += shift_xy[augment_mask]

        # Noise x/y/z
        noise = np.random.normal(0.0, 0.007, size=landmarks.shape).astype(np.float32)
        landmarks[augment_mask] += noise[augment_mask]

        # Small z scaling
        z_scale = np.random.normal(1.0, 0.08, size=(n, 1)).astype(np.float32)
        landmarks[augment_mask, :, 2] *= z_scale[augment_mask]

        # Clip normalized x/y
        landmarks[:, :, 0] = np.clip(landmarks[:, :, 0], 0.0, 1.0)
        landmarks[:, :, 1] = np.clip(landmarks[:, :, 1], 0.0, 1.0)

        X_aug = landmarks.reshape(-1, INPUT_DIM).astype(np.float32)
        X_all.append(X_aug)
        y_all.append(labels)

    X_final = np.concatenate(X_all, axis=0)
    y_final = np.concatenate(y_all, axis=0)

    print(f"   Before augmentation: {X.shape[0]}")
    print(f"   After augmentation:  {X_final.shape[0]}")

    return X_final, y_final


# =========================
# MODEL
# =========================

def create_model(num_classes):
    l2 = regularizers.l2(0.001)

    model = models.Sequential([
        layers.Input(shape=(INPUT_DIM,)),

        layers.Dense(160, activation="relu", kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Dropout(0.35),

        layers.Dense(96, activation="relu", kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Dropout(0.30),

        layers.Dense(64, activation="relu", kernel_regularizer=l2),
        layers.BatchNormalization(),
        layers.Dropout(0.25),

        layers.Dense(32, activation="relu", kernel_regularizer=l2),
        layers.Dropout(0.15),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# =========================
# OUTPUTS
# =========================

def save_training_plot(history):
    path = os.path.join(MODEL_PATH, "gesture_training_history.png")
    try:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(history.history["accuracy"], label="Train Accuracy")
        plt.plot(history.history["val_accuracy"], label="Val Accuracy")
        plt.title("Gesture Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(history.history["loss"], label="Train Loss")
        plt.plot(history.history["val_loss"], label="Val Loss")
        plt.title("Gesture Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        print(f"✅ Training plot saved: {path}")
    except Exception as e:
        print(f"⚠️ Could not save training plot: {e}")


def save_confusion_matrix(y_true, y_pred):
    path = os.path.join(MODEL_PATH, "gesture_confusion_matrix.png")
    try:
        cm = confusion_matrix(y_true, y_pred)
        labels = GESTURE_LABELS

        plt.figure(figsize=(12, 10))
        plt.imshow(cm, interpolation="nearest")
        plt.title("Confusion Matrix - Gesture Model")
        plt.colorbar()

        ticks = np.arange(len(labels))
        plt.xticks(ticks, labels, rotation=90)
        plt.yticks(ticks, labels)

        threshold = cm.max() / 2.0 if cm.max() > 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                plt.text(
                    j, i, str(value),
                    ha="center", va="center",
                    color="white" if value > threshold else "black",
                    fontsize=7
                )

        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        print(f"✅ Confusion matrix saved: {path}")
    except Exception as e:
        print(f"⚠️ Could not save confusion matrix: {e}")


# =========================
# TRAIN
# =========================

def train():
    set_seed(SEED)

    class_data = load_dataset_by_class()
    X_train, y_train, X_val, y_val, X_test, y_test = build_splits(class_data)
    check_duplicate_overlap(X_train, X_val, X_test)

    # Augment train only
    X_train_aug, y_train_aug = augment_landmarks(X_train, y_train, AUGMENT_COPIES)

    # Fit scaler on training only
    print("\n🔄 Fitting scaler on training data only...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Label maps
    label_map = {label: idx for idx, label in enumerate(GESTURE_LABELS)}
    reverse_map = {idx: label for label, idx in label_map.items()}

    # Balanced class weights
    classes = np.arange(len(GESTURE_LABELS))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train_aug
    )
    class_weights = {int(i): float(w) for i, w in zip(classes, weights)}

    print("\n🏗️ Building model...")
    model = create_model(num_classes=len(GESTURE_LABELS))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=14,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print("\n⏳ Training...")
    history = model.fit(
        X_train_scaled,
        y_train_aug,
        validation_data=(X_val_scaled, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    print("\n📈 Evaluating...")
    train_loss, train_acc = model.evaluate(X_train_scaled, y_train_aug, verbose=0)
    val_loss, val_acc = model.evaluate(X_val_scaled, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)

    y_pred_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    sklearn_acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 70)
    print("✅ Final Metrics")
    print("=" * 70)
    print(f"Train Accuracy: {train_acc:.4f} | Train Loss: {train_loss:.4f}")
    print(f"Val Accuracy:   {val_acc:.4f} | Val Loss:   {val_loss:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f} | Test Loss:  {test_loss:.4f}")
    print(f"Sklearn Test Accuracy: {sklearn_acc:.4f}")

    train_val_gap = train_acc - val_acc
    train_test_gap = train_acc - test_acc
    print("\n🔎 Overfitting / Real-world Check:")
    print(f"Train - Val gap:  {train_val_gap:.4f}")
    print(f"Train - Test gap: {train_test_gap:.4f}")

    if train_val_gap > 0.08 or train_test_gap > 0.08:
        print("⚠️ Overfitting likely. Collect more varied real webcam data and/or increase dropout.")
    elif test_acc > 0.995 and val_acc > 0.995:
        print("⚠️ Accuracy is extremely high. This can happen when samples are too similar.")
        print("   The real test is live webcam testing with different lighting, distance, and hand positions.")
    else:
        print("✅ No obvious overfitting from these metrics.")

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        y_pred,
        target_names=GESTURE_LABELS,
        digits=4
    )
    print(report)

    # Save report
    report_path = os.path.join(MODEL_PATH, "gesture_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Gesture Model Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Split strategy: {SPLIT_STRATEGY}\n")
        f.write(f"Train Accuracy: {train_acc:.4f}\n")
        f.write(f"Val Accuracy:   {val_acc:.4f}\n")
        f.write(f"Test Accuracy:  {test_acc:.4f}\n")
        f.write(f"Train-Val Gap:  {train_val_gap:.4f}\n")
        f.write(f"Train-Test Gap: {train_test_gap:.4f}\n\n")
        f.write(report)
    print(f"✅ Report saved: {report_path}")

    # Save runtime files expected by app.py
    model_path = os.path.join(MODEL_PATH, "gesture_model.keras")
    scaler_path = os.path.join(MODEL_PATH, "scaler_v2.pkl")
    label_map_path = os.path.join(MODEL_PATH, "label_map_v2.json")

    print("\n💾 Saving runtime artifacts...")
    model.save(model_path)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(reverse_map, f, indent=2, ensure_ascii=False)

    print(f"✅ Model saved:     {model_path}")
    print(f"✅ Scaler saved:    {scaler_path}")
    print(f"✅ Label map saved: {label_map_path}")

    save_training_plot(history)
    save_confusion_matrix(y_test, y_pred)

    print("\n🎉 Training completed successfully!")


if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
