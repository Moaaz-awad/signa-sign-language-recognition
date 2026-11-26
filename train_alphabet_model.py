"""

   Samples: 34451
   Features: 63
   Classes: 27
   Split sizes:
   Train: 24115
   Val:   5168
   Test:  5168
   Train Accuracy: 0.9966 | Train Loss: 0.0458
Val Accuracy:   0.9915 | Val Loss:   0.0686
Test Accuracy:  0.9930 | Test Loss:  0.0694
Sklearn Test Accuracy: 0.9930
           
"""

import os
import json
import pickle
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import layers, models, regularizers


# =========================
# CONFIG
# =========================

DATASET_DIR = "dataset/alphabet"
MODEL_DIR = "static/model"

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPACE"]

SEED = 42

TEST_SIZE = 0.15
VAL_SIZE = 0.15

EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 0.001

# Augmentation copies for training set only.
# 2 means: original train + 2 noisy versions.
AUGMENT_COPIES = 2

# لو عندك داتا ضخمة جدًا وعايز تحدد عدد معين من كل حرف، حط رقم هنا.
# مثال: MAX_SAMPLES_PER_CLASS = 1200
# لو عايز يستخدم كل الداتا سيبه None.
MAX_SAMPLES_PER_CLASS = None

os.makedirs(MODEL_DIR, exist_ok=True)


# =========================
# REPRODUCIBILITY
# =========================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# =========================
# DATA LOADING
# =========================

def load_alphabet_dataset():
    print("📂 Loading alphabet dataset...")

    X = []
    y = []
    file_paths = []
    label_map = {}

    for idx, letter in enumerate(ALPHABET):
        label_map[idx] = letter

        letter_dir = Path(DATASET_DIR) / letter

        if not letter_dir.exists():
            print(f"   ⚠️ Missing folder: {letter_dir}")
            continue

        npy_files = sorted(letter_dir.glob("*.npy"))

        if MAX_SAMPLES_PER_CLASS is not None and len(npy_files) > MAX_SAMPLES_PER_CLASS:
            rng = np.random.default_rng(SEED)
            npy_files = list(rng.choice(npy_files, size=MAX_SAMPLES_PER_CLASS, replace=False))
            npy_files = sorted(npy_files)

        valid_count = 0
        skipped_count = 0

        for npy_file in npy_files:
            try:
                data = np.load(npy_file).astype(np.float32)

                # Accept shape (63,), (1,63), or anything that can become 63
                data = data.reshape(-1)

                if data.shape[0] != 63:
                    skipped_count += 1
                    continue

                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    skipped_count += 1
                    continue

                X.append(data)
                y.append(idx)
                file_paths.append(str(npy_file))
                valid_count += 1

            except Exception:
                skipped_count += 1

        print(f"   {letter}: valid={valid_count}, skipped={skipped_count}")

    if len(X) == 0:
        raise RuntimeError("No valid .npy samples found in dataset/alphabet!")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print("\n✅ Dataset loaded")
    print(f"   Samples: {X.shape[0]}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Classes: {len(ALPHABET)}")

    print("\n📊 Class distribution:")
    counts = Counter(y)
    for idx in range(len(ALPHABET)):
        print(f"   {label_map[idx]}: {counts.get(idx, 0)}")

    min_count = min(counts.values())
    if min_count < 10:
        print("\n⚠️ WARNING: Some classes have fewer than 10 samples. Training may be unstable.")

    if len(counts) != len(ALPHABET):
        missing = [label_map[i] for i in range(len(ALPHABET)) if i not in counts]
        raise RuntimeError(f"Missing classes in dataset: {missing}")

    if min_count < 3:
        raise RuntimeError("Each class needs at least 3 samples for train/val/test split.")

    return X, y, label_map, file_paths


# =========================
# AUGMENTATION
# =========================

def augment_landmarks(X, y, copies=AUGMENT_COPIES):
    """
    Simple landmark augmentation for training only.
    Adds small shift, scale, and noise to improve generalization.
    X shape: (n_samples, 63)
    """

    if copies <= 0:
        return X, y

    print(f"\n🔁 Applying landmark augmentation: {copies} copies")

    X_all = [X]
    y_all = [y]

    n = X.shape[0]

    for _ in range(copies):
        landmarks = X.reshape(-1, 21, 3).copy()

        # Small scale around wrist landmark
        wrist = landmarks[:, 0:1, :]
        scale = np.random.normal(loc=1.0, scale=0.04, size=(n, 1, 1)).astype(np.float32)
        landmarks = wrist + (landmarks - wrist) * scale

        # Small x/y translation
        shift_xy = np.random.normal(loc=0.0, scale=0.015, size=(n, 1, 2)).astype(np.float32)
        landmarks[:, :, 0:2] += shift_xy

        # Small xyz noise
        noise = np.random.normal(loc=0.0, scale=0.006, size=landmarks.shape).astype(np.float32)
        landmarks += noise

        # Keep x/y in valid normalized range
        landmarks[:, :, 0] = np.clip(landmarks[:, :, 0], 0.0, 1.0)
        landmarks[:, :, 1] = np.clip(landmarks[:, :, 1], 0.0, 1.0)

        X_aug = landmarks.reshape(-1, 63).astype(np.float32)

        X_all.append(X_aug)
        y_all.append(y.copy())

    X_final = np.concatenate(X_all, axis=0)
    y_final = np.concatenate(y_all, axis=0)

    print(f"   Before augmentation: {X.shape[0]} samples")
    print(f"   After augmentation:  {X_final.shape[0]} samples")

    return X_final, y_final


# =========================
# DUPLICATE CHECK
# =========================

def check_exact_overlap(X_train, X_val, X_test):
    """
    Checks exact/near-exact duplicate landmarks after rounding.
    If duplicates exist across train/val/test, accuracy can look fake-high.
    """

    def fingerprints(X):
        return set(tuple(row) for row in np.round(X, decimals=5))

    train_fp = fingerprints(X_train)
    val_fp = fingerprints(X_val)
    test_fp = fingerprints(X_test)

    train_val_overlap = len(train_fp.intersection(val_fp))
    train_test_overlap = len(train_fp.intersection(test_fp))
    val_test_overlap = len(val_fp.intersection(test_fp))

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("\n⚠️ POSSIBLE DATA LEAKAGE WARNING:")
        print(f"   Exact/near duplicate Train-Val samples:  {train_val_overlap}")
        print(f"   Exact/near duplicate Train-Test samples: {train_test_overlap}")
        print(f"   Exact/near duplicate Val-Test samples:   {val_test_overlap}")
        print("   لو الأرقام هنا كبيرة، الـ accuracy ممكن تطلع عالية زيادة عن الحقيقي.")


# =========================
# MODEL
# =========================

def create_model(input_dim, num_classes):
    l2 = regularizers.l2(0.001)

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(128, activation="relu", kernel_regularizer=l2),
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
# PLOTS
# =========================

def save_training_plot(history):
    plot_path = os.path.join(MODEL_DIR, "alphabet_training_history.png")

    try:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(history.history["accuracy"], label="Train Accuracy")
        plt.plot(history.history["val_accuracy"], label="Val Accuracy")
        plt.title("Alphabet Model Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(history.history["loss"], label="Train Loss")
        plt.plot(history.history["val_loss"], label="Val Loss")
        plt.title("Alphabet Model Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig(plot_path, dpi=160)
        plt.close()

        print(f"✅ Training plot saved: {plot_path}")

    except Exception as e:
        print(f"⚠️ Could not save training plot: {e}")


def save_confusion_matrix(y_true, y_pred, label_map):
    cm_path = os.path.join(MODEL_DIR, "alphabet_confusion_matrix.png")

    try:
        labels = [label_map[i] for i in range(len(label_map))]
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(14, 12))
        plt.imshow(cm, interpolation="nearest")
        plt.title("Confusion Matrix - Alphabet Model")
        plt.colorbar()

        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=90)
        plt.yticks(tick_marks, labels)

        threshold = cm.max() / 2.0 if cm.max() > 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                plt.text(
                    j, i, str(value),
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                    fontsize=7
                )

        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=160)
        plt.close()

        print(f"✅ Confusion matrix saved: {cm_path}")

    except Exception as e:
        print(f"⚠️ Could not save confusion matrix: {e}")


# =========================
# TRAINING
# =========================

def train_model(X, y, label_map):
    print("\n" + "=" * 70)
    print("🎓 Training Improved Alphabet Recognition Model")
    print("=" * 70)

    # First split: train vs temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=SEED,
        stratify=y
    )

    # Second split: validation vs test
    relative_test_size = TEST_SIZE / (VAL_SIZE + TEST_SIZE)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=SEED,
        stratify=y_temp
    )

    print("\n📊 Split sizes:")
    print(f"   Train: {X_train.shape[0]}")
    print(f"   Val:   {X_val.shape[0]}")
    print(f"   Test:  {X_test.shape[0]}")

    check_exact_overlap(X_train, X_val, X_test)

    # Augment training only
    X_train_aug, y_train_aug = augment_landmarks(X_train, y_train, copies=AUGMENT_COPIES)

    # Scale data: fit scaler on training only
    print("\n🔄 Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_aug)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    input_dim = X_train_scaled.shape[1]
    num_classes = len(label_map)

    print("\n🏗️ Building model...")
    print(f"   Input dimension: {input_dim}")
    print(f"   Output classes:  {num_classes}")

    model = create_model(input_dim, num_classes)
    model.summary()

    # Class weights help if SPACE or any class has fewer samples
    class_weights_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=y_train_aug
    )
    class_weights = {i: float(w) for i, w in enumerate(class_weights_array)}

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

    print("\n⏳ Training model...")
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

    # Evaluation
    print("\n📈 Evaluating final model...")

    train_loss, train_acc = model.evaluate(X_train_scaled, y_train_aug, verbose=0)
    val_loss, val_acc = model.evaluate(X_val_scaled, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)

    y_pred_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    sklearn_test_acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 70)
    print("✅ Final Metrics")
    print("=" * 70)
    print(f"Train Accuracy: {train_acc:.4f} | Train Loss: {train_loss:.4f}")
    print(f"Val Accuracy:   {val_acc:.4f} | Val Loss:   {val_loss:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f} | Test Loss:  {test_loss:.4f}")
    print(f"Sklearn Test Accuracy: {sklearn_test_acc:.4f}")

    overfit_gap_val = train_acc - val_acc
    overfit_gap_test = train_acc - test_acc

    print("\n🔎 Overfitting Check:")
    print(f"Train - Val gap:  {overfit_gap_val:.4f}")
    print(f"Train - Test gap: {overfit_gap_test:.4f}")

    if overfit_gap_val > 0.08 or overfit_gap_test > 0.08:
        print("⚠️ WARNING: واضح إن فيه overfitting. زوّد داتا حقيقية أو قلل EPOCHS/AUGMENT أو زوّد Dropout.")
    elif test_acc > 0.995 and val_acc > 0.995:
        print("⚠️ NOTE: الـ accuracy عالية جدًا. ده ممكن يكون ممتاز، أو ممكن يكون بسبب تشابه شديد بين train/test.")
        print("   أهم اختبار حقيقي: جرّبه Live من الكاميرا على إيدك وفي إضاءة مختلفة.")
    else:
        print("✅ No obvious overfitting from the split metrics.")

    print("\nClassification Report:")
    target_names = [label_map[i] for i in range(num_classes)]
    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        digits=4
    )
    print(report)

    # Save report text
    report_path = os.path.join(MODEL_DIR, "alphabet_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("Alphabet Model Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Train Accuracy: {train_acc:.4f}\n")
        f.write(f"Val Accuracy:   {val_acc:.4f}\n")
        f.write(f"Test Accuracy:  {test_acc:.4f}\n")
        f.write(f"Train-Val Gap:  {overfit_gap_val:.4f}\n")
        f.write(f"Train-Test Gap: {overfit_gap_test:.4f}\n\n")
        f.write(report)

    print(f"✅ Classification report saved: {report_path}")

    # Save artifacts
    print("\n💾 Saving model and artifacts...")

    model_path = os.path.join(MODEL_DIR, "alphabet_model.keras")
    scaler_path = os.path.join(MODEL_DIR, "alphabet_scaler.pkl")
    label_map_path = os.path.join(MODEL_DIR, "alphabet_label_map.json")

    model.save(model_path)

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)

    print(f"✅ Model saved:     {model_path}")
    print(f"✅ Scaler saved:    {scaler_path}")
    print(f"✅ Label map saved: {label_map_path}")

    save_training_plot(history)
    save_confusion_matrix(y_test, y_pred, label_map)

    print("\n" + "=" * 70)
    print("🎉 Training completed successfully!")
    print("=" * 70)

    return model, scaler, label_map


# =========================
# MAIN
# =========================

def main():
    try:
        set_seed(SEED)

        X, y, label_map, file_paths = load_alphabet_dataset()
        train_model(X, y, label_map)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()