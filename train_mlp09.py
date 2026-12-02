
# ============================================================
# TRAINING MLP-09
# Arsitektur: 16 - 128 - 128 - 128 - 7
# Dataset: Dry Bean Dataset
# ============================================================

import os
import time
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# 2. KONFIGURASI EKSPERIMEN
# ============================================================

MODEL_NAME = "MLP-09"

HIDDEN_NEURONS = 128

LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 200
PATIENCE = 15

TEST_SIZE = 0.20

DATA_PATH = "dataset/Dry_Bean_Cleaned.xlsx"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 3. MEMUAT DATASET
# ============================================================

print("=" * 60)
print(f"TRAINING {MODEL_NAME}")
print("=" * 60)

print("\nMemuat dataset...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}\n"
        "Pastikan file dataset berada di folder dataset."
    )

df = pd.read_excel(DATA_PATH)

print("Dataset berhasil dibaca")
print(f"Jumlah data: {len(df)}")
print(f"Jumlah kolom: {len(df.columns)}")

print("\nPreview dataset:")
print(df.head())


# ============================================================
# 4. MEMISAHKAN FITUR DAN LABEL
# ============================================================

TARGET_COLUMN = "Class"

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Kolom target '{TARGET_COLUMN}' tidak ditemukan."
    )

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

if X.shape[1] != 16:
    raise ValueError(
        f"Jumlah fitur seharusnya 16, tetapi ditemukan {X.shape[1]}."
    )

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

CLASS_NAMES = label_encoder.classes_

if len(CLASS_NAMES) != 7:
    raise ValueError(
        f"Jumlah kelas seharusnya 7, tetapi ditemukan {len(CLASS_NAMES)}."
    )

print("\nDaftar kelas:")
for i, class_name in enumerate(CLASS_NAMES):
    print(f"{i} = {class_name}")

print("\nJumlah fitur:", X.shape[1])
print("Jumlah kelas:", len(CLASS_NAMES))


# ============================================================
# 5. PEMBAGIAN DATASET
# ============================================================

print("\n" + "=" * 60)
print("PEMBAGIAN DATASET")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y_encoded
)

print(f"Total dataset : {len(df)}")
print(f"Training data : {len(X_train)}")
print(f"Testing data  : {len(X_test)}")


# ============================================================
# 6. STANDARDISASI DATA
# ============================================================

print("\nMelakukan standardisasi data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Standardisasi selesai")

print("Shape X_train:", X_train_scaled.shape)
print("Shape X_test :", X_test_scaled.shape)


# ============================================================
# 7. MEMBANGUN ARSITEKTUR MLP-09
# ============================================================

print("\n" + "=" * 60)
print("ARSITEKTUR MODEL")
print("=" * 60)

model = Sequential([
    Input(shape=(X_train_scaled.shape[1],)),

    Dense(
        HIDDEN_NEURONS,
        activation="relu"
    ),
    
    Dense(
        HIDDEN_NEURONS,
        activation="relu"
    ),
    
    Dense(
        HIDDEN_NEURONS,
        activation="relu"
    ),

    Dense(
        len(CLASS_NAMES),
        activation="softmax"
    )
])

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 8. EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=PATIENCE,
    restore_best_weights=True,
    verbose=1
)


# ============================================================
# 9. TRAINING MODEL
# ============================================================

print("\n" + "=" * 60)
print("MEMULAI TRAINING")
print("=" * 60)

start_time = time.time()

history = model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.20,
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=1
)

end_time = time.time()
training_time = end_time - start_time

print("\nTraining selesai!")
print(f"Waktu training: {training_time:.2f} detik")


# ============================================================
# 10. EVALUASI DATA TESTING
# ============================================================

print("\n" + "=" * 60)
print("EVALUASI MODEL")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0
)

y_pred_prob = model.predict(
    X_test_scaled,
    verbose=0
)

y_pred = np.argmax(y_pred_prob, axis=1)


# ============================================================
# 11. METRIK EVALUASI
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# 12. MENAMPILKAN HASIL EVALUASI
# ============================================================

print("\nHASIL EVALUASI MLP-09")
print("-" * 60)

print(f"Test Loss       : {test_loss:.4f}")
print(f"Test Accuracy   : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro Precision : {precision:.4f}")
print(f"Macro Recall    : {recall:.4f}")
print(f"Macro F1-Score  : {f1:.4f}")
print(f"Training Time   : {training_time:.2f} detik")

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_df.to_csv(
    f"{RESULTS_DIR}/{MODEL_NAME}_confusion_matrix.csv"
)


# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_test,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).transpose()

report_df.to_csv(
    f"{RESULTS_DIR}/{MODEL_NAME}_classification_report.csv"
)


# ============================================================
# 15. MENYIMPAN TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    f"{RESULTS_DIR}/{MODEL_NAME}_training_history.csv",
    index=False
)


# ============================================================
# 16. VISUALISASI ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(f"{MODEL_NAME} Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/{MODEL_NAME}_accuracy.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 17. VISUALISASI LOSS
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(f"{MODEL_NAME} Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/{MODEL_NAME}_loss.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 18. VISUALISASI CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title(f"{MODEL_NAME} Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/{MODEL_NAME}_confusion_matrix.png",
    dpi=300
)

plt.show()
plt.close()


# ============================================================
# 19. MENGAMBIL BEST EPOCH
# ============================================================

best_epoch = np.argmin(
    history.history["val_loss"]
) + 1

best_train_accuracy = max(
    history.history["accuracy"]
)

best_val_accuracy = max(
    history.history["val_accuracy"]
)

best_train_loss = min(
    history.history["loss"]
)

best_val_loss = min(
    history.history["val_loss"]
)


# ============================================================
# 20. JUMLAH PARAMETER MODEL
# ============================================================

total_parameters = model.count_params()


# ============================================================
# 21. MENYIMPAN MODEL
# ============================================================

model.save(
    f"{RESULTS_DIR}/{MODEL_NAME}.keras"
)


# ============================================================
# 22. MENYIMPAN SUMMARY EKSPERIMEN
# ============================================================

summary = {
    "Model": MODEL_NAME,
    "Architecture": (
        f"{X_train_scaled.shape[1]}-"
        f"{HIDDEN_NEURONS}-"
        f"{HIDDEN_NEURONS}-"
        f"{HIDDEN_NEURONS}-"
        f"{len(CLASS_NAMES)}"
    ),
    "Hidden_Layers": 3,
    "Hidden_Neurons": HIDDEN_NEURONS,
    "Optimizer": "Adam",
    "Learning_Rate": LEARNING_RATE,
    "Batch_Size": BATCH_SIZE,
    "Max_Epochs": MAX_EPOCHS,
    "Patience": PATIENCE,
    "Best_Epoch": best_epoch,
    "Best_Training_Accuracy": best_train_accuracy,
    "Best_Validation_Accuracy": best_val_accuracy,
    "Best_Training_Loss": best_train_loss,
    "Best_Validation_Loss": best_val_loss,
    "Test_Loss": test_loss,
    "Test_Accuracy": accuracy,
    "Macro_Precision": precision,
    "Macro_Recall": recall,
    "Macro_F1_Score": f1,
    "Training_Time_Seconds": training_time,
    "Total_Parameters": total_parameters
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    f"{RESULTS_DIR}/{MODEL_NAME}_summary.csv",
    index=False
)


# ============================================================
# 23. HASIL AKHIR
# ============================================================

print("\n" + "=" * 60)
print("TRAINING MLP-09 SELESAI")
print("=" * 60)

print(f"Model tersimpan       : results/{MODEL_NAME}.keras")
print(f"History tersimpan     : results/{MODEL_NAME}_training_history.csv")
print(f"Confusion Matrix      : results/{MODEL_NAME}_confusion_matrix.csv")
print(f"Classification Report : results/{MODEL_NAME}_classification_report.csv")
print(f"Summary               : results/{MODEL_NAME}_summary.csv")

print("\nHASIL AKHIR MLP-09")
print("-" * 60)

print(f"Architecture        : {summary['Architecture']}")
print(f"Best Epoch          : {best_epoch}")
print(f"Training Accuracy   : {best_train_accuracy:.4f}")
print(f"Validation Accuracy : {best_val_accuracy:.4f}")
print(f"Test Accuracy       : {accuracy:.4f}")
print(f"Macro F1-Score      : {f1:.4f}")
print(f"Training Time       : {training_time:.2f} seconds")
print(f"Total Parameters    : {total_parameters}")

print("=" * 60)