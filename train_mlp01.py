import os
import time
import random

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================================
# 1. REPRODUCIBILITY
# ==================================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==================================================
# 2. LOAD DEVELOPMENT DATA
# ==================================================

df = pd.read_excel("dataset/Development_Data.xlsx")

X = df.drop(columns=["Class"])
y = df["Class"]

print("=" * 60)
print("MLP-01: BASELINE TRAINING")
print("=" * 60)

print("Jumlah data development:", len(df))
print("Jumlah fitur:", X.shape[1])

# ==================================================
# 3. TRAIN-VALIDATION SPLIT
# ==================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nJumlah training:", len(X_train))
print("Jumlah validation:", len(X_val))

# ==================================================
# 4. LABEL ENCODING
# ==================================================

encoder = LabelEncoder()

y_train_encoded = encoder.fit_transform(y_train)
y_val_encoded = encoder.transform(y_val)

print("\nMapping kelas:")

for i, class_name in enumerate(encoder.classes_):
    print(f"{i} = {class_name}")

# ==================================================
# 5. FEATURE SCALING
# ==================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print("\nScaling berhasil")
print("Training shape:", X_train_scaled.shape)
print("Validation shape:", X_val_scaled.shape)

# ==================================================
# 6. BUILD MLP-01
# ==================================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(16,)),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        7,
        activation="softmax"
    )
])

# ==================================================
# 7. COMPILE MODEL
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

print("\nArsitektur model:")
model.summary()

# ==================================================
# 8. EARLY STOPPING
# ==================================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

# ==================================================
# 9. TRAINING
# ==================================================

print("\nMulai training...")

start_time = time.time()

history = model.fit(
    X_train_scaled,
    y_train_encoded,

    validation_data=(
        X_val_scaled,
        y_val_encoded
    ),

    epochs=200,
    batch_size=32,

    callbacks=[
        early_stopping
    ],

    verbose=1
)

end_time = time.time()

training_time = end_time - start_time

# ==================================================
# 10. EVALUATION
# ==================================================

print("\n" + "=" * 60)
print("HASIL EVALUASI MLP-01")
print("=" * 60)

val_loss, val_accuracy = model.evaluate(
    X_val_scaled,
    y_val_encoded,
    verbose=0
)

y_pred_probability = model.predict(
    X_val_scaled,
    verbose=0
)

y_pred = np.argmax(
    y_pred_probability,
    axis=1
)

accuracy = accuracy_score(
    y_val_encoded,
    y_pred
)

print(f"\nValidation Loss     : {val_loss:.4f}")
print(f"Validation Accuracy : {accuracy:.4f}")
print(f"Training Time       : {training_time:.2f} detik")
print(f"Epoch Terbaik       : {len(history.history['loss'])}")

# ==================================================
# 11. CLASSIFICATION REPORT
# ==================================================

print("\nClassification Report:")

print(
    classification_report(
        y_val_encoded,
        y_pred,
        target_names=encoder.classes_,
        digits=4
    )
)

# ==================================================
# 12. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_val_encoded,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

# ==================================================
# 13. SAVE MODEL
# ==================================================

os.makedirs("results", exist_ok=True)

model.save("results/MLP-01.keras")

# ==================================================
# 14. SAVE TRAINING HISTORY
# ==================================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "results/MLP-01_training_history.csv",
    index=False
)

# ==================================================
# 15. SAVE CONFUSION MATRIX
# ==================================================

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

cm_df.to_csv(
    "results/MLP-01_confusion_matrix.csv"
)

# ==================================================
# 16. SAVE SUMMARY
# ==================================================

summary = {
    "Model": "MLP-01",
    "Architecture": "16-32-7",
    "Hidden_Layers": 1,
    "Hidden_Neurons": 32,
    "Optimizer": "Adam",
    "Learning_Rate": 0.001,
    "Batch_Size": 32,
    "Max_Epochs": 200,
    "Best_Epoch": len(history.history["loss"]),
    "Validation_Accuracy": accuracy,
    "Validation_Loss": val_loss,
    "Training_Time_Seconds": training_time,
    "Total_Parameters": model.count_params()
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    "results/MLP-01_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("TRAINING SELESAI")
print("=" * 60)

print("Model tersimpan: results/MLP-01.keras")
print("History tersimpan: results/MLP-01_training_history.csv")
print("Confusion matrix tersimpan: results/MLP-01_confusion_matrix.csv")
print("Summary tersimpan: results/MLP-01_summary.csv")