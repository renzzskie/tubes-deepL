import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# KONFIGURASI
# ==========================================

RESULTS_DIR = "results"

history_file = os.path.join(
    RESULTS_DIR,
    "MLP-01_training_history.csv"
)

cm_file = os.path.join(
    RESULTS_DIR,
    "MLP-01_confusion_matrix.csv"
)

# ==========================================
# MEMBACA DATA
# ==========================================

history = pd.read_csv(history_file)
confusion_matrix = pd.read_csv(cm_file, index_col=0)

print("Data training berhasil dibaca")
print("\nKolom history:")
print(history.columns.tolist())

# ==========================================
# 1. GRAFIK ACCURACY
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history["accuracy"],
    label="Training Accuracy",
    linewidth=2
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy",
    linewidth=2
)

plt.title("MLP-01 Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/MLP-01_accuracy.png",
    dpi=300
)

plt.show()

# ==========================================
# 2. GRAFIK LOSS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    history["loss"],
    label="Training Loss",
    linewidth=2
)

plt.plot(
    history["val_loss"],
    label="Validation Loss",
    linewidth=2
)

plt.title("MLP-01 Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "results/MLP-01_loss.png",
    dpi=300
)

plt.show()

# ==========================================
# 3. CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(10, 8))

sns.heatmap(
    confusion_matrix,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("MLP-01 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    "results/MLP-01_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nVisualisasi berhasil dibuat!")
print("File disimpan dalam folder results/")