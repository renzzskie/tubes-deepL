import pandas as pd
from sklearn.model_selection import train_test_split

# Membaca dataset yang sudah dibersihkan
df = pd.read_excel("dataset/Dry_Bean_Cleaned.xlsx")

# Memisahkan fitur dan label
X = df.drop(columns=["Class"])
y = df["Class"]

# Membagi dataset 80:20 secara stratified
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 50)
print("PEMBAGIAN DATASET")
print("=" * 50)

print(f"Total dataset      : {len(df)}")
print(f"Development data   : {len(X_dev)}")
print(f"Testing data       : {len(X_test)}")

print("\nDistribusi kelas Development:")
print(y_dev.value_counts())

print("\nDistribusi kelas Testing:")
print(y_test.value_counts())

print("\nProporsi kelas Development:")
print(y_dev.value_counts(normalize=True).round(4))

print("\nProporsi kelas Testing:")
print(y_test.value_counts(normalize=True).round(4))

# Menyimpan hasil pembagian
dev_data = X_dev.copy()
dev_data["Class"] = y_dev

test_data = X_test.copy()
test_data["Class"] = y_test

dev_data.to_excel(
    "dataset/Development_Data.xlsx",
    index=False
)

test_data.to_excel(
    "dataset/Test_Data.xlsx",
    index=False
)

print("\nDataset berhasil dibagi dan disimpan!")