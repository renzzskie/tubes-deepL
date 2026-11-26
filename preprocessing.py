import pandas as pd

# Membaca dataset
df = pd.read_excel("dataset/Dry_Bean_Dataset.xlsx")

# Menampilkan 5 data pertama
print(df.head())

# Menampilkan ukuran dataset
print("Ukuran dataset:", df.shape)

# Mengecek data kosong
print("\nJumlah data kosong:")
print(df.isnull().sum())

# Mengecek data duplikat
print("\nJumlah data duplikat:")
print(df.duplicated().sum())

# Menampilkan nama kolom
print("\nNama kolom:")
print(df.columns.tolist())

# Memisahkan fitur dan label
X = df.drop(columns=["Class"])
y = df["Class"]

# Menampilkan jumlah fitur dan label
print("Jumlah fitur:", X.shape[1])
print("Jumlah data:", X.shape[0])
print("Jumlah kelas:", y.nunique())

# Menampilkan nama kelas
print("\nJenis kacang:")
print(y.unique())

from sklearn.model_selection import train_test_split

# Membagi dataset menjadi data pengembangan dan data pengujian
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Jumlah data pengembangan:", X_dev.shape[0])
print("Jumlah data pengujian:", X_test.shape[0])

from sklearn.preprocessing import StandardScaler

# Membuat objek StandardScaler
scaler = StandardScaler()

# Scaler belajar dari data pengembangan
X_dev_scaled = scaler.fit_transform(X_dev)

# Data pengujian hanya ditransformasi
X_test_scaled = scaler.transform(X_test)

print("Bentuk data pengembangan setelah scaling:", X_dev_scaled.shape)
print("Bentuk data pengujian setelah scaling:", X_test_scaled.shape)