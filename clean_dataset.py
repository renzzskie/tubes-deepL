import pandas as pd

# Membaca dataset asli
df = pd.read_excel("dataset/Dry_Bean_Dataset.xlsx")

print("=" * 50)
print("PEMBERSIHAN DATA DUPLIKAT")
print("=" * 50)

print(f"Jumlah data awal: {len(df)}")

# Menghapus data duplikat identik
df_clean = df.drop_duplicates()

print(f"Jumlah data setelah dibersihkan: {len(df_clean)}")
print(f"Data yang dihapus: {len(df) - len(df_clean)}")

# Memastikan duplikat sudah tidak ada
print(f"Duplikat tersisa: {df_clean.duplicated().sum()}")

# Memeriksa distribusi kelas setelah pembersihan
print("\nDistribusi kelas setelah pembersihan:")

print(df_clean["Class"].value_counts())

# Menyimpan dataset bersih
df_clean.to_excel(
    "dataset/Dry_Bean_Cleaned.xlsx",
    index=False
)

print("\nDataset bersih berhasil disimpan!")
print("File: dataset/Dry_Bean_Cleaned.xlsx")