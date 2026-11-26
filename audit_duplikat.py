import pandas as pd

# Membaca dataset
df = pd.read_excel("dataset/Dry_Bean_Dataset.xlsx")

print("=" * 50)
print("AUDIT DATA DUPLIKAT")
print("=" * 50)

# Menghitung jumlah duplikat
jumlah_duplikat = df.duplicated().sum()

print(f"\nJumlah seluruh data       : {len(df)}")
print(f"Jumlah data duplikat      : {jumlah_duplikat}")
print(f"Jumlah data unik          : {len(df.drop_duplicates())}")

# Menampilkan baris duplikat
data_duplikat = df[df.duplicated(keep=False)]

print("\nData yang terindikasi duplikat:")
print(data_duplikat)

# Menghitung duplikat berdasarkan kelas
print("\nJumlah duplikat berdasarkan kelas:")

duplikat_per_kelas = data_duplikat["Class"].value_counts()

print(duplikat_per_kelas)

# Memeriksa apakah fitur identik memiliki label berbeda
fitur = df.drop(columns=["Class"])

duplikat_fitur = df[fitur.duplicated(keep=False)]

print("\nDuplikat berdasarkan fitur:")
print(duplikat_fitur)

print("\nJumlah kelompok fitur identik dengan label:")
print(
    duplikat_fitur.groupby(list(fitur.columns))["Class"]
    .nunique()
    .value_counts()
)

# Menyimpan hasil audit
data_duplikat.to_excel(
    "dataset/data_duplikat.xlsx",
    index=False
)

print("\nData duplikat berhasil disimpan.")