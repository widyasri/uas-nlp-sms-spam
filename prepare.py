"""Unduh sms_spam_indo.csv dari Kaggle ke data/, lalu: python prepare.py"""
import pandas as pd
from preprocessing import preprocess

d = pd.read_csv("data/sms_spam_indo.csv")
print("Kosong:", d.isnull().sum().to_dict(), "| Duplikat:", d.duplicated("Pesan").sum())
d = d.drop_duplicates("Pesan")
d["teks_bersih"] = d.Pesan.apply(preprocess)
d[["Kategori", "teks_bersih"]].to_csv("data/data_bersih.csv", index=False)
