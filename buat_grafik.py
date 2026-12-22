"""Membuat gambar confusion matrix (test) dan grafik v1 vs v2. Jalankan: python buat_grafik.py"""
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# --- 1. Ulang split test persis seperti train.py ---
d = pd.read_csv("data/data_bersih.csv")
kunci = d.teks_bersih.str.replace(r"\d+", "0", regex=True)
C = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(kunci)
_, d["grup"] = connected_components(csr_matrix((C @ C.T).toarray() >= 0.7), directed=False)
g = d.groupby("grup").Kategori.first()
_, g_sisa = train_test_split(g.index, test_size=0.30, stratify=g, random_state=42)
_, g_te = train_test_split(g_sisa, test_size=0.50, stratify=g[g_sisa], random_state=42)
te = d[d.grup.isin(g_te)]

# --- 2. Confusion matrix model v1 ---
m, v = joblib.load("models/v1/model.joblib"), joblib.load("models/v1/tfidf.joblib")
cm = confusion_matrix(te.Kategori, m.predict(v.transform(te.teks_bersih)), labels=["ham", "spam"])
print(len(te), cm.tolist())
fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=200)
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > 40 else "black")
ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion matrix (test, Naive Bayes)", fontsize=9)
fig.tight_layout(); fig.savefig("evaluasi/gambar_confusion_matrix.png"); plt.close()

# --- 3. Grafik v1 vs v2 dari log ---
log = pd.read_csv("logs/log_demo.csv")
kunci_kasus = {"Survei BPS": "survei badan pusat statistik", "MAXWIN": "maxwi", "Paket byU": "irenew"}
x = np.arange(3); fig, ax = plt.subplots(figsize=(5.2, 3.0), dpi=200)
for off, ver, warna in [(-.2, "v1", "#1F3A5F"), (.2, "v2", "#7FA7D1")]:
    nilai = [log[(log.versi == ver) & log.teks_bersih.str.contains(k)].prob_spam.iloc[0] * 100 for k in kunci_kasus.values()]
    ax.bar_label(ax.bar(x + off, nilai, .4, label=ver, color=warna), fmt="%.1f", fontsize=7)
ax.axhline(50, ls="--", color="gray", lw=1)
ax.set_xticks(x, list(kunci_kasus), fontsize=8); ax.set_ylabel("Peluang spam (%)", fontsize=8)
ax.set_ylim(0, 112); ax.legend(fontsize=8); ax.set_title("Peluang spam sebelum dan sesudah umpan balik", fontsize=9)
fig.tight_layout(); fig.savefig("evaluasi/gambar_v1_vs_v2.png"); plt.close()
