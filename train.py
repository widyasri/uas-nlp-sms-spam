"""Pipeline offline: python train.py [--versi v2 --feedback logs/log_demo.csv]"""
import argparse, json, re, time
import joblib, numpy as np, pandas as pd, sklearn
from pathlib import Path
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from preprocessing import preprocess

SEED, AMBANG = 42, 0.7
p = argparse.ArgumentParser()
p.add_argument("--versi", default="v1"); p.add_argument("--feedback")
a = p.parse_args()

d = pd.read_csv("data/data_bersih.csv")
# Kelompokkan SMS mirip agar tidak melintasi split
kunci = d.teks_bersih.str.replace(r"\d+", "0", regex=True)
C = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(kunci)
_, d["grup"] = connected_components(csr_matrix((C @ C.T).toarray() >= AMBANG), directed=False)
g = d.groupby("grup").Kategori.first()
g_tr, g_sisa = train_test_split(g.index, test_size=0.30, stratify=g, random_state=SEED)
g_val, g_te = train_test_split(g_sisa, test_size=0.50, stratify=g[g_sisa], random_state=SEED)
tr, va, te = (d[d.grup.isin(x)] for x in (g_tr, g_val, g_te))

x_tr, y_tr = list(tr.teks_bersih), list(tr.Kategori)
if a.feedback:  # koreksi pengguna hanya ditambahkan ke train
    f = pd.read_csv(a.feedback).dropna(subset=["koreksi"])
    f = f[f.koreksi.isin(["spam", "ham"])].drop_duplicates("teks_bersih", keep="last")
    f = f[~f.teks_bersih.isin(pd.concat([va, te]).teks_bersih)]
    x_tr += list(f.teks_bersih); y_tr += list(f.koreksi)
    print("Data umpan balik ditambahkan:", len(f))

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_tr, X_va = vec.fit_transform(x_tr), vec.transform(va.teks_bersih)

kandidat = [("NaiveBayes", v, MultinomialNB(alpha=v)) for v in (0.1, 0.5, 1.0)] + \
           [("LogReg", v, LogisticRegression(C=v, max_iter=2000, random_state=SEED)) for v in (0.1, 1, 10)]
hasil, terbaik = [], {}
for nama, v, m in kandidat:
    m.fit(X_tr, y_tr)
    s = f1_score(va.Kategori, m.predict(X_va), average="macro")
    hasil.append({"model": nama, "parameter": v, "val_macro_f1": round(s, 4)})
    if nama not in terbaik or s > terbaik[nama][0]: terbaik[nama] = (s, v, m)
pilih = max(terbaik, key=lambda k: terbaik[k][0])
_, param, model = terbaik[pilih]

out, ev = Path("models")/a.versi, Path("evaluasi")/a.versi
out.mkdir(parents=True, exist_ok=True); ev.mkdir(parents=True, exist_ok=True)
pd.DataFrame(hasil).to_csv(ev/"hasil_validasi.csv", index=False)
uji = []
X_te = vec.transform(te.teks_bersih)
for nama, (_, v, m) in terbaik.items():
    pred = m.predict(X_te)
    r = classification_report(te.Kategori, pred, output_dict=True)
    cm = confusion_matrix(te.Kategori, pred, labels=["ham", "spam"])
    uji.append({"model": nama, "parameter": v, "macro_f1": r["macro avg"]["f1-score"],
                "precision_spam": r["spam"]["precision"], "recall_spam": r["spam"]["recall"],
                "TN": cm[0,0], "FP": cm[0,1], "FN": cm[1,0], "TP": cm[1,1]})
pd.DataFrame(uji).to_csv(ev/"hasil_evaluasi.csv", index=False)
prob = model.predict_proba(X_te)[:, list(model.classes_).index("spam")]
e = te[["teks_bersih", "Kategori"]].assign(prediksi=model.predict(X_te), prob_spam=prob.round(3))
e[e.Kategori != e.prediksi].to_csv(ev/"kesalahan_test.csv", index=False)

joblib.dump(model, out/"model.joblib"); joblib.dump(vec, out/"tfidf.joblib")
json.dump({"0": "ham", "1": "spam"}, open(out/"label_map.json", "w"))
json.dump({"versi": a.versi, "model": pilih, "parameter": param, "seed": SEED, "ambang_mirip": AMBANG,
           "tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True},
           "n_train": len(y_tr), "n_val": len(va), "n_test": len(te),
           "scikit_learn": sklearn.__version__}, open(out/"config.json", "w"), indent=2)
print(pd.DataFrame(hasil).to_string()); print(pd.DataFrame(uji).to_string())
print(len(y_tr), len(va), len(te), pilih, param, len(vec.vocabulary_))
