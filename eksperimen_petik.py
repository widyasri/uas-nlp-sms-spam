"""Kandidat perbaikan: gabungkan kata yang dipecah tanda petik (belum dipakai di aplikasi)."""
import re, joblib
from preprocessing import preprocess

SMS = "Paling GACO’R & bisa kasi’h jamina’n Aku’n baru udah past’i MAXWI’N L’lNK : maxhobi.org/WinBanyak"
gabung = lambda s: re.sub(r"(?<=[A-Za-z])['’](?=[A-Za-z])", "", s)
for v in ["v1", "v2"]:
    m, t = joblib.load(f"models/{v}/model.joblib"), joblib.load(f"models/{v}/tfidf.joblib")
    for nama, s in [("tanpa", SMS), ("dengan", gabung(SMS))]:
        print(v, nama, "aturan baru:", round(float(m.predict_proba(t.transform([preprocess(s)]))[0][1]), 3))
