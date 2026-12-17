"""Pipeline online: streamlit run app.py"""
import csv, json, time, uuid
from datetime import datetime
from pathlib import Path
import joblib, streamlit as st
from preprocessing import preprocess

LOG = Path("logs/log_demo.csv")
KOLOM = ["id", "waktu", "versi", "teks_bersih", "prediksi", "prob_spam", "respons_ms", "koreksi"]

@st.cache_resource
def muat(versi):
    f = Path("models")/versi
    return joblib.load(f/"model.joblib"), joblib.load(f/"tfidf.joblib")

def tulis(baris):
    LOG.parent.mkdir(exist_ok=True)
    baru = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM)
        if baru: w.writeheader()
        w.writerow(baris)

st.title("Deteksi SMS Spam Bahasa Indonesia")
versi = st.sidebar.selectbox("Versi model", sorted((p.name for p in Path("models").iterdir()), reverse=True))
model, vec = muat(versi)
teks = st.text_area("Tempel isi SMS", max_chars=1000)

if st.button("Periksa"):
    st.session_state.pop("hasil", None)
    mulai = time.perf_counter()
    bersih = preprocess(teks)
    if not teks.strip():
        st.warning("Teks masih kosong. Masukkan isi SMS.")
    elif not any(c.isalpha() for c in teks):
        st.warning("Teks tidak berisi kata. Masukkan isi SMS yang lengkap.")
    else:
        X = vec.transform([bersih])
        if X.nnz == 0:
            st.warning("Tidak ada kata yang dikenali model, jadi tidak diprediksi.")
        else:
            prob = float(model.predict_proba(X)[0][list(model.classes_).index("spam")])
            st.session_state.hasil = dict(
                id=uuid.uuid4().hex[:8], waktu=datetime.now().isoformat(timespec="seconds"),
                versi=versi, teks_bersih=bersih, prediksi="spam" if prob >= 0.5 else "ham",
                prob_spam=round(prob, 3), respons_ms=round((time.perf_counter()-mulai)*1000, 2), koreksi="")
            tulis(st.session_state.hasil)

h = st.session_state.get("hasil")
if h:
    (st.error if h["prediksi"] == "spam" else st.success)(
        "SPAM, jangan klik tautan atau transfer uang" if h["prediksi"] == "spam" else "HAM (bukan spam)")
    st.write(f"Peluang spam: {h['prob_spam']:.1%} | Waktu respons: {h['respons_ms']} ms | Model {h['versi']}")
    st.caption(f"Teks setelah preprocessing: {h['teks_bersih']}")
    label = st.radio("Label yang benar menurut Anda", ["spam", "ham"], horizontal=True)
    if st.button("Kirim koreksi"):
        tulis({**h, "koreksi": label})
        st.success("Tersimpan. Model diperbarui lewat train.py, bukan otomatis.")
