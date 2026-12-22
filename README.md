# Deteksi SMS Spam Bahasa Indonesia (UAS NLP)
Komang Widya Sri Mahayani, 2313231032, IF23A

## Menjalankan
    pip install -r requirements.txt
    streamlit run app.py
Model sudah tersimpan di `models/v1`, jadi tidak perlu melatih ulang.

Contoh input: `Selamat! Anda menang Rp10jt, klik www.hadiah-gratis.com` (keluaran: label, peluang spam, waktu respons).

## Berkas
- `preprocessing.py`: aturan preprocessing (sama untuk offline dan online)
- `prepare.py`: membuat `data/data_bersih.csv` dari data mentah
- `train.py`: split per kelompok SMS mirip, pelatihan, evaluasi, penyimpanan
- `app.py`: aplikasi, validasi, log, koreksi pengguna
- `models/v1 dan models/v2`: model, vectorizer, pemetaan label, konfigurasi
- `evaluasi/v1 dan evaluasi/v2`: skor validation, skor test, daftar kesalahan
- `logs/log_demo.csv`: log anonim (dibuat saat aplikasi dipakai)
- `buat_grafik.py`: membuat gambar confusion matrix dan grafik v1 vs v2 (hasil di `evaluasi/`)
- `2313231032_Km_Widya_Sri_M__ProjectUTS_NLP.ipynb`: notebook UTS (data dan preprocessing)
- `UAS_NLP_Online.ipynb`: notebook UAS (menjalankan aplikasi di Colab)

## Siklus umpan balik
    python train.py --versi v2 --feedback logs/log_demo.csv
Koreksi hanya ditambahkan ke data train.

## Versi model
- v1: data latih awal (796 SMS).
- v2: v1 ditambah 23 koreksi pengguna di data train. Macro-F1 test tetap 0,982.
- `eksperimen_petik.py`: uji kandidat aturan tanda petik (belum dipakai aplikasi).

## Sumber
Indonesian SMS Spam, https://www.kaggle.com/datasets/gevabriel/indonesian-sms-spam (CC0).
Model dilatih sendiri dengan scikit-learn (BSD-3). Bantuan AI: Claude.
