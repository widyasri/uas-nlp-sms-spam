"""Aturan preprocessing UTS, dipakai offline dan online."""
import re

NORMALISASI = {
    "yth": "yang terhormat", "plg": "pelanggan", "mendptkan": "mendapatkan",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "gtau": "tidak tahu",
    "lg": "lagi", "yg": "yang", "dg": "dengan", "dgn": "dengan",
    "u": "untuk", "utk": "untuk", "bgt": "banget", "tdk": "tidak",
    "trsf": "transfer", "trf": "transfer", "hub": "hubungi",
    "dr": "dari", "y": "ya",
    "ktr": "kantor", "sdh": "sudah", "nmr": "nomor", "tp": "tapi",
    "trsambung": "tersambung", "jd": "jadi", "krm": "kirim",
    "bhw": "bahwa", "mendpt": "mendapat", "tuk": "untuk",
    "ato": "atau", "spt": "seperti", "kalo": "kalau", "dah": "sudah",
    "lgsg": "langsung", "blm": "belum", "gt": "gitu",
    "dpt": "dapat", "hape": "ponsel", "pk": "pukul", "tgl": "tanggal",
}

def preprocess(teks):
    t = str(teks).lower()
    t = re.sub(r"\bs/d\b", " sampai ", t)
    t = re.sub(r"(https?://\S+|www\.\S+|\b[a-z0-9\-]+\.(?:com|co\.id|co\.vu|net|org|id|me|vu|ly|io)\b\S*)", " _url_ ", t)
    t = re.sub(r"\*\d[\d\*#]*#", " _ussd_ ", t)
    t = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", " _tanggal_ ", t)
    t = re.sub(r"\b\d{1,2}:\d{2}\b", " _jam_ ", t)
    t = re.sub(r"(\+62|0)\d{2,4}[-\s]?\d{3,4}[-\s]?\d{3,5}", " _phone_ ", t)
    t = re.sub(r"rp\.?\s?\d[\d\.,]*(\s?(ribu|rb|juta|jt|jta))?", " _uang_ ", t)
    t = re.sub(r"\b\d+(?:[\.,]\d+)?\s?(?:jt|jta|juta|rb|ribu)\b", " _uang_ ", t)
    t = re.sub(r"\d+(?:[\.,]\d+)?\s?%", " _persen_ ", t)
    t = re.sub(r"(\d+)[\.,](\d+)(?=\s?(?:gb|mb|kb))", r"\1_\2", t)
    t = re.sub(r"\b(?![\d_]+(?:hari|jam|menit|bulan|minggu|tahun|gb|mb|kb|jt|rb)\b)(?=\w*\d)(?=\w*[a-z])\w{6,}\b", " _kode_ ", t)
    t = re.sub(r"\b\d{5,}\b", " _num_ ", t)
    t = re.sub(r"[^a-z0-9_\s]", " ", t)
    tokens = [NORMALISASI.get(w, w) for w in t.split()]
    return " ".join(tokens)
