import html
import re
import string

SLANG_MAP = {
    "ori": "original",
    "orii": "original",
    "originalnya": "original",
    "asli": "original",
    "brg": "barang",
    "cpt": "cepat",
    "cepet": "cepat",
    "fast": "cepat",
    "bgt": "banget",
    "yg": "yang",
    "ga": "tidak",
    "gk": "tidak",
    "tdk": "tidak",
    "dgn": "dengan",
    "utk": "untuk",
    "sja": "saja",
    "aja": "saja",
    "bgs": "bagus",
    "rekomen": "rekomendasi",
    "recomended": "rekomendasi",
    "recommended": "rekomendasi",
    "seller": "penjual",
    "mulus": "bagus",
    "mantap": "bagus",
    "mantul": "bagus",
    "tq": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "makasih": "terima kasih",
    "slow": "lambat",
    "respon": "respons",
    "responsif": "respons",
    "packing": "kemasan",
    "pack": "kemasan",
    "sampe": "sampai",
    "nympe": "sampai",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
}

def clean_text(text):
    text = html.unescape(text)
    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_documents(documents):
    return {filename: clean_text(content) for filename, content in documents.items()}


def normalize_slang(text):
    if not text:
        return ""
    words = text.split()
    normalized = [SLANG_MAP.get(word, word) for word in words]
    return " ".join(normalized)


def normalize_documents(documents):
    return {filename: normalize_slang(content) for filename, content in documents.items()}