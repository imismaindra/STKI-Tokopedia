# STKI x Tokopedia - Review Finder 🔍

Sistem pencarian review produk Tokopedia menggunakan **Information Retrieval** dengan algoritma **TF-IDF** dan **Cosine Similarity**. Aplikasi ini dirancang sebagai tugas kuliah Sistem Temu Kembali Informasi (STKI) dengan antarmuka web yang modern.

---

## 📋 Daftar Isi
- [Fitur Utama](#fitur-utama)
- [Tech Stack](#tech-stack)
- [Instalasi](#instalasi)
- [Penggunaan](#penggunaan)
- [Struktur Folder](#struktur-folder)
- [Pipeline Preprocessing](#pipeline-preprocessing)
- [Konfigurasi](#konfigurasi)
- [Dataset](#dataset)
- [Contoh Pencarian](#contoh-pencarian)

---

## ✨ Fitur Utama

### 🎯 Pencarian Cerdas
- Search engine berbasis **TF-IDF** dengan ranking relevansi otomatis
- Similarity matching menggunakan **Cosine Similarity**
- Hasil pencarian real-time dengan top-k dokumen yang paling relevan

### 📊 Analisis Transparan
- **Tampilkan Preprocessing**: Lihat proses transformasi teks (cleaning, tokenization, stemming)
- **Preview Vector**: Visualisasi TF-IDF vector dari dokumen
- **Token Analysis**: Analisis kata yang digunakan dalam ranking

### 🎨 UI Modern
- Antarmuka responsif dan user-friendly
- Saran pencarian cepat (chips)
- Snippet preview dengan highlight konteks
- Mode Demo untuk testing cepat

### ⚙️ Konfigurasi Fleksibel
- **DEMO_MODE**: Limit dataset untuk development lebih cepat
- **DEMO_LIMIT**: Kontrol jumlah dokumen yang diproses
- **SEARCH_TOP_K**: Tentukan berapa hasil yang ditampilkan

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Backend** | Flask 3.1.0 |
| **Language** | Python 3.x |
| **NLP** | NLTK 3.9.3, PySastrawi 1.2.0 |
| **Frontend** | HTML, CSS, JavaScript (Vanilla) |
| **Data Processing** | Pandas (via CSV), Joblib |
| **Build Tool** | pip, .venv |

### Dependencies
```
click==8.3.1
colorama==0.4.6
Flask==3.1.0
joblib==1.5.3
nltk==3.9.3
PySastrawi==1.2.0
regex==2026.2.28
tqdm==4.67.3
```

---

## 📥 Instalasi

### 1. Clone Repository
```bash
git clone <repository-url>
cd tugas_lagi
```

### 2. Setup Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Untuk Windows:
.venv\Scripts\Activate.ps1
# Untuk macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements_from_tgs.txt
```

### 4. Download NLTK Data (First Time Only)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 5. Jalankan Aplikasi
```bash
python main.py
```

Buka browser dan akses: **http://localhost:5000**

---

## 🚀 Penggunaan

### Pencarian Sederhana
1. Masukkan kata kunci di search bar
2. Klik "Cari Sekarang" atau tekan Enter
3. Lihat hasil ranking berdasarkan TF-IDF relevance

### Analisis Mendalam
1. Pada setiap result, klik **tabs navigasi**:
   - **Hasil**: Ringkas dokumen dengan snippet
   - **Preprocessing**: Lihat pipeline document processing
   - **Vector**: Visualisasi TF-IDF vector
   - **Token**: Analisis token yang berkontribusi

### Saran Pencarian Cepat
Gunakan chip suggestions untuk pencarian template:
- `pengiriman cepat`
- `seller responsif`
- `produk original`
- `packing aman`

---

## 📁 Struktur Folder

```
tugas_lagi/
├── main.py                      # Flask app utama
├── search_service.py            # SearchEngine class
├── requirements_from_tgs.txt    # Dependencies
├── requirements_installed.txt   # Installed packages snapshot
├── search_results.html          # Output hasil search (generated)
│
├── docs/
│   └── dataset_review_tokped_lengkap.csv     # Dataset review
│
├── preprocessing/               # Data preprocessing pipeline
│   ├── loader.py                # Load CSV ke memory
│   ├── cleaner.py               # Text cleaning
│   ├── tokenizer.py             # Tokenization
│   ├── stopword.py              # Stopword removal
│   ├── stemmer.py               # Indonesian stemming
│   ├── extraction.py            # TF-IDF extraction & BOW
│   └── prepocessing.py          # Demo preprocessing script
│
├── static/                      # Frontend assets
│   ├── app.css                  # Styling
│   └── app.js                   # JavaScript interactivity
│
└── templates/
    └── index.html               # HTML template
```

---

## 🔄 Pipeline Preprocessing

Setiap dokumen melalui pipeline pemrosesan berikut:

```
Raw Text (CSV)
    ↓
[1] CLEANER
    - Hapus HTML tags
    - Normalisasi whitespace
    - Lowercase
    ↓
[2] TOKENIZER
    - Split text menjadi tokens
    - Gunakan NLTK word_tokenize
    ↓
[3] STOPWORD REMOVER
    - Filter stopwords Bahasa Indonesia
    - Hapus kata-kata umum
    ↓
[4] STEMMER
    - Indonesian stemming dengan PySastrawi
    - Reduksi kata ke root form
    ↓
[5] FEATURE EXTRACTOR
    - Extract TF-IDF vectors
    - Build vocabulary
    - Compute IDF values
    → Ready untuk Cosine Similarity Search
```

### Algoritma Inti

#### TF-IDF (Term Frequency - Inverse Document Frequency)
```
TF(t,d) = (frekuensi term t di doc d) / (total terms di doc d)
IDF(t) = log(jumlah dokumen / jumlah dokumen yang mengandung t)
TF-IDF = TF(t,d) × IDF(t)
```

#### Cosine Similarity
```
similarity(A, B) = (A · B) / (||A|| × ||B||)

Nilai: 0 (tidak mirip) hingga 1 (identik)
```

---

## ⚙️ Konfigurasi

### Environment Variables
Atur di `.env` atau set di terminal sebelum run:

```bash
# Demo mode (gunakan subset data untuk testing cepat)
export DEMO_MODE=true
export DEMO_LIMIT=500

# Search settings
export SEARCH_TOP_K=5            # Jumlah hasil top ranking
export VECTOR_PREVIEW_LIMIT=120  # Limit preview vector values
export DETAIL_TOP_K=5            # Top tokens untuk detail view
export TOKEN_PREVIEW_LIMIT=80    # Limit token preview
export TEXT_PREVIEW_LIMIT=420    # Panjang snippet preview
```

### File Konfigurasi
Users bisa edit di `main.py`:
```python
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
DEMO_LIMIT = int(os.getenv("DEMO_LIMIT", "500"))
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))
```

---

## 📊 Dataset

### Sumber Data
`docs/dataset_review_tokped_lengkap.csv`

### Struktur Dataset
| Field | Type | Deskripsi |
|-------|------|-----------|
| `review_id` | String | Unique identifier |
| `product_name` | String | Nama produk |
| `rating` | Integer | Rating (1-5 bintang) |
| `review_text` | String | Isi review |
| `reviewer_name` | String | Nama reviewer |
| `review_date` | String | Tanggal review |

### Statistics
- **Total Documents**: ~2000+ reviews (dapat dikonfigurasi)
- **Language**: Bahasa Indonesia
- **Content**: Product reviews dari marketplace Tokopedia

---

## 💡 Contoh Pencarian

### Contoh 1: Kualitas Pengiriman
**Query**: `pengiriman cepat`

**Pipeline**:
1. Clean: "pengiriman cepat"
2. Tokenize: ["pengiriman", "cepat"]
3. Stopword: ["pengiriman", "cepat"] (kedua-duanya valid)
4. Stem: ["hantar", "cepat"]
5. TF-IDF Ranking: Top 5 docs dengan kombinasi term ini

**Expected Results**:
- Reviews yang membahas kecepatan pengiriman
- Review dengan rating tinggi + positif sentiment

### Contoh 2: Keaslian Produk
**Query**: `produk original`

**Results**: 
- Review tentang keaslian/authenticity produk
- Feedback tentang pendeteksian barang kw

### Contoh 3: Responsivitas Seller
**Query**: `seller responsif`

**Results**:
- Review mengenai customer service seller
- Response time dan komunikasi

---

## 🔍 Debugging & Development

### Mode Debug (Development dengan subset data)
```bash
# Pastikan DEMO_MODE=true
export DEMO_MODE=true
export DEMO_LIMIT=100
python main.py
```

### Lihat Preprocessing Pipeline
```bash
python preprocessing/prepocessing.py
```
Output: Tampilkan transformasi teks step-by-step untuk debugging

### Check Dependencies
```bash
pip list
# Atau lihat installed packages
cat requirements_installed.txt
```

---

## 📝 Notes & Catatan

### Performance Tips
- ✅ Dengan DEMO_MODE=true (~500 docs): Load time ~5-10 detik
- ⚠️ Dengan full dataset (~2000 docs): Load time ~30-60 detik
- Rekomendasi: Gunakan DEMO_MODE untuk development

### Limitations
- Search case-insensitive (converted ke lowercase)
- Query lebih dari 100 kata dipotong untuk performance
- Vector preview dibatasi untuk readability

### Future Improvements
- [ ] Add BM25 ranking algorithm
- [ ] Implement faceted search by rating/date
- [ ] Add spell checking untuk query
- [ ] Caching untuk frequently searched terms
- [ ] Export hasil ke CSV/JSON

---

## 👨‍🎓 Tentang Project

**Course**: Sistem Temu Kembali Informasi (STKI)  
**Semester**: 6 (2025)  
**Institution**: Universitas  
**Assignment**: Implementasi Information Retrieval System  
**Expertise/Labeler**: Penulis sendiri, dengan label manual pada 5 hasil teratas dari 3 teknik pencarian

---

## 📖 Referensi Teori

- **TF-IDF**: Salton & McGill (1983)
- **Cosine Similarity**: Similarity measure dalam vector space model
- **Indonesian NLP**: 
  - NLTK Tokenization
  - PySastrawi Stemmer

---

## 📄 Lisensi

Project ini adalah tugas akademik. Gunakan untuk tujuan pendidikan.

---

## 🤝 Kontribusi

Untuk improvements atau bug fixes, silakan buat PR dengan deskripsi yang jelas.

---

**Happy Searching! 🚀**
