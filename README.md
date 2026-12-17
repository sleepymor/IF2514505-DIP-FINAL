# Tugas Besar PCD — Remote Sensing for Real Indonesian Issues 2026

**Mata Kuliah:** Pengolahan Citra Digital (PCD) — 3 SKS  
**Semester:** Gasal 2026/2027  
**Bobot:** 55% dari nilai akhir  
**Tema:** Food Estate Land Clearing (Merauke)  
**Sumber Data:** Sentinel-2 / Landsat 8–9  
**Periode Analisis:** 2024 s/d 2026  

---

## Anggota Kelompok

| Nama | GitHub | Peran |
|------|--------|-------|
| Anggota 1 | | Pengumpulan Data & Preprocessing Citra |
| Anggota 2 | | Algoritma Pemrosesan Citra (Core DIP) |
| Anggota 3 | | Integrasi Model Deep Learning & Dokumentasi |

---

## Deskripsi Proyek

Mengukur luas lahan yang telah dibuka (land clearing) di area Food Estate Merauke antara tahun 2024 dan 2026, serta menganalisis bentuk patch menggunakan citra satelit Sentinel-2/Landsat dengan indeks NDVI dan NDWI.

---

## Struktur Repositori

```
TubesPCD/
├── README.md
├── AGENTS.md
├── data/
│   ├── raw/            # Citra satelit asli (before/after)
│   ├── processed/      # Hasil preprocessing, segmentasi, stage7 (crop, NDVI, NDWI, mask)
│   └── ground_truth/   # AOI (aoi_wanam.geojson) + 150 titik GT (gt_points_wanam.geojson)
├── src/
│   ├── acquisition.py   # Image Acquisition
│   ├── exploration.py   # Dataset Exploration (statistik, histogram)
│   ├── preprocessing.py # Preprocessing (cropping, cloud masking, normalisasi)
│   ├── segmentation.py  # Processing & Segmentation (Otsu, Adaptive, morfologi)
│   ├── features.py      # Feature Extraction (luas, keliling, GLCM, dll)
│   ├── representation.py# Representasi & Deskripsi (kontur, peta, tabel atribut)
│   └── analysis.py      # Analisis & Diskusi (IoU, presisi, recall, error analysis)
├── tests/
│   ├── test_stage3_4.py
│   ├── test_stage5_6.py
│   └── test_stage7.py
├── notebooks/
│   ├── 01_eda_inventory.ipynb          # Audit data dan inventaris scene
│   ├── 02_eda_radiometri_indeks.ipynb  # Statistik band, NDVI, NDWI
│   ├── 03_eda_cloud_temporal.ipynb     # Kualitas awan, haze, pasangan temporal
│   ├── 04_preprocessing_segmentation.ipynb # Tahap 3 & 4
│   ├── 05_features_representation.ipynb    # Tahap 5 & 6
│   └── 06_analysis_discussion.ipynb        # Tahap 7 (evaluasi, error, diskusi)
├── reports/
│   ├── proposal.md               # Proposal W12 (maks 2 halaman)
│   ├── bibliography.md
│   ├── technical_documentation.md
│   ├── eda/                      # Tabel dan figure hasil EDA
│   ├── stage3_4/                 # Keluaran Tahap 3 & 4
│   ├── stage5_6/                 # Keluaran Tahap 5 & 6
│   └── stage7/{tables,figures}/  # Keluaran Tahap 7 (CSV, JSON, PNG, lembar review GT)
└── logs/
    └── contribution.md # Contribution log / peer review (terus-menerus)
```

### Status Implementasi

| Tahap | Modul | Notebook | Status |
|-------|-------|----------|--------|
| 1–2 | `acquisition.py`, `exploration.py` | `01`–`03` | Selesai |
| 3–4 | `preprocessing.py`, `segmentation.py` | `04` | Selesai + `tests/test_stage3_4.py` |
| 5–6 | `features.py`, `representation.py` | `05` | Selesai + `tests/test_stage5_6.py` |
| 7 | `analysis.py` | `06` | Selesai + `tests/test_stage7.py`; GT 150 titik (label aturan referensi, lembar review tersedia) |

### Cara Menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# Jalankan notebook secara berurutan (01 → 06), atau hanya Tahap 7:
jupyter nbconvert --to notebook --execute --inplace notebooks/06_analysis_discussion.ipynb

# Pengujian unit (tanpa data mentah):
python -m unittest tests/test_stage7.py -v
```

---

## Pipeline 7 Tahap (Wajib)

1. **Image Acquisition** — Pemilihan AOI, tanggal, dan channel
2. **Dataset Exploration** — Statistik channel, histogram, deteksi cloud/blank pixel, perbandingan temporal
3. **Preprocessing** — Cropping AOI, alignment resolusi, cloud masking (SCL L2A), konversi dB (SAR), speckle filtering, contrast stretching, temporal normalization
4. **Processing & Segmentation** — Indeks spektral atau threshold backscatter; perbandingan minimal 2 metode (misal Otsu vs Adaptive); pembersihan morfologi; component labeling
5. **Feature Extraction** — Fitur bentuk (luas, keliling, kompaktitas), fitur spektral (rata-rata indeks), atau tekstur (GLCM/LBP)
6. **Representation & Description** — Kontur objek (chain code/Fourier descriptors), peta hasil atas citra, tabel atribut dalam satuan fisik (ha, km, m)
7. **Analysis & Discussion** — Menjawab penelitian dengan angka; evaluasi terhadap ground truth (IoU, presisi, recall); analisis error; kaitan dengan isu nyata

---

## Persyaratan Teknis

- **Bahasa:** Python (NumPy, OpenCV, scikit-image, rasterio)
- **Lingkungan:** Google Colab atau lokal
- **Algoritma from scratch:** Minimal 2 algoritma core ditulis sendiri dan dibandingkan dengan hasil library (contoh: Otsu, GLCM, Chain Code)
- **Spesifikasi Data:**
  - AOI maksimal ±20 × 20 km (≈2000×2000 piksel pada 10 m)
  - Minimal 2 tanggal akuisisi (before/after)
  - Menggunakan nilai channel mentah (reflektansi/backscatter)
- **Evaluasi:** Ground truth 100–200 titik atau poligon terlabel
- **Bonus (+10):** Perbandingan dengan model ML (kNN, Random Forest, SVM, atau CNN kecil) — asalkan 7 tahap wajib sudah selesai

---

## Jadwal & Deliverable

| Minggu | Deliverable | Bobot |
|--------|-------------|-------|
| W12 | Proposal (maks 2 halaman) | 5% |
| W14 | Progress Presentation (maks 8 slide) | 10% |
| W15 | Technical Report (maks 15 halaman) + Repository (Git) | 20% |
| W16 | Final Presentation 15 menit + Q&A 10 menit | 15% |
| Terus-menerus | Contribution Log / peer review | 5% |

---

## Aturan Akademik

- Karya harus asli; kutipan wajib untuk tutorial dan repositori publik.
- Alat AI diperbolehkan tetapi harus diungkap dalam laporan (tool apa, untuk bagian apa). Setiap anggota harus bisa menjelaskan semua kode.
 atribusi wajib untuk data Copernicus/USGS.
- Pengecekan lapangan opsional dan tidak boleh memasuki zona bahaya.

---

## Lisensi

Educational use only.