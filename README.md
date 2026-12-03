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
│   ├── processed/      # Hasil preprocessing (crop, correction, NDVI, NDWI)
│   └── ground_truth/   # Titik/poligon terlabel untuk evaluasi
├── src/
│   ├── acquisition.py  # Image Acquisition
│   ├── exploration.py  # Dataset Exploration (statistik, histogram)
│   ├── preprocessing.py# Preprocessing (cropping, cloud masking, normalisasi)
│   ├── segmentation.py # Processing & Segmentation (Otsu, Adaptive, morfologi)
│   ├── features.py     # Feature Extraction (luas, keliling, GLCM, dll)
│   ├── representation.py # Representasi & Deskripsi (kontur, peta, tabel atribut)
│   └── analysis.py     # Analisis & Diskusi (IoU, presisi, recall, error analysis)
├── models/
│   └── cnn_segmentation.py # Model CNN (bonus)
├── notebooks/
│   ├── 01_eda_inventory.ipynb          # Audit data dan inventaris scene
│   ├── 02_eda_radiometri_indeks.ipynb  # Statistik band, NDVI, NDWI
│   ├── 03_eda_cloud_temporal.ipynb     # Kualitas awan, haze, pasangan temporal
│   └── pipeline.ipynb                  # Notebook reprodusibel pipeline
├── reports/
│   ├── proposal.md     # Proposal W12 (maks 2 halaman)
│   ├── progress.md     # Progress W14
│   ├── eda/            # Tabel dan figure hasil EDA (tables/, figures/)
│   └── final_report.md # Laporan akhir W15 (maks 15 halaman, Harvard style)
├── slides/
│   ├── progress_slides.md # W14 (maks 8 slide)
│   └── final_slides.md    # W16 (15 menit)
└── logs/
    └── contribution.md # Contribution log / peer review (terus-menerus)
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