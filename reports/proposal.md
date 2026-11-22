# Proposal — Tugas Besar PCD (W12)

**Mata Kuliah:** Pengolahan Citra Digital (PCD), 3 SKS  
**Semester:** Gasal 2026/2027  
**Ukuran Kelompok:** 3 mahasiswa  
**Bobot:** 5% dari nilai akhir  
**Panjang Maksimal:** 2 halaman  
**Tanggal:** 22 November 2026  
**Google Doc:** https://docs.google.com/document/d/1sZK0_6mUFePqw0F2FLdpXy4joRFK2S_sK2W6BqARCzc/edit?usp=drivesdk

---

## 1. Tema

**Food Estate Land Clearing (Wanam, Merauke)** — Tema #6 dari daftar brief.  
Mengukur luas lahan yang telah dibuka antara tahun 2024 dan 2026 dan menganalisis bentuk patch di area Wanam, Food Estate Merauke, menggunakan citra Sentinel-2 / Landsat dengan indeks NDVI dan NDWI.

---

## 2. Pertanyaan Penelitian

> Berapa luas lahan yang telah dibuka di **Wanam, Merauke** antara tahun 2024 dan 2026, dan bagaimana karakteristik (bentuk, distribusi ukuran) patch yang telah dibuka?

---

## 3. Sumber Data

| Item | Spesifikasi |
|------|-------------|
| **Satelit** | Sentinel-2 L2A (ESA Copernicus) dan/atau Landsat 8/9 (USGS) |
| **Periode** | Minimal dua tanggal akuisisi: satu sebelum (2024) dan satu sesudah (2026) pembukaan lahan |
| **Channel** | Nilai reflektansi mentah (misal: Sentinel-2 B2, B3, B4, B8 untuk NDVI/NDWI) |
| **Ukuran AOI** | Maksimal ±20 × 20 km (≈2000 × 2000 piksel pada resolusi 10 m) |
| **Atribusi** | Data Copernicus Sentinel [2024–2026] / data USGS Landsat |

**Channel yang akan digunakan:**
- NDVI = (NIR − Red) / (NIR + Red) — diskriminasi vegetasi vs lahan terbuka
- NDWI = (Green − NIR) / (Green + NIR) — deteksi air dan kelembaban

---

## 4. Area of Interest (AOI)

**Lokasi:** Area Wanam, Food Estate Merauke, Papua Selatan, Indonesia  
**Ukuran:** Dalam batas ±20 × 20 km  
**File:** `data/ground_truth/aoi_wanam.geojson` (sudah dibuat)

Sebuah poligon GeoJSON yang menentukan batas AOI Wanam sudah disiapkan oleh Anggota 1 selama Image Acquisition (Stage 1).

---

## 5. Metodologi (Pipeline 7 Tahap)

| Tahap | Deskripsi | Penanggung Jawab |
|-------|-----------|------------------|
| 1. Image Acquisition | Unduh citra Sentinel-2/Landsat, crop ke AOI, catat tanggal dan channel | Anggota 1 |
| 2. Dataset Exploration | Statistik channel, histogram, deteksi cloud/piksel kosong, perbandingan temporal | Anggota 1 |
| 3. Preprocessing | Cropping AOI, alignment resolusi, cloud masking (SCL), contrast stretching, normalisasi temporal | Anggota 1 |
| 4. Processing & Segmentation | Komputasi NDVI/NDWI, change detection, thresholding (Otsu vs Adaptive), pembersihan morfologi | Anggota 2 |
| 5. Feature Extraction | Luas, keliling, kompaktitas, rata-rata spektral, tekstur (GLCM/LBP) | Anggota 2 & 3 |
| 6. Representation & Description | Kontur, peta hasil di atas citra, tabel atribut dalam satuan fisik (ha, km, m) | Anggota 3 |
| 7. Analysis & Discussion | IoU, presisi, recall vs ground truth (100–200 titik), analisis error, kaitan dengan isu nyata | Anggota 3 |

**Algoritma inti dari scratch (minimal 2):**  
Minimal dua algoritma akan diimplementasi dari definisi (misal: thresholding Otsu, Chain Code, atau GLCM) dan dibandingkan dengan hasil library (OpenCV / scikit-image).

**Ground truth:** 100–200 titik atau poligon yang sudah dilabeli untuk evaluasi akurasi (IoU, presisi, recall).

**Bonus:** Model CNN kecil (U-Net atau serupa) untuk perbandingan klasifikasi/segmentasi, jika waktu memungkinkan (Anggota 3).

---

## 6. Pembagian Tugas

- **Anggota 1:** Pengumpulan data, preprocessing, komputasi NDVI/NDWI, change detection
- **Anggota 2:** Algoritma DIP inti (thresholding, segmentasi, edge detection, morfologi, ekstraksi fitur dari scratch)
- **Anggota 3:** Integrasi model deep learning (bonus), visualisasi, estimasi luas, penulisan laporan, presentasi, manajemen repository

---

## 7. Jadwal

| Minggu | Deliverable |
|--------|-------------|
| W12 | Proposal (dokumen ini, maks 2 halaman) |
| W14 | Presentasi progres (maks 8 slide, tahap 1–4) |
| W15 | Laporan teknis (maks 15 halaman, gaya Harvard) + repository Git |
| W16 | Presentasi akhir (15 menit) + Q&A (10 menit) |
| Terus-meneru | Contribution log (mingguan, siapa yang melakukan apa) |

---

## 8. Output yang Diharapkan

- Citra satelit before/after yang sudah diproses dari area Wanam, Food Estate Merauke
- Peta NDVI dan NDWI
- Peta deteksi perubahan yang menunjukkan lahan yang telah dibuka
- Patch yang sudah disegmentasi dengan estimasi luas (hektar)
- Tabel atribut (ID patch, luas, keliling, kompaktitas)
- Metrik akurasi vs ground truth
- Laporan akhir dan slide presentasi

---