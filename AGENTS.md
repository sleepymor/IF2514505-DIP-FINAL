# AGENTS.md — Tugas Besar PCD (Merauke Food Estate)

Instruksi untuk agen AI yang bekerja pada repositori ini.

---

## Tujuan

Menyelesaikan tugas besar mata kuliah Pengolahan Citra Digital (PCD) dengan tema **Food Estate Land Clearing di Merauke**, mengikuti brief resmi dosen (7 tahap pipeline wajib, algoritma from scratch, ground truth evaluasi, laporan maks 15 halaman, presentasi akhir).

---

## Struktur Repositori

- `data/raw/` — Citra satelit asli (Sentinel-2 / Landsat, before & after)
- `data/processed/` — Hasil preprocessing (crop, NDVI, NDWI, cloud mask)
- `data/ground_truth/` — Titik/poligon terlabel untuk evaluasi (100–200 titik)
- `src/` — Kode Python untuk masing-masing tahap pipeline
- `models/` — Model CNN (bonus, opsional)
- `notebooks/` — Notebook reprodusibel (`pipeline.ipynb`)
- `reports/` — Proposal, progress, laporan akhir
- `slides/` — Slide presentasi W14 dan W16
- `logs/` — Contribution log (siapa melakukan apa, tiap minggu)

---

## Pipeline 7 Tahap (wajib terselesaikan)

1. Image Acquisition — AOI, tanggal, channel
2. Dataset Exploration — Statistik, histogram, deteksi cloud
3. Preprocessing — Cropping, cloud masking (SCL), normalisasi temporal
4. Processing & Segmentation — Minimal 2 metode dibandingkan (misal Otsu vs Adaptive), morfologi
5. Feature Extraction — Luas, keliling, kompaktitas, GLCM/LBP
6. Representation & Description — Kontur, peta, tabel atribut (ha, km, m)
7. Analysis & Discussion — IoU, presisi, recall, error analysis

---

## Aturan untuk Agen

1. **Jangan menghapus file yang sudah ada** tanpa konfirmasi dari pengguna.
2. **Semua algoritma core (minimal 2) harus ditulis from scratch** berdasarkan definisi, bukan hanya memanggil library. Bandingkan dengan hasil library.
3. **Ground truth wajib disiapkan** (100–200 titik/poligon) sebelum evaluasi.
4. **Jangan mengubah kode yang sudah ditulis oleh anggota lain** tanpa diskusi terlebih dahulu.
5. **Setiap perubahan signifikan harus dicatat** dalam `logs/contribution.md` dengan nama anggota dan tanggal.
6. **Repository harus reprodusibel** — sertakan README, requirements.txt, dan AOI files (GeoJSON).
7. **Gunakan bahasa Indonesia** untuk komentar kode dan dokumentasi, kecuali ditentukan lain.

---

## Kontak

Pengawas: Dosen PCD  
Kelompok: 3 anggota (GitHub username akan ditambahkan nanti)  
Tanggal dibuat: 19 November 2026