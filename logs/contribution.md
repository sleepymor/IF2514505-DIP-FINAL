# Contribution Log — Tugas Besar PCD (Merauke Food Estate)

| Tanggal | Anggota | Keterangan |
|---------|---------|------------|
| 19 Nov 2026 | Semua | Inisialisasi repositori, README, AGENTS.md, pembagian tugas, initial git commit |
| 03 Des 2026 | Anggota 1 | Membuat 3 notebook EDA self-contained (inventaris, radiometri/indeks, awan/temporal), tabel & figure di `reports/eda/`, deteksi haze 2026-10-11, dan pemilihan pasangan 2024-10-21 → 2026-08-17 |
| 03 Des 2026 | Anggota 2 | Mengimplementasikan Tahap 3 (`src/preprocessing.py`: cropping AOI, alignment grid, cloud masking SCL, contrast stretching, normalisasi temporal PIF) dan Tahap 4 (`src/segmentation.py`: NDVI/NDWI, change detection, Otsu & Adaptive thresholding from scratch, morfologi & CCL from scratch, pembanding library), notebook `notebooks/04_preprocessing_segmentation.ipynb`, serta unit test `tests/test_stage3_4.py` |
| 04 Des 2026 | Anggota 3 | Mengimplementasikan Tahap 5 (`src/features.py`: fitur bentuk from scratch — luas, keliling, kompaktitas, OBB rectangularity, solidity, momen elips; fitur spektral; tekstur GLCM & LBP from scratch + uji sensitivitas Ng & daya pembeda fitur + validasi scikit-image) dan Tahap 6 (`src/representation.py`: kontur Moore-Neighbor & Freeman 8-Direction Chain Code from scratch + validasi OpenCV, Boundary Signature, Fourier Descriptors, tabel atribut fisik ha/km/m, ekspor GeoJSON, peta kartografis berlegenda/skala/atribusi), notebook `notebooks/05_features_representation.ipynb`, keluaran di `reports/stage5_6/`, serta unit test `tests/test_stage5_6.py` |

---