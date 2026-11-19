# Pembagian Tugas Proyek — Digital Image Processing

**Topik:** Pemrosesan Citra Digital — Pembukaan Lahan Food Estate Merauke  
**Tanggal:** 19 November 2026

---

## Anggota 1 — Pengumpulan Data & Preprocessing Citra

Mencari dan mendownload citra satelit (Sentinel-2 / Landsat 8/9) wilayah Merauke, periode sebelum dan sesudah pembukaan lahan  
Memotong citra sesuai area Food Estate Merauke (AOI)  
Radiometric dan atmospheric correction sederhana  
Menyusun citra waktu-tempo agar dapat dibandingkan  
Image differencing / change detection antara citra sebelum dan sesudah  
Perhitungan indeks vegetasi (NDVI)

**Output:** Citra siap olah, hasil change detection, peta NDVI, dokumentasi sumber data dan tanggal citra

---

## Anggota 2 — Algoritma Pemrosesan Citra (Core DIP)

Thresholding dan segmentasi untuk memisahkan lahan terbuka  
Edge detection (Canny/Sobel) untuk deteksi tepi blok perkebunan/jalan  
Operasi morfologi (erosion/dilation) untuk membersihkan noise

**Output:** Kode Python (OpenCV / scikit-image / rasterio), hasil citra deteksi, metrik akurasi

---

## Anggota 3 — Integrasi Model Deep Learning & Dokumentasi

Mengintegrasikan model deep learning (misalnya CNN / U-Net) untuk klasifikasi atau segmentasi pembukaan lahan  
Pelatihan dan validasi model dengan citra yang sudah diolah oleh Anggota 1 dan 2  
Membuat visualisasi perbandingan citra (before/after, heatmap, peta luas lahan)  
Menghitung estimasi luas lahan yang telah dibuka (konversi pixel ke hektar)  
Menyusun laporan akhir dan presentasi

**Output:** Model deep learning terlatih, hasil prediksi segmentasi, laporan akhir, slide presentasi, video/demo hasil deteksi

---