"""Pengujian unit & integrasi Tahap 3 (Preprocessing) dan Tahap 4 (Segmentation).

Dapat dijalankan langsung tanpa dependensi eksternal selain NumPy:
    python -m unittest tests/test_stage3_4.py -v

Jika OpenCV, scikit-image, atau rasterio terpasang, pengujian validasi silang
terhadap library juga otomatis dijalankan.

Ditulis oleh: Anggota 2 (Algoritma Pemrosesan Citra — Core DIP)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

# Pastikan root repositori berada pada sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import (
    PreprocessedPair,
    SCL_PALETTE,
    apply_cloud_mask,
    build_scl_masks,
    contrast_stretch_minmax,
    contrast_stretch_percentile,
    decode_scl_rgb,
    make_rgb_composite,
    normalize_temporal_band,
    select_pif_mask,
)
from src.segmentation import (
    adaptive_threshold_library,
    adaptive_threshold_scratch,
    closing_scratch,
    compare_binary_masks,
    compute_change_maps,
    compute_integral_image_scratch,
    compute_ndvi,
    compute_ndwi,
    connected_components_library,
    connected_components_scratch,
    create_structuring_element,
    dilate_scratch,
    erode_scratch,
    filter_small_components,
    morphological_cleanup_library,
    morphological_cleanup_scratch,
    opening_scratch,
    otsu_threshold_library,
    otsu_threshold_scratch,
    quantize_score_uint8,
    run_segmentation_pipeline,
)


class TestStage3Preprocessing(unittest.TestCase):
    """Pengujian fungsi inti Tahap 3: SCL masking, contrast stretch, normalisasi temporal."""

    def test_decode_scl_rgb_and_masks(self) -> None:
        h, w = 4, 6
        rgb = np.zeros((3, h, w), dtype=np.float32)
        # Baris 0: vegetasi (kelas 4), baris 1: awan tebal (kelas 9),
        # baris 2: bayangan awan (kelas 3), baris 3: air (kelas 6)
        row_classes = [4, 9, 3, 6]
        for r, cid in enumerate(row_classes):
            color = np.array(SCL_PALETTE[cid], dtype=np.float32) / 255.0
            rgb[:, r, :] = color[:, None]

        decoded = decode_scl_rgb(rgb)
        for r, cid in enumerate(row_classes):
            self.assertTrue(np.all(decoded[r, :] == cid))

        masks = build_scl_masks(decoded)
        self.assertTrue(np.all(masks["valid_mask"][0, :]))
        self.assertTrue(np.all(~masks["valid_mask"][1, :]))
        self.assertTrue(np.all(masks["cloud_mask"][1:3, :]))
        self.assertTrue(np.all(masks["water_mask"][3, :]))

        band = np.ones((h, w), dtype=np.float32) * 0.25
        masked = apply_cloud_mask(band, masks["valid_mask"])
        self.assertTrue(np.all(np.isnan(masked[1:3, :])))
        self.assertTrue(np.allclose(masked[0, :], 0.25))

    def test_contrast_stretch_percentile_and_minmax(self) -> None:
        rng = np.random.default_rng(42)
        img = rng.uniform(0.05, 0.35, size=(64, 64)).astype(np.float32)
        img[0, 0] = 5.0  # outlier ekstrem (misal awan)
        img[0, 1] = np.nan

        stretched = contrast_stretch_percentile(img, p_low=2.0, p_high=98.0)
        self.assertEqual(stretched.shape, img.shape)
        self.assertGreaterEqual(float(stretched.min()), 0.0)
        self.assertLessEqual(float(stretched.max()), 1.0)
        self.assertEqual(float(stretched[0, 1]), 0.0)  # NaN -> 0

        mm = contrast_stretch_minmax(np.array([[10.0, 20.0], [30.0, 50.0]], dtype=np.float32))
        np.testing.assert_allclose(mm, [[0.0, 0.25], [0.5, 1.0]], atol=1e-6)

        rgb = make_rgb_composite(img, img * 0.8, img * 0.5)
        self.assertEqual(rgb.shape, (64, 64, 3))

    def test_temporal_normalization_pif_recovers_gain_offset(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 100, 100
        before = rng.uniform(0.05, 0.40, size=(h, w)).astype(np.float32)
        # Simulasikan pergeseran radiometrik: after = (before - offset) / gain
        true_gain = 1.25
        true_offset = 0.03
        after = ((before - true_offset) / true_gain).astype(np.float32)

        # Tambahkan patch perubahan besar (10% area) yang bukan PIF
        after[10:40, 10:40] += 0.25
        valid = np.ones((h, w), dtype=bool)

        pif = select_pif_mask(before, after, valid, diff_quantile=0.50)
        # Patch perubahan tidak boleh dominan masuk PIF
        self.assertLess(float(pif[10:40, 10:40].mean()), 0.15)

        for method in ("pif_linear", "zscore", "robust"):
            norm, stats = normalize_temporal_band(
                before, after, valid, method=method, band_name="B04"
            )
            self.assertEqual(norm.shape, before.shape)
            self.assertLess(stats.rmse_after, stats.rmse_before)
            if method == "pif_linear":
                self.assertAlmostEqual(stats.gain, true_gain, delta=0.05)
                self.assertAlmostEqual(stats.offset, true_offset, delta=0.02)


class TestStage4Segmentation(unittest.TestCase):
    """Pengujian algoritma Core DIP (from scratch) dan integrasi Tahap 4."""

    def test_otsu_bimodal_exact_separation(self) -> None:
        rng = np.random.default_rng(123)
        bg = rng.normal(loc=40, scale=8, size=(60, 100))
        fg = rng.normal(loc=190, scale=10, size=(40, 100))
        img = np.clip(np.vstack([bg, fg]), 0, 255).astype(np.uint8)

        res = otsu_threshold_scratch(img)
        self.assertGreater(res.threshold_uint8, 80)
        self.assertLess(res.threshold_uint8, 150)
        # Pemisahan kelas harus hampir sempurna (> 99.5%)
        gt = np.zeros_like(img, dtype=bool)
        gt[60:, :] = True
        comp = compare_binary_masks(res.mask, gt, "Otsu", "GT")
        self.assertGreater(comp.iou, 0.99)

        # Validasi silang dengan library bila terpasang:
        # pada lembah kosong, threshold boleh berbeda di dalam celah namun mask biner harus identik (IoU = 1.0)
        lib_res = otsu_threshold_library(img)
        if lib_res is not None:
            comp_lib = compare_binary_masks(res.mask, lib_res.mask, "Scratch", "Library")
            self.assertEqual(comp_lib.iou, 1.0)

        # Pada distribusi bertumpuk (tanpa lembah nol), threshold numerik juga harus identik (<= 1 bin)
        bg2 = rng.normal(loc=70, scale=28, size=(60, 100))
        fg2 = rng.normal(loc=170, scale=28, size=(40, 100))
        img2 = np.clip(np.vstack([bg2, fg2]), 0, 255).astype(np.uint8)
        res2 = otsu_threshold_scratch(img2)
        lib_res2 = otsu_threshold_library(img2)
        if lib_res2 is not None:
            self.assertLessEqual(abs(res2.threshold_uint8 - lib_res2.threshold_uint8), 1)

    def test_integral_image_and_adaptive_threshold_with_clouds(self) -> None:
        arr = np.arange(1, 26, dtype=np.float64).reshape(5, 5)
        ii = compute_integral_image_scratch(arr)
        # Jumlah submatriks [1:4, 2:5]
        box_sum = ii[4, 5] - ii[1, 5] - ii[4, 2] + ii[1, 2]
        self.assertAlmostEqual(box_sum, float(arr[1:4, 2:5].sum()), places=6)

        # Uji adaptive thresholding pada citra dengan patch kehilangan vegetasi + awan NaN
        score = np.full((80, 80), 0.04, dtype=np.float32)
        score[25:55, 25:55] = 0.55  # blok land clearing
        valid = np.ones((80, 80), dtype=bool)
        valid[0:10, 0:10] = False
        score[~valid] = np.nan

        res = adaptive_threshold_scratch(
            score, valid_mask=valid, window_size=31, offset_c=0.08, min_score=0.15
        )
        self.assertTrue(np.all(~res.mask[~valid]))
        # Bagian tepi & dalam patch harus terdeteksi (karena kontras lokal tinggi)
        self.assertGreater(float(res.mask[25:55, 25:55].mean()), 0.50)
        # Area latar datar tidak boleh memicu false positive
        self.assertEqual(int(res.mask[60:80, 60:80].sum()), 0)

        lib_mask = adaptive_threshold_library(
            quantize_score_uint8(score, valid_mask=valid),
            valid_mask=valid,
            window_size=31,
            offset_c_uint8=20,
            min_uint8=38,
        )
        if lib_mask is not None:
            comp = compare_binary_masks(res.mask, lib_mask, "Scratch", "Lib", valid_mask=valid)
            self.assertGreater(comp.iou, 0.85)

    def test_morphology_scratch_opening_and_closing(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:30, 10:30] = True
        mask[20, 20] = False  # lubang pepper noise di dalam objek
        mask[3, 3] = True     # titik salt noise terisolasi di luar objek

        se1 = create_structuring_element("disk", 1)
        opened = opening_scratch(mask, se1)
        self.assertFalse(opened[3, 3])  # salt noise hilang

        closed = closing_scratch(opened, se1)
        self.assertTrue(closed[20, 20])  # lubang tertutup

        eroded = erode_scratch(mask[10:30, 10:30], se1)
        dilated = dilate_scratch(eroded, se1)
        self.assertEqual(dilated.shape, (20, 20))

        clean_s = morphological_cleanup_scratch(mask, open_radius=1, close_radius=1)
        lib_clean = morphological_cleanup_library(mask, open_radius=1, close_radius=1)
        if lib_clean is not None:
            np.testing.assert_array_equal(clean_s, lib_clean)

    def test_connected_components_u_shape_and_filtering(self) -> None:
        # Buat huruf U (butuh penggabungan Union-Find antar cabang kiri & kanan)
        # ditambah 1 patch terpisah dan 1 noise kecil (4 piksel)
        mask = np.zeros((25, 25), dtype=bool)
        mask[2:12, 2:4] = True     # tiang kiri U
        mask[2:12, 8:10] = True    # tiang kanan U
        mask[10:12, 2:10] = True   # dasar U -> menyatukan kedua tiang!
        mask[16:22, 16:22] = True  # patch besar ke-2 (36 piksel)
        mask[0:2, 20:22] = True    # noise kecil (4 piksel)

        labels, n = connected_components_scratch(mask, connectivity=8)
        self.assertEqual(n, 3)
        # Tiang kiri dan tiang kanan U harus memiliki label yang sama
        self.assertEqual(int(labels[3, 3]), int(labels[3, 9]))

        filtered, relabeled, n_kept = filter_small_components(mask, min_pixels=10)
        self.assertEqual(n_kept, 2)
        self.assertFalse(np.any(filtered[0:2, 20:22]))
        self.assertEqual(int(relabeled.max()), 2)

        lib_ccl = connected_components_library(mask, connectivity=8)
        if lib_ccl is not None:
            self.assertEqual(n, lib_ccl[1])

    def test_end_to_end_synthetic_wanam_pipeline(self) -> None:
        """Simulasi end-to-end Tahap 3 + Tahap 4 menyerupai kondisi Wanam Merauke."""
        rng = np.random.default_rng(2026)
        h, w = 160, 160

        # Baseline 2024: hutan/vegetasi rapat (B04 rendah ~0.03, B08 tinggi ~0.30, B03 ~0.05)
        b02_b = rng.normal(0.025, 0.003, (h, w)).astype(np.float32)
        b03_b = rng.normal(0.050, 0.004, (h, w)).astype(np.float32)
        b04_b = rng.normal(0.030, 0.004, (h, w)).astype(np.float32)
        b08_b = rng.normal(0.300, 0.015, (h, w)).astype(np.float32)

        # Sungai di sisi kiri (B03 > B08 -> NDWI positif)
        river = np.zeros((h, w), dtype=bool)
        river[:, 5:15] = True
        b03_b[river] = 0.10
        b08_b[river] = 0.03

        # Citra 2026 (after): tambah sedikit pergeseran radiometrik + 2 blok land clearing
        b02_a = (b02_b * 1.10 + 0.008).astype(np.float32)
        b03_a = (b03_b * 1.08 + 0.006).astype(np.float32)
        b04_a = (b04_b * 1.12 + 0.005).astype(np.float32)
        b08_a = (b08_b * 0.92 - 0.010).astype(np.float32)

        gt_clearing = np.zeros((h, w), dtype=bool)
        gt_clearing[30:70, 40:85] = True    # blok 1 (1800 piksel = 18 ha)
        gt_clearing[95:130, 90:140] = True  # blok 2 (1750 piksel = 17,5 ha)

        # Area land clearing: B04 naik drastis (tanah terbuka), B08 turun
        b04_a[gt_clearing] = rng.normal(0.140, 0.010, int(gt_clearing.sum())).astype(np.float32)
        b08_a[gt_clearing] = rng.normal(0.160, 0.012, int(gt_clearing.sum())).astype(np.float32)

        # Tambahkan noise salt kecil di luar blok
        b04_a[15, 120] = 0.18
        b08_a[15, 120] = 0.14

        # Mask awan di pojok kanan atas
        cloud = np.zeros((h, w), dtype=bool)
        cloud[0:20, 130:160] = True
        valid = ~cloud

        # Tahap 3: cloud masking + normalisasi temporal PIF
        bands_before = {
            k: apply_cloud_mask(v, valid)
            for k, v in (("B02", b02_b), ("B03", b03_b), ("B04", b04_b), ("B08", b08_b))
        }
        bands_after_raw = {
            k: apply_cloud_mask(v, valid)
            for k, v in (("B02", b02_a), ("B03", b03_a), ("B04", b04_a), ("B08", b08_a))
        }
        bands_after_norm = {}
        norm_stats = []
        for k in bands_before:
            arr_n, st = normalize_temporal_band(
                bands_before[k], bands_after_raw[k], valid, method="pif_linear", band_name=k
            )
            bands_after_norm[k] = apply_cloud_mask(arr_n, valid)
            norm_stats.append(st)

        pair = PreprocessedPair(
            before_id="Wanam01_2024-10-21_sim",
            after_id="Wanam01_2026-08-17_sim",
            bands_before=bands_before,
            bands_after_raw=bands_after_raw,
            bands_after_norm=bands_after_norm,
            scl_before=None,
            scl_after=None,
            valid_mask_before=valid,
            valid_mask_after=valid,
            common_valid_mask=valid,
            water_mask=river,
            rgb_before_stretched=make_rgb_composite(
                bands_before["B04"], bands_before["B03"], bands_before["B02"], valid_mask=valid
            ),
            rgb_after_stretched=make_rgb_composite(
                bands_after_norm["B04"], bands_after_norm["B03"], bands_after_norm["B02"], valid_mask=valid
            ),
            norm_stats=norm_stats,
        )

        # Tahap 4: NDVI/NDWI -> Change Detection -> Otsu vs Adaptive -> Morfologi -> CCL
        seg = run_segmentation_pipeline(
            pair,
            adaptive_window=51,
            adaptive_offset_c=0.08,
            adaptive_min_score=0.18,
            morph_open_radius=1,
            morph_close_radius=2,
            min_patch_pixels=25,
        )

        # Pastikan tepat 2 blok land clearing terdeteksi bersih oleh Otsu + morfologi
        self.assertEqual(seg.otsu_n_patches, 2)
        comp_otsu = compare_binary_masks(
            seg.otsu_clean, gt_clearing, "Otsu Clean", "Ground Truth", valid_mask=seg.analysis_mask
        )
        self.assertGreater(comp_otsu.iou, 0.95)
        # Sungai tidak boleh salah terdeteksi
        self.assertEqual(int(seg.otsu_clean[river].sum()), 0)
        # Awan tidak boleh terdeteksi
        self.assertEqual(int(seg.otsu_clean[cloud].sum()), 0)
        # Titik salt noise tunggal harus sudah hilang setelah morfologi
        self.assertFalse(seg.otsu_clean[15, 120])


if __name__ == "__main__":
    unittest.main()
