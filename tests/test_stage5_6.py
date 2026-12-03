"""Pengujian unit & integrasi Tahap 5 (Feature Extraction) dan Tahap 6 (Representation).

Dapat dijalankan dengan:
    python -m unittest tests/test_stage5_6.py -v

Jika scikit-image, OpenCV, atau matplotlib terpasang, pengujian validasi silang
terhadap library serta pengujian rendering peta & ekspor GeoJSON juga ikut dijalankan.

Ditulis oleh: Anggota 3 (Ekstraksi Fitur, Representasi & Dokumentasi)
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Pastikan root repositori berada pada sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (
    classify_patch_regularity,
    classify_patch_size,
    compute_convex_hull_area_pixels,
    compute_glcm_library,
    compute_glcm_scratch,
    compute_label_bboxes_scratch,
    compute_lbp_scratch,
    compute_perimeter_scratch,
    compute_shape_moments_scratch,
    extract_glcm_features_scratch,
    extract_lbp_features_scratch,
    quantize_gray_levels_scratch,
    run_feature_extraction_pipeline,
)
from src.preprocessing import PreprocessedPair
from src.representation import (
    compute_boundary_signature_scratch,
    compute_fourier_descriptors_scratch,
    export_patches_geojson,
    extract_contour_library,
    freeman_chain_code_scratch,
    plot_contour_descriptors_gallery,
    plot_feature_analysis_summary,
    plot_land_clearing_map,
    reconstruct_contour_from_fourier,
    run_representation_pipeline,
    trace_outer_contour_scratch,
)
from src.segmentation import run_segmentation_pipeline


class TestStage5FeatureExtraction(unittest.TestCase):
    """Pengujian fitur bentuk, GLCM, dan LBP from scratch beserta validasi library."""

    def test_shape_features_square_circle_and_corridor(self) -> None:
        # 1. Persegi 20x20 piksel pada resolusi 10m -> luas 4.00 ha
        sq = np.ones((20, 20), dtype=bool)
        perim_px, perim_m = compute_perimeter_scratch(sq, dx=10.0, dy=10.0)
        area_m2 = 400 * 100.0
        comp = (4.0 * math.pi * area_m2) / (perim_m * perim_m)
        hull_area = compute_convex_hull_area_pixels(sq)
        solidity = 400.0 / hull_area
        rows, cols = np.nonzero(sq)
        mom = compute_shape_moments_scratch(rows, cols, pixel_size_m=10.0)
        obb_rect = 400.0 / mom["obb_area_px"]

        self.assertAlmostEqual(hull_area, 400.0, delta=1e-6)
        self.assertAlmostEqual(solidity, 1.0, delta=1e-6)
        self.assertAlmostEqual(comp, math.pi / 4.0, delta=0.05)
        self.assertLess(mom["eccentricity"], 0.05)
        self.assertGreater(obb_rect, 0.95)
        self.assertEqual(
            classify_patch_regularity(comp, obb_rect, mom["aspect_ratio"], solidity),
            "Beraturan (Blok Geometris)",
        )
        self.assertEqual(classify_patch_size(4.0), "1–5 ha")

        # 2. Lingkaran radius 25 -> lebih kompak secara signifikan daripada persegi
        yy, xx = np.ogrid[-30:31, -30:31]
        circle = (yy * yy + xx * xx) <= 25 * 25
        _, c_perim_m = compute_perimeter_scratch(circle, dx=10.0, dy=10.0)
        c_area_m2 = float(np.sum(circle)) * 100.0
        c_comp = (4.0 * math.pi * c_area_m2) / (c_perim_m * c_perim_m)
        self.assertGreater(c_comp, 0.85)
        self.assertGreater(c_comp, comp)
        self.assertLessEqual(c_comp, 1.02)

        # 3. Koridor memanjang 100x6 (jalan/kanal)
        corr = np.ones((6, 100), dtype=bool)
        _, corr_perim_m = compute_perimeter_scratch(corr, dx=10.0, dy=10.0)
        corr_area_m2 = float(np.sum(corr)) * 100.0
        corr_comp = (4.0 * math.pi * corr_area_m2) / (corr_perim_m * corr_perim_m)
        r_c, c_c = np.nonzero(corr)
        mom_c = compute_shape_moments_scratch(r_c, c_c, pixel_size_m=10.0)
        self.assertGreater(mom_c["aspect_ratio"], 10.0)
        self.assertGreater(mom_c["eccentricity"], 0.98)
        self.assertEqual(
            classify_patch_regularity(corr_comp, 0.95, mom_c["aspect_ratio"], 1.0),
            "Koridor / Memanjang",
        )

    def test_obb_rectangularity_invariant_to_45deg_rotation(self) -> None:
        # Persegi panjang 40x16 diputar 45 derajat di dalam grid 80x80
        yy, xx = np.mgrid[-40:40, -40:40]
        u = (xx + yy) / math.sqrt(2.0)
        v = (-xx + yy) / math.sqrt(2.0)
        rot_rect = (np.abs(u) <= 20.0) & (np.abs(v) <= 8.0)

        rows, cols = np.nonzero(rot_rect)
        area_px = float(rows.size)
        bbox_area = float((rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1))
        axis_rect = area_px / bbox_area
        mom = compute_shape_moments_scratch(rows, cols, pixel_size_m=10.0)
        obb_rect = area_px / mom["obb_area_px"]

        # Axis-aligned turun drastis (~0.45), tetapi OBB tetap sangat tinggi (>0.90)
        self.assertLess(axis_rect, 0.60)
        self.assertGreater(obb_rect, 0.90)

    def test_glcm_scratch_matches_skimage_exact_and_respects_mask(self) -> None:
        rng = np.random.default_rng(2026)
        img = rng.integers(0, 16, size=(48, 48), dtype=np.uint8)

        glcm_s = compute_glcm_scratch(
            img, levels=16, distances=(1,), angles_deg=(0, 45, 90, 135), mask=None
        )
        feat_s = extract_glcm_features_scratch(glcm_s)

        # Setiap slice probabilitas harus berjumlah tepat 1.0 dan simetris
        for ai in range(4):
            mat = glcm_s[:, :, 0, ai]
            self.assertAlmostEqual(float(mat.sum()), 1.0, places=10)
            np.testing.assert_allclose(mat, mat.T, atol=1e-12)

        # Validasi silang eksak dengan skimage.feature.graycomatrix bila tersedia
        lib_out = compute_glcm_library(
            img, levels=16, distances=(1,), angles_deg=(0, 45, 90, 135)
        )
        if lib_out is not None:
            np.testing.assert_allclose(glcm_s, lib_out["glcm"], atol=1e-10)
            for prop_name, lib_val in lib_out["features"].items():
                self.assertAlmostEqual(getattr(feat_s, prop_name), lib_val, places=10)

        # Uji mask: area di dalam mask konstan (=7), di luar mask noise ekstrem (0..15)
        masked_img = img.copy()
        mask = np.zeros((48, 48), dtype=bool)
        mask[12:36, 12:36] = True
        masked_img[mask] = 7

        glcm_m = compute_glcm_scratch(masked_img, levels=16, distances=(1,), angles_deg=(0, 45, 90, 135), mask=mask)
        feat_m = extract_glcm_features_scratch(glcm_m)
        self.assertAlmostEqual(feat_m.contrast, 0.0, places=10)
        self.assertAlmostEqual(feat_m.homogeneity, 1.0, places=10)
        self.assertAlmostEqual(feat_m.energy, 1.0, places=10)
        self.assertAlmostEqual(feat_m.entropy, 0.0, places=10)

    def test_lbp_scratch_constant_vs_textured(self) -> None:
        const_img = np.full((30, 30), 0.5, dtype=np.float32)
        lbp_const = compute_lbp_scratch(const_img)
        # Semua tetangga >= pusat -> 8 bit = 1 -> 255
        self.assertTrue(np.all(lbp_const == 255))
        f_const = extract_lbp_features_scratch(lbp_const)
        self.assertAlmostEqual(f_const.lbp_entropy, 0.0, places=10)
        self.assertAlmostEqual(f_const.lbp_uniform_ratio, 1.0, places=10)

        rng = np.random.default_rng(99)
        noisy = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
        lbp_noisy = compute_lbp_scratch(noisy)
        f_noisy = extract_lbp_features_scratch(lbp_noisy)
        self.assertGreater(f_noisy.lbp_entropy, 4.0)
        self.assertLess(f_noisy.lbp_uniform_ratio, 0.6)

    def test_quantize_and_label_bboxes(self) -> None:
        arr = np.linspace(-0.2, 0.9, 100, dtype=np.float32).reshape(10, 10)
        q = quantize_gray_levels_scratch(arr, levels=16, vmin=-0.2, vmax=0.9)
        self.assertEqual(int(q.min()), 0)
        self.assertEqual(int(q.max()), 15)

        labels = np.zeros((20, 20), dtype=np.int32)
        labels[2:5, 3:7] = 1
        labels[10:15, 12:18] = 2
        bboxes = compute_label_bboxes_scratch(labels)
        self.assertEqual(bboxes[1], (2, 3, 5, 7))
        self.assertEqual(bboxes[2], (10, 12, 15, 18))


class TestStage6Representation(unittest.TestCase):
    """Pengujian kontur Moore-Neighbor, Chain Code, Signature, dan Fourier Descriptors."""

    def test_moore_contour_and_freeman_chain_code_square_and_rotation(self) -> None:
        # Persegi panjang 10 x 6 (tinggi 6, lebar 10)
        rect = np.zeros((20, 20), dtype=bool)
        rect[5:11, 4:14] = True

        contour = trace_outer_contour_scratch(rect)
        cc = freeman_chain_code_scratch(contour, dx_m=10.0, dy_m=10.0)

        # Jumlah langkah kontur luar persegi panjang 6x10: 2*(9 + 5) = 28
        self.assertEqual(len(contour), 28)
        self.assertEqual(len(cc["chain_code"]), 28)
        self.assertAlmostEqual(cc["chain_length_px"], 28.0, places=6)
        self.assertAlmostEqual(cc["chain_length_m"], 280.0, places=6)
        self.assertAlmostEqual(cc["orthogonal_ratio"], 1.0, places=6)

        # Uji invariansi rotasi 90 derajat pada First Difference:
        # histogram first difference harus identik ketika bentuk diputar 90 derajat!
        rect_rot90 = np.rot90(rect)
        contour_rot = trace_outer_contour_scratch(rect_rot90)
        cc_rot = freeman_chain_code_scratch(contour_rot, dx_m=10.0, dy_m=10.0)
        hist_orig = np.bincount(cc["first_difference"], minlength=8)
        hist_rot = np.bincount(cc_rot["first_difference"], minlength=8)
        np.testing.assert_array_equal(hist_orig, hist_rot)

        # Validasi silang terhadap OpenCV / scikit-image bila terpasang
        lib_out = extract_contour_library(rect)
        if lib_out is not None:
            rel_diff = abs(cc["chain_length_px"] - lib_out["perimeter_px"]) / lib_out["perimeter_px"]
            self.assertLess(rel_diff, 0.15)

    def test_fourier_descriptors_invariance_and_reconstruction(self) -> None:
        # Persegi panjang dasar 24x12 pada posisi A
        img_a = np.zeros((80, 80), dtype=bool)
        img_a[10:22, 10:34] = True
        c_a = trace_outer_contour_scratch(img_a)
        r_a, col_a = np.nonzero(img_a)
        fd_a = compute_fourier_descriptors_scratch(c_a, float(r_a.mean()), float(col_a.mean()), n_samples=128)

        # Persegi panjang identik digeser ke posisi B dan diskalakan 2x (48x24)
        img_b = np.zeros((120, 120), dtype=bool)
        img_b[40:64, 30:78] = True
        c_b = trace_outer_contour_scratch(img_b)
        r_b, col_b = np.nonzero(img_b)
        fd_b = compute_fourier_descriptors_scratch(c_b, float(r_b.mean()), float(col_b.mean()), n_samples=128)

        # Harmonik rendah ternormalisasi harus sangat dekat (invarian translasi & skala)
        np.testing.assert_allclose(fd_a["magnitudes_norm"][:8], fd_b["magnitudes_norm"][:8], atol=0.05)

        # Rekonstruksi dengan M=16 harus lebih presisi (RMSE <=) dibanding M=8
        self.assertLessEqual(fd_a["recon_rmse_16_m"], fd_a["recon_rmse_8_m"] + 1e-6)
        rec = reconstruct_contour_from_fourier(fd_a["fft_coeffs"], 16, float(r_a.mean()), float(col_a.mean()))
        self.assertEqual(rec.shape, (128, 2))

        # Boundary signature untuk lingkaran harus hampir datar (radial_cv ~ 0)
        yy, xx = np.ogrid[-30:31, -30:31]
        circle = (yy * yy + xx * xx) <= 22 * 22
        c_circ = trace_outer_contour_scratch(circle)
        rc, cc_idx = np.nonzero(circle)
        _, rad_norm, rad_cv = compute_boundary_signature_scratch(
            c_circ, float(rc.mean()), float(cc_idx.mean()), n_samples=128
        )
        self.assertEqual(rad_norm.shape, (128,))
        self.assertLess(rad_cv, 0.03)

    def test_end_to_end_stage3_to_stage6_synthetic_wanam(self) -> None:
        """Simulasi penuh Tahap 3 -> 4 -> 5 -> 6 termasuk ekspor CSV, GeoJSON, & peta."""
        rng = np.random.default_rng(77)
        h, w = 140, 140

        # Vegetasi awal rapat di seluruh AOI
        b02_b = rng.normal(0.03, 0.004, size=(h, w)).astype(np.float32)
        b03_b = rng.normal(0.05, 0.005, size=(h, w)).astype(np.float32)
        b04_b = rng.normal(0.04, 0.004, size=(h, w)).astype(np.float32)
        b08_b = rng.normal(0.36, 0.015, size=(h, w)).astype(np.float32)

        b02_a = b02_b.copy()
        b03_a = b03_b.copy()
        b04_a = b04_b.copy()
        b08_a = b08_b.copy()

        # Tambahkan 2 blok pembukaan lahan persegi panjang (beraturan) + 1 koridor jalan
        blocks = [
            (slice(15, 55), slice(15, 65)),   # 40x50 px = 20 ha
            (slice(75, 110), slice(20, 55)),  # 35x35 px = 12.25 ha
            (slice(60, 68), slice(70, 130)),  # 8x60 px = 4.8 ha (koridor memanjang)
        ]
        for rs, cs in blocks:
            b02_a[rs, cs] = rng.normal(0.11, 0.008, size=b02_a[rs, cs].shape).astype(np.float32)
            b03_a[rs, cs] = rng.normal(0.14, 0.010, size=b03_a[rs, cs].shape).astype(np.float32)
            b04_a[rs, cs] = rng.normal(0.22, 0.012, size=b04_a[rs, cs].shape).astype(np.float32)
            b08_a[rs, cs] = rng.normal(0.24, 0.012, size=b08_a[rs, cs].shape).astype(np.float32)

        valid = np.ones((h, w), dtype=bool)
        water = np.zeros((h, w), dtype=bool)
        rgb_b = np.clip(np.stack([b04_b, b03_b, b02_b], axis=-1) * 3.0, 0.0, 1.0)
        rgb_a = np.clip(np.stack([b04_a, b03_a, b02_a], axis=-1) * 3.0, 0.0, 1.0)

        prep = PreprocessedPair(
            before_id="Wanam01_2024-10-21",
            after_id="Wanam01_2026-08-17",
            bands_before={"B02": b02_b, "B03": b03_b, "B04": b04_b, "B08": b08_b},
            bands_after_raw={"B02": b02_a, "B03": b03_a, "B04": b04_a, "B08": b08_a},
            bands_after_norm={"B02": b02_a, "B03": b03_a, "B04": b04_a, "B08": b08_a},
            scl_before=None,
            scl_after=None,
            valid_mask_before=valid,
            valid_mask_after=valid,
            common_valid_mask=valid,
            water_mask=water,
            rgb_before_stretched=rgb_b,
            rgb_after_stretched=rgb_a,
        )

        seg = run_segmentation_pipeline(prep, min_patch_pixels=25)
        self.assertEqual(seg.otsu_n_patches, 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            feat = run_feature_extraction_pipeline(
                prep,
                seg,
                method="otsu",
                glcm_levels=16,
                output_csv_path=tmp / "features.csv",
            )
            self.assertEqual(feat.n_patches, 3)
            self.assertTrue((tmp / "features.csv").exists())
            # Luas total harus mendekati 20 + 12.25 + 4.8 = 37.05 ha
            total_ha = sum(r.area_ha for r in feat.records)
            self.assertAlmostEqual(total_ha, 37.05, delta=1.5)
            # Uji sensitivitas & separabilitas harus terisi
            self.assertEqual(len(feat.sensitivity_glcm), 3)
            self.assertGreater(len(feat.class_separability), 0)
            # Jika skimage tersedia, GLCM harus cocok eksak
            if "glcm" in feat.library_checks:
                self.assertTrue(feat.library_checks["glcm"]["exact_match"])

            rep = run_representation_pipeline(
                prep,
                seg,
                feat,
                output_tables_dir=tmp / "tables",
                output_geojson_path=tmp / "patches.geojson",
            )
            self.assertEqual(len(rep.descriptors), 3)
            self.assertEqual(len(rep.attribute_rows), 3)
            self.assertAlmostEqual(rep.aoi_summary["total_cleared_area_ha"], total_ha, places=4)
            self.assertTrue((tmp / "tables" / "patch_attributes_otsu.csv").exists())
            self.assertTrue((tmp / "patches.geojson").exists())

            gj = json.loads((tmp / "patches.geojson").read_text(encoding="utf-8"))
            self.assertEqual(gj["type"], "FeatureCollection")
            self.assertEqual(len(gj["features"]), 3)

            # Uji rendering 3 visualisasi (non-interaktif)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig1 = plot_land_clearing_map(prep, seg, feat, rep, output_path=tmp / "map.png", dpi=80)
            fig2 = plot_contour_descriptors_gallery(prep, feat, rep, top_n=2, output_path=tmp / "gallery.png", dpi=80)
            fig3 = plot_feature_analysis_summary(feat, rep, output_path=tmp / "summary.png", dpi=80)
            plt.close(fig1)
            plt.close(fig2)
            plt.close(fig3)
            self.assertTrue((tmp / "map.png").exists())
            self.assertTrue((tmp / "gallery.png").exists())
            self.assertTrue((tmp / "summary.png").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
