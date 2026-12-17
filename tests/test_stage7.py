"""Pengujian unit Tahap 7 (Analysis & Discussion) menggunakan mask sintetis.

Tidak bergantung pada data citra mentah. Dapat dijalankan dengan:
    python -m unittest tests/test_stage7.py -v

Ditulis oleh: Anggota 3 (Analisis, Evaluasi & Dokumentasi)
"""

from __future__ import annotations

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

from src.analysis import (
    ConfusionMatrix,
    GroundTruthPoint,
    analyze_errors,
    boundary_metrics_scratch,
    build_reference_objects,
    compute_binary_metrics,
    confusion_matrix_scratch,
    distance_transform_scratch,
    extract_boundary_scratch,
    load_ground_truth_geojson,
    match_objects_scratch,
    mcnemar_test_scratch,
    reference_delineation_mask,
    save_ground_truth_geojson,
    stratified_ratio_estimate,
    threshold_sensitivity,
    wilson_interval,
    LABEL_CLEARED,
    LABEL_INTACT,
    LABEL_NOT_ASSESSABLE,
    LABEL_WATER,
    STRATA_DEFINITION,
)


def _dummy_point(
    point_id: int,
    row: int,
    col: int,
    stratum: str,
    label: str,
    loss_score: float,
    role: str = "analysis",
) -> GroundTruthPoint:
    """Membuat satu titik GT sintetis untuk pengujian."""
    return GroundTruthPoint(
        point_id=point_id, row=row, col=col, lon=None, lat=None,
        stratum=stratum, role=role, label=label, label_source="rule",
        confidence="high", note="", ndvi_before=0.7, ndvi_after=0.3,
        delta_ndvi=-0.4, delta_ndwi=0.2, brightness_after=0.08,
        loss_score=loss_score, scl_after=4,
    )


class TestStage7Metrics(unittest.TestCase):
    """Pengujian confusion matrix, metrik biner, statistik, dan estimasi strata."""

    def test_confusion_matrix_and_metrics_exact(self) -> None:
        gt = np.zeros((4, 4), dtype=bool)
        pred = np.zeros((4, 4), dtype=bool)
        gt[:2, :2] = True          # 4 positif GT
        pred[:1, :2] = True        # 2 TP
        pred[0, 2] = True          # 1 FP
        pred[1, 2] = True          # 1 FP (total pred positif 4? cek di bawah)
        # Ubah skenario eksplisit:
        gt = np.array([
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=bool)
        pred = np.array([
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ], dtype=bool)
        cm = confusion_matrix_scratch(gt, pred)
        self.assertEqual((cm.tp, cm.fp, cm.fn, cm.tn), (4, 1, 0, 11))
        self.assertEqual(cm.n, 16)

        m = compute_binary_metrics(cm)
        self.assertAlmostEqual(m.precision, 4 / 5)
        self.assertAlmostEqual(m.recall, 1.0)
        self.assertAlmostEqual(m.f1, 8 / 9)
        self.assertAlmostEqual(m.iou, 4 / 5)
        self.assertAlmostEqual(m.dice, 8 / 9)
        self.assertAlmostEqual(m.accuracy, 15 / 16)
        self.assertAlmostEqual(m.specificity, 11 / 12)
        self.assertAlmostEqual(m.balanced_accuracy, 0.5 * (1.0 + 11 / 12))

    def test_confusion_valid_mask_limits_area(self) -> None:
        gt = np.ones((3, 3), dtype=bool)
        pred = np.ones((3, 3), dtype=bool)
        valid = np.zeros((3, 3), dtype=bool)
        valid[:2, :2] = True
        cm = confusion_matrix_scratch(gt, pred, valid)
        self.assertEqual(cm.tp, 4)
        self.assertEqual(cm.n, 4)

    def test_metrics_zero_division_safe(self) -> None:
        m = compute_binary_metrics(ConfusionMatrix(tp=0, fp=0, fn=0, tn=0))
        self.assertEqual(m.precision, 0.0)
        self.assertEqual(m.recall, 0.0)
        self.assertEqual(m.iou, 0.0)

    def test_wilson_interval(self) -> None:
        low, high = wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertAlmostEqual(low, 0.4038, delta=0.002)
        self.assertAlmostEqual(high, 0.5962, delta=0.002)
        low0, high0 = wilson_interval(0, 10)
        self.assertEqual(low0, 0.0)
        self.assertGreater(high0, 0.0)

    def test_stratified_ratio_estimate(self) -> None:
        strata = ["a"] * 4 + ["b"] * 4
        # Strata a: 2/4 positif; strata b: 4/4 positif
        numerator = [1, 1, 0, 0, 1, 1, 1, 1]
        denominator = [1] * 8
        population = {"a": 1000, "b": 100}
        est = stratified_ratio_estimate(strata, population, numerator, denominator)
        expected = (1000 * 0.5 + 100 * 1.0) / 1100.0
        self.assertAlmostEqual(est.estimate, expected, places=6)
        self.assertGreater(est.std_error, 0.0)
        self.assertLessEqual(est.ci_low, est.estimate)
        self.assertGreaterEqual(est.ci_high, est.estimate)

    def test_stratified_perfect_recall_zero_se(self) -> None:
        strata = ["a"] * 3 + ["b"] * 3
        numerator = [1, 1, 1, 1, 1, 1]
        denominator = [1] * 6
        est = stratified_ratio_estimate(strata, {"a": 500, "b": 100}, numerator, denominator)
        self.assertAlmostEqual(est.estimate, 1.0)
        self.assertAlmostEqual(est.std_error, 0.0)
        self.assertAlmostEqual(est.ci_high, 1.0)

    def test_mcnemar(self) -> None:
        # b=25 (A benar B salah), c=9 (A salah B benar)
        correct_a = np.array([True] * 25 + [False] * 9, dtype=bool)
        correct_b = np.array([False] * 25 + [True] * 9, dtype=bool)
        result = mcnemar_test_scratch(correct_a, correct_b)
        self.assertEqual(result["b"], 25)
        self.assertEqual(result["c"], 9)
        expected_chi2 = (abs(25 - 9) - 1) ** 2 / 34.0
        self.assertAlmostEqual(result["statistic"], expected_chi2, places=6)
        self.assertLess(result["p_value"], 0.05)
        self.assertTrue(result["significant_5pct"])

        same = mcnemar_test_scratch([True, False], [True, False])
        self.assertEqual(same["p_value"], 1.0)


class TestStage7Geometry(unittest.TestCase):
    """Pengujian distance transform, batas, dan pencocokan objek."""

    def test_distance_transform_single_pixel(self) -> None:
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        dist = distance_transform_scratch(mask)
        self.assertEqual(dist[2, 2], 0.0)
        self.assertAlmostEqual(dist[2, 4], 2.0)
        self.assertAlmostEqual(dist[0, 2], 2.0)
        self.assertAlmostEqual(dist[0, 0], 2.0 * math.sqrt(2.0), places=6)

    def test_distance_transform_empty(self) -> None:
        dist = distance_transform_scratch(np.zeros((3, 3), dtype=bool))
        self.assertTrue(np.all(np.isnan(dist)))

    def test_boundary_extract_and_identical_metrics(self) -> None:
        mask = np.ones((7, 7), dtype=bool)
        boundary = extract_boundary_scratch(mask)
        self.assertEqual(int(boundary.sum()), 7 * 7 - 5 * 5)
        result = boundary_metrics_scratch(mask, mask, pixel_size_m=10.0, tolerance_px=2.0)
        self.assertAlmostEqual(result["boundary_f1"], 1.0)
        self.assertAlmostEqual(result["boundary_precision"], 1.0)
        self.assertAlmostEqual(result["boundary_recall"], 1.0)
        self.assertAlmostEqual(result["mean_distance_pred_to_ref_m"], 0.0)
        self.assertAlmostEqual(result["hd95_pred_to_ref_m"], 0.0)

    def test_match_objects_shifted_squares(self) -> None:
        ref = np.zeros((24, 24), dtype=np.int32)
        pred = np.zeros((24, 24), dtype=np.int32)
        ref[2:8, 2:8] = 1
        ref[14:20, 14:20] = 2
        pred[2:8, 3:9] = 1        # geser 1 piksel ke kanan
        pred[15:21, 14:20] = 2    # geser 1 piksel ke bawah
        matches, summary = match_objects_scratch(pred, ref, 2, 2, pixel_size_m=10.0, min_iou=0.5)
        self.assertEqual(len(matches), 2)
        expected_iou = 30.0 / (36.0 + 36.0 - 30.0)
        self.assertAlmostEqual(matches[0].iou, expected_iou, places=6)
        self.assertAlmostEqual(summary["object_precision"], 1.0)
        self.assertAlmostEqual(summary["object_recall"], 1.0)
        self.assertAlmostEqual(summary["object_f1"], 1.0)
        self.assertAlmostEqual(matches[0].centroid_distance_m, 10.0, places=4)

    def test_reference_objects_filter_small(self) -> None:
        mask = np.zeros((20, 20), dtype=bool)
        mask[2:7, 2:7] = True       # 25 piksel (batas lolos)
        mask[12:14, 12:14] = True   # 4 piksel (dibuang)
        clean, labels, n = build_reference_objects(mask, min_pixels=25)
        self.assertEqual(n, 1)
        self.assertEqual(int(clean.sum()), 25)
        self.assertEqual(int(labels.max()), 1)


class TestStage7RecordsAndSensitivity(unittest.TestCase):
    """Pengujian GeoJSON ground truth dan sensitivitas ambang."""

    def test_geojson_roundtrip(self) -> None:
        points = [
            GroundTruthPoint(
                point_id=1, row=10, col=20, lon=140.5, lat=-8.25, stratum="strong",
                role="analysis", label=LABEL_CLEARED, label_source="visual_review",
                confidence="high", note="uji", ndvi_before=0.7, ndvi_after=0.25,
                delta_ndvi=-0.45, delta_ndwi=0.3, brightness_after=0.09,
                loss_score=0.45, scl_after=4,
            ),
            GroundTruthPoint(
                point_id=2, row=1, col=2, lon=140.51, lat=-8.26, stratum="cloud",
                role="diagnostic", label=LABEL_NOT_ASSESSABLE, label_source="rule",
                confidence="high", note="awan", ndvi_before=float("nan"),
                ndvi_after=float("nan"), delta_ndvi=float("nan"),
                delta_ndwi=float("nan"), brightness_after=float("nan"),
                loss_score=float("nan"), scl_after=9,
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gt.geojson"
            save_ground_truth_geojson(points, path)
            loaded = load_ground_truth_geojson(path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].label, LABEL_CLEARED)
            self.assertEqual(loaded[0].label_source, "visual_review")
            self.assertAlmostEqual(loaded[0].lon, 140.5, places=6)
            self.assertEqual(loaded[1].label, LABEL_NOT_ASSESSABLE)
            self.assertTrue(math.isnan(loaded[1].loss_score))

    def test_threshold_sensitivity_best_f1(self) -> None:
        points = []
        # Strata strong: 4 cleared dengan loss 0.6, 1 intact loss 0.1
        # Strata weak: 2 intact loss 0.05, 1 cleared loss 0.3
        specs = [
            ("strong", LABEL_CLEARED, 0.6), ("strong", LABEL_CLEARED, 0.6),
            ("strong", LABEL_CLEARED, 0.6), ("strong", LABEL_CLEARED, 0.6),
            ("strong", LABEL_INTACT, 0.1),
            ("weak", LABEL_INTACT, 0.05), ("weak", LABEL_INTACT, 0.05),
            ("weak", LABEL_CLEARED, 0.3),
        ]
        for i, (stratum, label, loss) in enumerate(specs, start=1):
            points.append(_dummy_point(i, 0, 0, stratum, label, loss))
        rows, summary = threshold_sensitivity(points, thresholds=[0.05, 0.2, 0.4])
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary["n_points"], 8)
        self.assertEqual(summary["n_positive"], 5)
        best = max(rows, key=lambda r: r["f1"])
        self.assertAlmostEqual(summary["best_f1"], best["f1"])
        self.assertGreater(summary["average_precision"], 0.5)

    def test_gt_points_exclude_diagnostic_in_threshold(self) -> None:
        points = [
            _dummy_point(1, 0, 0, "strong", LABEL_CLEARED, 0.6, role="analysis"),
            _dummy_point(2, 0, 1, "cloud", LABEL_NOT_ASSESSABLE, 0.0, role="diagnostic"),
        ]
        rows, summary = threshold_sensitivity(points, thresholds=[0.2])
        self.assertEqual(summary["n_points"], 1)
        self.assertEqual(rows[0]["tp"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
