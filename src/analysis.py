"""Tahap 7: Analysis & Discussion (Merauke Food Estate — Wanam)

Modul ini menutup pipeline 7 tahap dengan evaluasi kuantitatif terhadap ground
truth, analisis error, perbandingan metode, dan penyusunan angka-angka yang
menjawab pertanyaan penelitian:

  7.1 Ground Truth Semi-Otomatis + Review Visual
      - Sampling acak berlapis (stratified random sampling) 100–200 titik pada
        strata skor kehilangan vegetasi (`loss_score`), sehingga proporsi tiap
        strata diketahui dan estimasi luas dapat dibobot kembali (Olofsson dkk.,
        2014).
      - Pelabelan awal memakai aturan referensi independen: NDVI awal tinggi,
        NDVI akhir rendah, penurunan NDVI kuat, kecerahan visible meningkat, dan
        NDWI naik (tanah terbuka). Kelas: `cleared`, `intact`, `water`,
        `not_assessable`.
      - Lembar review visual (montase chip before/after/dNDVI) disediakan agar
        label dapat dikoreksi manual; hasil koreksi disimpan di GeoJSON.

  7.2 Peta Referensi (rule-based) untuk Evaluasi Tingkat Objek
      - Delineasi ulang sederhana dengan ambang tetap (bukan hasil Otsu/Adaptive)
        sebagai pembanding tingkat piksel & objek.

  7.3 Metrik Akurasi (FROM SCRATCH)
      - Confusion matrix, IoU, Dice, presisi, recall, F1, akurasi, spesifisitas,
        NPV, balanced accuracy, MCC, Cohen's kappa, commission & omission error.
      - Estimasi akurasi/luas berbobot strata + standard error + 95% CI
        (ratio estimator dengan delta method).
      - Wilson interval, uji McNemar untuk membandingkan dua metode.

  7.4 Metrik Tingkat Objek & Batas
      - Pencocokan objek berbasis IoU (greedy, from scratch), presisi/recall/F1
        objek, galat luas, jarak centroid.
      - Boundary F1 dengan toleransi jarak memakai Distance Transform chamfer
        (two-pass, from scratch), plus rata-rata jarak & HD95.

  7.5 Analisis Error
      - Atribusi penyebab False Positive (kekeringan musiman, tanah basah,
        ambang terlalu rendah, tepi berlebih) dan False Negative (regrowth,
        ambang terlalu tinggi, objek kecil, tepi terpotong).
      - Tabel & peta error, patch dengan komisi/omisi terbesar.

  7.6 Sensitivitas Ambang & Diskusi
      - Kurva precision–recall terhadap ambang `loss_score`, ambang F1 optimal,
        average precision, perbandingan dengan ambang Otsu.
      - Ringkasan headline yang menjawab pertanyaan penelitian + kaitan isu nyata.

Seluruh algoritma inti (confusion matrix, metrik, distance transform, pencocokan
objek, estimator stratifikasi) ditulis FROM SCRATCH dengan NumPy; library hanya
dipakai untuk I/O raster/vektor dan visualisasi.

Ditulis oleh: Anggota 3 (Analisis, Evaluasi & Dokumentasi)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    from rasterio.warp import transform as rio_transform_coords
except ImportError:  # pragma: no cover
    rio_transform_coords = None  # type: ignore[assignment]

try:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
except ImportError:  # pragma: no cover
    mpatches = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    ListedColormap = None  # type: ignore[assignment]
    Line2D = None  # type: ignore[assignment]

from src.features import (
    FeatureExtractionResult,
    extract_pixel_resolution_m,
    pixel_to_map_coords,
)
from src.preprocessing import PreprocessedPair, save_geotiff
from src.segmentation import (
    SegmentationResult,
    create_structuring_element,
    dilate_scratch,
    erode_scratch,
    filter_small_components,
)


# ---------------------------------------------------------------------------
# 7.1 Konstanta: Aturan Referensi, Strata Sampling, dan Label
# ---------------------------------------------------------------------------

# Aturan delineasi referensi (ambang TETAP, tidak diturunkan dari histogram
# Otsu/Adaptive). Nilai dipilih dari definisi fisik perubahan tutupan:
#   - vegetasi awal cukup rapat          : NDVI_before >= 0.40
#   - berubah menjadi permukaan terbuka  : NDVI_after  <= 0.40
#   - penurunan NDVI nyata               : dNDVI <= -0.15
#   - kecerahan visible meningkat        : brightness  >= 0.040 (tanah terbuka)
#   - NDWI naik karena NIR turun tajam   : dNDWI >= +0.05
# Definisi operasional ini dipakai baik untuk peta referensi maupun label titik GT.
REFERENCE_RULE: dict[str, float] = {
    "min_ndvi_before": 0.40,
    "max_ndvi_after": 0.40,
    "max_delta_ndvi": -0.15,
    "min_brightness_after": 0.040,
    "min_delta_ndwi": 0.05,
}

# Kelas SCL yang tidak layak dinilai (awan, bayangan awan, sirus, salju)
REFERENCE_EXCLUDED_SCL: tuple[int, ...] = (3, 8, 9, 10)
CLOUD_SHADOW_SCL: tuple[int, ...] = (3, 8, 9, 10)
WATER_SCL: int = 6

# Definisi strata berdasarkan `loss_score` di dalam `analysis_mask`
STRATA_DEFINITION: tuple[dict[str, Any], ...] = (
    {"name": "stable", "label": "Stabil (loss = 0)", "lo": -1.0, "hi": 0.0},
    {"name": "weak", "label": "Perubahan lemah (0 < loss < 0.20)", "lo": 0.0, "hi": 0.20},
    {"name": "moderate", "label": "Perubahan sedang (0.20–0.40)", "lo": 0.20, "hi": 0.40},
    {"name": "strong", "label": "Perubahan kuat (loss >= 0.40)", "lo": 0.40, "hi": 1.01},
)

# Alokasi titik default: 130 titik populasi analisis + 20 titik diagnostik
DEFAULT_ALLOCATION: dict[str, int] = {
    "stable": 30,
    "weak": 30,
    "moderate": 35,
    "strong": 35,
    "water": 10,
    "cloud": 10,
}

# Kelas label ground truth
LABEL_CLEARED = "cleared"
LABEL_INTACT = "intact"
LABEL_WATER = "water"
LABEL_NOT_ASSESSABLE = "not_assessable"

LABEL_PALETTE: dict[str, tuple[float, float, float]] = {
    LABEL_CLEARED: (0.85, 0.10, 0.10),        # merah
    LABEL_INTACT: (0.10, 0.55, 0.15),         # hijau
    LABEL_WATER: (0.10, 0.35, 0.85),          # biru
    LABEL_NOT_ASSESSABLE: (0.55, 0.55, 0.55), # abu-abu
}

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "otsu": "Otsu (global)",
    "adaptive": "Adaptive (lokal)",
}

# Batas minimum luas objek referensi (piksel) — 25 px = 0,25 ha @ 10 m
REFERENCE_MIN_PIXELS: int = 25


# ---------------------------------------------------------------------------
# 7.2 Struktur Data
# ---------------------------------------------------------------------------


@dataclass
class ConfusionMatrix:
    """Confusion matrix biner untuk kelas positif `cleared`."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    def to_dict(self) -> dict[str, int]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn, "n": self.n}

    def as_array(self) -> np.ndarray:
        """Matriks 2x2 dengan urutan baris = ground truth, kolom = prediksi."""
        return np.array([[self.tn, self.fp], [self.fn, self.tp]], dtype=np.int64)


@dataclass
class BinaryMetrics:
    """Metrik akurasi biner yang diturunkan dari confusion matrix."""

    iou: float
    dice: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    specificity: float
    npv: float
    balanced_accuracy: float
    false_positive_rate: float
    false_negative_rate: float
    false_discovery_rate: float
    false_omission_rate: float
    mcc: float
    kappa: float
    n_positive_gt: int
    n_positive_pred: int
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StratifiedEstimate:
    """Estimasi rasio berbobot strata beserta galat baku dan interval kepercayaan."""

    estimate: float
    std_error: float
    ci_low: float
    ci_high: float
    numerator_total: float
    denominator_total: float
    n_points: int
    n_strata: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GroundTruthPoint:
    """Satu titik ground truth beserta atribut spektral pendukungnya."""

    point_id: int
    row: int
    col: int
    lon: float | None
    lat: float | None
    stratum: str
    role: str                      # "analysis" | "diagnostic"
    label: str                     # cleared | intact | water | not_assessable
    label_source: str              # "rule" | "visual_review"
    confidence: str                # "high" | "medium" | "low"
    note: str
    ndvi_before: float
    ndvi_after: float
    delta_ndvi: float
    delta_ndwi: float
    brightness_after: float
    loss_score: float
    scl_after: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PointEvaluation:
    """Evaluasi metode pada titik ground truth (akurasi + estimasi luas berbobot)."""

    method_name: str
    confusion: ConfusionMatrix
    metrics: BinaryMetrics
    precision_stratified: StratifiedEstimate
    recall_stratified: StratifiedEstimate
    iou_stratified: StratifiedEstimate
    f1_stratified: float
    accuracy_stratified: StratifiedEstimate
    area_cleared_ha: StratifiedEstimate
    area_total_ha: float
    area_bias_pct: float
    per_stratum: list[dict[str, Any]]
    n_points: int
    n_assessable: int
    n_not_assessable: int
    n_water: int

    def to_dict(self) -> dict[str, Any]:
        out = {
            "method": self.method_name,
            "confusion": self.confusion.to_dict(),
            **{f"point_{k}": v for k, v in self.metrics.to_dict().items()},
            "precision_stratified": self.precision_stratified.estimate,
            "precision_ci_low": self.precision_stratified.ci_low,
            "precision_ci_high": self.precision_stratified.ci_high,
            "recall_stratified": self.recall_stratified.estimate,
            "recall_ci_low": self.recall_stratified.ci_low,
            "recall_ci_high": self.recall_stratified.ci_high,
            "iou_stratified": self.iou_stratified.estimate,
            "iou_ci_low": self.iou_stratified.ci_low,
            "iou_ci_high": self.iou_stratified.ci_high,
            "f1_stratified": self.f1_stratified,
            "accuracy_stratified": self.accuracy_stratified.estimate,
            "accuracy_ci_low": self.accuracy_stratified.ci_low,
            "accuracy_ci_high": self.accuracy_stratified.ci_high,
            "area_cleared_ha": self.area_cleared_ha.estimate,
            "area_se_ha": self.area_cleared_ha.std_error,
            "area_ci_low_ha": self.area_cleared_ha.ci_low,
            "area_ci_high_ha": self.area_cleared_ha.ci_high,
            "area_total_ha": self.area_total_ha,
            "area_bias_pct": self.area_bias_pct,
            "n_points": self.n_points,
            "n_assessable": self.n_assessable,
            "n_not_assessable": self.n_not_assessable,
            "n_water": self.n_water,
        }
        return out


@dataclass
class ObjectMatch:
    """Hasil pencocokan satu objek referensi dengan satu patch prediksi."""

    ref_id: int
    pred_id: int
    iou: float
    ref_area_px: int
    pred_area_px: int
    area_ratio: float
    centroid_distance_m: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReferenceEvaluation:
    """Evaluasi tingkat piksel, batas, dan objek terhadap peta referensi."""

    method_name: str
    confusion: ConfusionMatrix
    metrics: BinaryMetrics
    boundary: dict[str, float]
    object_summary: dict[str, float]
    object_matches: list[ObjectMatch]
    reference_area_ha: float
    predicted_area_ha: float
    area_difference_ha: float
    area_difference_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "confusion": self.confusion.to_dict(),
            **self.metrics.to_dict(),
            **self.boundary,
            **self.object_summary,
            "reference_area_ha": self.reference_area_ha,
            "predicted_area_ha": self.predicted_area_ha,
            "area_difference_ha": self.area_difference_ha,
            "area_difference_pct": self.area_difference_pct,
        }


@dataclass
class ErrorSummary:
    """Ringkasan analisis error (komisi/omisi) per metode."""

    method_name: str
    fp_pixels: int
    fn_pixels: int
    fp_ha: float
    fn_ha: float
    fp_breakdown: list[dict[str, Any]]
    fn_breakdown: list[dict[str, Any]]
    worst_commission: list[dict[str, Any]]
    worst_omission: list[dict[str, Any]]
    error_map: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "fp_pixels": self.fp_pixels,
            "fn_pixels": self.fn_pixels,
            "fp_ha": self.fp_ha,
            "fn_ha": self.fn_ha,
            "fp_breakdown": self.fp_breakdown,
            "fn_breakdown": self.fn_breakdown,
            "worst_commission": self.worst_commission,
            "worst_omission": self.worst_omission,
        }


@dataclass
class AnalysisResult:
    """Wadah lengkap keluaran Tahap 7."""

    before_id: str
    after_id: str
    pixel_area_m2: float
    ground_truth: list[GroundTruthPoint]
    gt_summary: dict[str, Any]
    reference_mask: np.ndarray
    reference_labels: np.ndarray
    reference_params: dict[str, float]
    point_evaluations: dict[str, PointEvaluation]
    reference_evaluations: dict[str, ReferenceEvaluation]
    error_summaries: dict[str, ErrorSummary]
    method_comparison: dict[str, Any]
    threshold_sensitivity: list[dict[str, Any]]
    pr_summary: dict[str, Any]
    headline: dict[str, Any]
    outputs: dict[str, list[str]]


# ---------------------------------------------------------------------------
# 7.3 Ground Truth: Aturan Referensi, Sampling Stratified & I/O GeoJSON
# ---------------------------------------------------------------------------


def compute_brightness_after(preprocessed: PreprocessedPair) -> np.ndarray:
    """Kecerahan visible (rata-rata B02, B03, B04 ternormalisasi) pada citra after."""
    bands = preprocessed.bands_after_norm
    stack = [bands[name] for name in ("B02", "B03", "B04") if name in bands]
    if not stack:
        return np.full(preprocessed.common_valid_mask.shape, np.nan, dtype=np.float32)
    cube = np.stack(stack, axis=0).astype(np.float32)
    finite = np.isfinite(cube)
    total = np.where(finite, cube, 0.0).sum(axis=0)
    count = finite.sum(axis=0)
    out = np.full(cube.shape[1:], np.nan, dtype=np.float32)
    np.divide(total, count, out=out, where=count > 0)
    return out


def reference_delineation_mask(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    params: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Membuat peta referensi biner dengan aturan ambang tetap (bukan Otsu/Adaptive).

    Mengembalikan `(mask, params_used)`. Mask belum dibersihkan dengan morfologi;
    pembersihan objek kecil dilakukan terpisah oleh `build_reference_objects`.
    """
    rule = dict(REFERENCE_RULE)
    if params:
        rule.update({k: float(v) for k, v in params.items() if k in rule})

    ndvi_before = segmentation.ndvi_before
    ndvi_after = segmentation.ndvi_after
    delta_ndvi = segmentation.delta_ndvi
    delta_ndwi = segmentation.delta_ndwi
    brightness = compute_brightness_after(preprocessed)
    scl = preprocessed.scl_after

    finite = (
        segmentation.analysis_mask
        & np.isfinite(ndvi_before)
        & np.isfinite(ndvi_after)
        & np.isfinite(delta_ndvi)
        & np.isfinite(delta_ndwi)
        & np.isfinite(brightness)
    )

    mask = (
        finite
        & (ndvi_before >= rule["min_ndvi_before"])
        & (ndvi_after <= rule["max_ndvi_after"])
        & (delta_ndvi <= rule["max_delta_ndvi"])
        & (brightness >= rule["min_brightness_after"])
        & (delta_ndwi >= rule["min_delta_ndwi"])
    )

    if scl is not None:
        scl_arr = np.asarray(scl)
        mask &= ~np.isin(scl_arr, np.asarray(REFERENCE_EXCLUDED_SCL, dtype=scl_arr.dtype))

    return mask.astype(bool), rule


def build_reference_objects(
    reference_mask: np.ndarray,
    min_pixels: int = REFERENCE_MIN_PIXELS,
    connectivity: int = 8,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Membersihkan peta referensi dari objek < `min_pixels` dan memberi label CCL."""
    clean, labels, n = filter_small_components(
        reference_mask, min_pixels=min_pixels, connectivity=connectivity
    )
    return clean, labels, int(n)


def _classify_point_by_rule(
    row: int,
    col: int,
    segmentation: SegmentationResult,
    reference_mask: np.ndarray,
    brightness: np.ndarray,
    scl: np.ndarray | None,
    water_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[str, str, str]:
    """Melabeli satu titik dengan aturan referensi. Mengembalikan (label, confidence, note)."""
    scl_val = int(scl[row, col]) if scl is not None else -1

    if not bool(valid_mask[row, col]):
        return LABEL_NOT_ASSESSABLE, "high", "piksel tidak valid (NaN/di luar AOI)"

    if bool(water_mask[row, col]) or scl_val == WATER_SCL:
        return LABEL_WATER, "high", "badan air (NDWI/SCL)"

    if scl_val in CLOUD_SHADOW_SCL:
        return LABEL_NOT_ASSESSABLE, "high", f"awan/bayangan awan (SCL={scl_val})"

    if bool(reference_mask[row, col]):
        loss = float(segmentation.loss_score[row, col])
        na = float(segmentation.ndvi_after[row, col])
        if loss >= 0.35 and na <= 0.30:
            return LABEL_CLEARED, "high", "sinyal kuat: NDVI turun tajam & permukaan terbuka"
        return LABEL_CLEARED, "medium", "memenuhi aturan referensi (sinyal sedang)"

    ndvi_after = float(segmentation.ndvi_after[row, col])
    delta = float(segmentation.delta_ndvi[row, col])
    if ndvi_after >= 0.55 and delta > -0.10:
        return LABEL_INTACT, "high", "vegetasi tetap (NDVI akhir tinggi, dNDVI kecil)"
    if np.isfinite(ndvi_after) and ndvi_after < 0.45:
        return LABEL_INTACT, "low", "vegetasi rendah tetapi tidak memenuhi aturan pembukaan"
    return LABEL_INTACT, "medium", "vegetasi tetap (tidak memenuhi aturan referensi)"


def sample_ground_truth_points(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    reference_mask: np.ndarray,
    allocation: Mapping[str, int] | None = None,
    seed: int = 42,
    brightness: np.ndarray | None = None,
) -> list[GroundTruthPoint]:
    """Mengambil sampel titik acak berlapis dan melabelinya dengan aturan referensi.

    Strata populasi analisis: `stable`, `weak`, `moderate`, `strong` (berdasarkan
    `loss_score` di dalam `analysis_mask`). Strata diagnostik: `water` dan
    `cloud` (untuk memeriksa kesalahan eksklusi, tidak dipakai dalam estimasi
    luas/akurasi terbobot).
    """
    alloc = dict(DEFAULT_ALLOCATION)
    if allocation:
        alloc.update({k: int(v) for k, v in allocation.items()})

    rng = np.random.default_rng(seed)
    loss = segmentation.loss_score
    analysis = segmentation.analysis_mask
    valid = preprocessed.common_valid_mask
    water = preprocessed.water_mask
    scl = preprocessed.scl_after
    if brightness is None:
        brightness = compute_brightness_after(preprocessed)

    scl_arr = np.asarray(scl) if scl is not None else None
    cloud_mask = np.zeros_like(analysis, dtype=bool)
    if scl_arr is not None:
        # Piksel awan/bayangan sudah dikeluarkan dari `common_valid_mask` oleh
        # Tahap 3, sehingga diagnostik awan diambil langsung dari kelas SCL.
        cloud_mask = np.isin(scl_arr, np.asarray(CLOUD_SHADOW_SCL, dtype=scl_arr.dtype))

    strata_masks: dict[str, np.ndarray] = {}
    for spec in STRATA_DEFINITION:
        name = str(spec["name"])
        lo, hi = float(spec["lo"]), float(spec["hi"])
        in_stratum = analysis & np.isfinite(loss) & (loss > lo) & (loss <= hi)
        if name == "stable":
            in_stratum = analysis & np.isfinite(loss) & (loss <= 0.0)
        strata_masks[name] = in_stratum
    strata_masks["water"] = valid & water & ~analysis
    # Titik diagnostik awan berasal dari kelas SCL awan/bayangan (di luar valid_mask);
    # tidak diikutkan estimasi luas/akurasi, hanya untuk memeriksa pengecualian.
    strata_masks["cloud"] = cloud_mask & ~water

    points: list[GroundTruthPoint] = []
    point_id = 1
    for name, target in alloc.items():
        if target <= 0:
            continue
        eligible = np.flatnonzero(strata_masks.get(name, np.zeros_like(analysis)).ravel())
        if eligible.size == 0:
            continue
        take = min(int(target), int(eligible.size))
        chosen = rng.choice(eligible, size=take, replace=False)
        rows, cols = np.divmod(chosen, analysis.shape[1])
        role = "analysis" if name in {s["name"] for s in STRATA_DEFINITION} else "diagnostic"

        for r, c in zip(rows.tolist(), cols.tolist()):
            label, confidence, note = _classify_point_by_rule(
                r, c, segmentation, reference_mask, brightness, scl_arr, water, valid
            )
            _, _, lon, lat = pixel_to_map_coords(r, c, preprocessed.profile)
            points.append(
                GroundTruthPoint(
                    point_id=point_id,
                    row=int(r),
                    col=int(c),
                    lon=lon,
                    lat=lat,
                    stratum=name,
                    role=role,
                    label=label,
                    label_source="rule",
                    confidence=confidence,
                    note=note,
                    ndvi_before=_safe_float(segmentation.ndvi_before[r, c]),
                    ndvi_after=_safe_float(segmentation.ndvi_after[r, c]),
                    delta_ndvi=_safe_float(segmentation.delta_ndvi[r, c]),
                    delta_ndwi=_safe_float(segmentation.delta_ndwi[r, c]),
                    brightness_after=_safe_float(brightness[r, c]),
                    loss_score=_safe_float(loss[r, c]),
                    scl_after=int(scl_arr[r, c]) if scl_arr is not None else -1,
                )
            )
            point_id += 1

    return points


def _safe_float(value: Any) -> float:
    """Konversi aman ke float; NaN bila tidak valid."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def save_ground_truth_geojson(
    points: Sequence[GroundTruthPoint],
    output_path: Path | str,
    profile: Mapping[str, Any] | None = None,
) -> Path:
    """Menyimpan titik ground truth ke GeoJSON (EPSG:4326) beserta atributnya."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    features: list[dict[str, Any]] = []
    for pt in points:
        lon, lat = pt.lon, pt.lat
        if (lon is None or lat is None) and profile is not None:
            _, _, lon, lat = pixel_to_map_coords(pt.row, pt.col, profile)
        if lon is None or lat is None:
            continue
        props = pt.to_dict()
        props.pop("lon", None)
        props.pop("lat", None)
        props = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in props.items()}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(float(lon), 6), round(float(lat), 6)]},
                "properties": props,
            }
        )

    fc = {
        "type": "FeatureCollection",
        "name": "wanam_ground_truth_points",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "metadata": {
            "n_points": len(features),
            "label_source": sorted({p.label_source for p in points}),
            "classes": [LABEL_CLEARED, LABEL_INTACT, LABEL_WATER, LABEL_NOT_ASSESSABLE],
            "protocol": (
                "Stratified random sampling pada loss_score + pelabelan aturan referensi "
                "independen, diverifikasi visual pada chip before/after/dNDVI."
            ),
        },
        "features": features,
    }
    out.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_ground_truth_geojson(path: Path | str) -> list[GroundTruthPoint]:
    """Memuat titik ground truth dari GeoJSON yang dibuat oleh modul ini."""
    src = Path(path)
    data = json.loads(src.read_text(encoding="utf-8"))
    fields = {f.name for f in GroundTruthPoint.__dataclass_fields__.values()}
    points: list[GroundTruthPoint] = []
    for feat in data.get("features", []):
        props = dict(feat.get("properties", {}))
        coords = feat.get("geometry", {}).get("coordinates")
        if coords and len(coords) >= 2:
            props.setdefault("lon", float(coords[0]))
            props.setdefault("lat", float(coords[1]))
        clean = {k: v for k, v in props.items() if k in fields}
        clean.setdefault("role", "analysis")
        clean.setdefault("label_source", "rule")
        clean.setdefault("confidence", "medium")
        clean.setdefault("note", "")
        for key in ("ndvi_before", "ndvi_after", "delta_ndvi", "delta_ndwi", "brightness_after", "loss_score"):
            clean[key] = _safe_float(clean.get(key, float("nan")))
        clean["scl_after"] = int(clean.get("scl_after", -1) or -1)
        points.append(GroundTruthPoint(**clean))
    points.sort(key=lambda p: p.point_id)
    return points


# ---------------------------------------------------------------------------
# 7.4 Metrik Akurasi (FROM SCRATCH)
# ---------------------------------------------------------------------------


def confusion_matrix_scratch(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> ConfusionMatrix:
    """Confusion matrix biner TP/FP/FN/TN dari dua mask, opsional dibatasi valid_mask."""
    gt = np.asarray(gt_mask, dtype=bool)
    pred = np.asarray(pred_mask, dtype=bool)
    if gt.shape != pred.shape:
        raise ValueError(f"Ukuran mask tidak sama: {gt.shape} vs {pred.shape}")
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != gt.shape:
            raise ValueError(f"Ukuran valid_mask tidak sama: {valid.shape} vs {gt.shape}")
        tp = int(np.count_nonzero(gt & pred & valid))
        fp = int(np.count_nonzero(~gt & pred & valid))
        fn = int(np.count_nonzero(gt & ~pred & valid))
        tn = int(np.count_nonzero(~gt & ~pred & valid))
    else:
        tp = int(np.count_nonzero(gt & pred))
        fp = int(np.count_nonzero(~gt & pred))
        fn = int(np.count_nonzero(gt & ~pred))
        tn = int(np.count_nonzero(~gt & ~pred))
    return ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)


def _safe_div(num: float, den: float, default: float = float("nan")) -> float:
    """Pembagian aman: mengembalikan `default` bila penyebut nol."""
    if den == 0:
        return default
    return float(num) / float(den)


def compute_binary_metrics(cm: ConfusionMatrix) -> BinaryMetrics:
    """Menghitung metrik akurasi biner dari confusion matrix (semua from scratch)."""
    tp, fp, fn, tn = cm.tp, cm.fp, cm.fn, cm.tn
    n = cm.n
    precision = _safe_div(tp, tp + fp, 0.0)
    recall = _safe_div(tp, tp + fn, 0.0)
    specificity = _safe_div(tn, tn + fp, 0.0)
    npv = _safe_div(tn, tn + fn, 0.0)
    accuracy = _safe_div(tp + tn, n, 0.0)
    f1 = _safe_div(2.0 * precision * recall, precision + recall, 0.0)
    iou = _safe_div(tp, tp + fp + fn, 0.0)
    dice = _safe_div(2.0 * tp, 2.0 * tp + fp + fn, 0.0)
    balanced = 0.5 * (recall + specificity)

    # Koefisien Matthews (MCC)
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = _safe_div(tp * tn - fp * fn, mcc_den, 0.0)

    # Cohen's kappa
    po = accuracy
    pe = _safe_div((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn), float(n) * float(n), 0.0)
    kappa = _safe_div(po - pe, 1.0 - pe, 0.0)

    return BinaryMetrics(
        iou=iou,
        dice=dice,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
        specificity=specificity,
        npv=npv,
        balanced_accuracy=balanced,
        false_positive_rate=_safe_div(fp, fp + tn, 0.0),
        false_negative_rate=_safe_div(fn, fn + tp, 0.0),
        false_discovery_rate=_safe_div(fp, fp + tp, 0.0),
        false_omission_rate=_safe_div(fn, fn + tn, 0.0),
        mcc=mcc,
        kappa=kappa,
        n_positive_gt=tp + fn,
        n_positive_pred=tp + fp,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Interval kepercayaan Wilson (score interval) untuk proporsi k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z2 / (4.0 * n * n), 0.0)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def stratified_ratio_estimate(
    strata: Sequence[str],
    population: Mapping[str, int],
    numerator: Sequence[float],
    denominator: Sequence[float],
    z: float = 1.959963984540054,
) -> StratifiedEstimate:
    """Estimator rasio berbobot strata + standard error (delta method).

    R = sum_h N_h * mean_h(a) / sum_h N_h * mean_h(b)

    Var(R) = 1/D^2 * sum_h N_h^2 * (1 - n_h/N_h) * s2_h(a_i - R*b_i) / n_h

    dengan `population` = jumlah piksel populasi per stratum (N_h). Digunakan untuk
    estimasi luas, akurasi, presisi (user's accuracy), recall (producer's accuracy),
    dan IoU yang tidak bias terhadap desain sampling berlapis (Olofsson dkk., 2014).
    """
    strata_arr = np.asarray(strata, dtype=object)
    a = np.asarray(numerator, dtype=float)
    b = np.asarray(denominator, dtype=float)
    names = [s for s in dict.fromkeys(strata_arr.tolist()) if s in population]

    num_total = 0.0
    den_total = 0.0
    for name in names:
        sel = strata_arr == name
        if not np.any(sel):
            continue
        nh = int(np.count_nonzero(sel))
        Nh = float(population[name])
        num_total += Nh * float(a[sel].mean())
        den_total += Nh * float(b[sel].mean())

    if den_total <= 0.0:
        return StratifiedEstimate(float("nan"), float("nan"), float("nan"), float("nan"),
                                  num_total, den_total, int(a.size), len(names))

    ratio = num_total / den_total
    variance = 0.0
    for name in names:
        sel = strata_arr == name
        nh = int(np.count_nonzero(sel))
        Nh = float(population[name])
        if nh < 2:
            continue
        residual = a[sel] - ratio * b[sel]
        s2 = float(residual.var(ddof=1))
        fpc = max(0.0, 1.0 - nh / Nh) if Nh > 0 else 0.0
        variance += (Nh * Nh) * fpc * s2 / nh

    se = math.sqrt(max(variance, 0.0)) / den_total
    return StratifiedEstimate(
        estimate=ratio,
        std_error=se,
        ci_low=max(0.0, ratio - z * se),
        ci_high=min(1.0, ratio + z * se),
        numerator_total=num_total,
        denominator_total=den_total,
        n_points=int(a.size),
        n_strata=len(names),
    )


def mcnemar_test_scratch(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, Any]:
    """Uji McNemar (dengan koreksi kontinuitas) untuk dua klasifikasi berpasangan.

    b = jumlah titik benar pada A tetapi salah pada B,
    c = jumlah titik salah pada A tetapi benar pada B.

    chi2 = (|b - c| - 1)^2 / (b + c); p-value memakai aproksimasi chi-square df=1
    (p = erfc(sqrt(chi2/2))) sehingga tidak memerlukan library statistik.
    """
    a = np.asarray(correct_a, dtype=bool)
    b_arr = np.asarray(correct_b, dtype=bool)
    if a.shape != b_arr.shape:
        raise ValueError("Ukuran array tidak sama")
    b = int(np.count_nonzero(a & ~b_arr))
    c = int(np.count_nonzero(~a & b_arr))
    n_discordant = b + c
    if n_discordant == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "significant_5pct": False}
    chi2 = (abs(b - c) - 1.0) ** 2 / float(n_discordant)
    p_value = math.erfc(math.sqrt(max(chi2, 0.0) / 2.0))
    return {
        "b": b,
        "c": c,
        "statistic": float(chi2),
        "p_value": float(p_value),
        "significant_5pct": bool(p_value < 0.05),
    }


# ---------------------------------------------------------------------------
# 7.5 Evaluasi Titik Ground Truth (Akurasi + Estimasi Luas Berbobot)
# ---------------------------------------------------------------------------


def _analysis_population(
    segmentation: SegmentationResult,
) -> tuple[dict[str, int], int]:
    """Menghitung N_h (jumlah piksel per stratum) di dalam `analysis_mask`."""
    loss = segmentation.loss_score
    analysis = segmentation.analysis_mask
    population: dict[str, int] = {}
    for spec in STRATA_DEFINITION:
        name = str(spec["name"])
        lo, hi = float(spec["lo"]), float(spec["hi"])
        if name == "stable":
            sel = analysis & np.isfinite(loss) & (loss <= 0.0)
        else:
            sel = analysis & np.isfinite(loss) & (loss > lo) & (loss <= hi)
        population[name] = int(np.count_nonzero(sel))
    total = int(np.count_nonzero(analysis & np.isfinite(loss)))
    return population, total


def evaluate_points(
    method_mask: np.ndarray,
    points: Sequence[GroundTruthPoint],
    population: Mapping[str, int],
    total_pixels: int,
    pixel_area_m2: float,
    method_name: str,
) -> PointEvaluation:
    """Evaluasi metode pada titik GT: confusion matrix + estimasi berbobot strata."""
    strata_names = {str(s["name"]) for s in STRATA_DEFINITION}
    analysis_points = [p for p in points if p.role == "analysis" and p.stratum in strata_names]

    assessable = [p for p in analysis_points if p.label in (LABEL_CLEARED, LABEL_INTACT)]
    n_water = sum(1 for p in analysis_points if p.label == LABEL_WATER)
    n_not = sum(1 for p in analysis_points if p.label == LABEL_NOT_ASSESSABLE)

    gt = np.array([p.label == LABEL_CLEARED for p in assessable], dtype=bool)
    pred = np.array([bool(method_mask[p.row, p.col]) for p in assessable], dtype=bool)
    strata = np.array([p.stratum for p in assessable], dtype=object)

    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~gt & ~pred))
    cm = ConfusionMatrix(tp=tp, fp=fp, fn=fn, tn=tn)
    metrics = compute_binary_metrics(cm)

    # Indikator biner per titik untuk estimator stratifikasi
    ind_tp = (gt & pred).astype(float)
    ind_pred = pred.astype(float)
    ind_gt = gt.astype(float)
    ind_union = (gt | pred).astype(float)
    ind_correct = (gt == pred).astype(float)
    ones = np.ones_like(ind_tp)

    precision_s = stratified_ratio_estimate(strata, population, ind_tp, ind_pred)
    recall_s = stratified_ratio_estimate(strata, population, ind_tp, ind_gt)
    iou_s = stratified_ratio_estimate(strata, population, ind_tp, ind_union)
    accuracy_s = stratified_ratio_estimate(strata, population, ind_correct, ones)
    # Proporsi berat strata kelas `cleared` dikalikan luas total area analisis
    # (estimator Olofsson dkk., 2014). Faktor skala = total piksel * luas piksel.
    prevalence_s = stratified_ratio_estimate(strata, population, ind_gt, ones)
    ha_per_unit = total_pixels * pixel_area_m2 / 10_000.0
    area_ha = StratifiedEstimate(
        estimate=prevalence_s.estimate * ha_per_unit,
        std_error=prevalence_s.std_error * ha_per_unit,
        ci_low=prevalence_s.ci_low * ha_per_unit,
        ci_high=prevalence_s.ci_high * ha_per_unit,
        numerator_total=prevalence_s.numerator_total,
        denominator_total=prevalence_s.denominator_total,
        n_points=prevalence_s.n_points,
        n_strata=prevalence_s.n_strata,
    )

    total_ha = total_pixels * pixel_area_m2 / 10_000.0
    pred_ha = float(np.count_nonzero(method_mask)) * pixel_area_m2 / 10_000.0
    bias = _safe_div(pred_ha - area_ha.estimate, area_ha.estimate, 0.0) * 100.0

    f1_s = _safe_div(2.0 * precision_s.estimate * recall_s.estimate,
                     precision_s.estimate + recall_s.estimate, 0.0)

    per_stratum: list[dict[str, Any]] = []
    for spec in STRATA_DEFINITION:
        name = str(spec["name"])
        sel = strata == name
        n_h = int(np.count_nonzero(sel))
        if n_h == 0:
            per_stratum.append({
                "stratum": name, "label": spec["label"], "N_pixels": population.get(name, 0),
                "n_points": 0, "n_cleared": 0, "p_cleared": float("nan"),
                "area_ha": float("nan"), "weight": float("nan"),
            })
            continue
        p_cleared = float(gt[sel].mean())
        per_stratum.append({
            "stratum": name,
            "label": spec["label"],
            "N_pixels": int(population.get(name, 0)),
            "n_points": n_h,
            "n_cleared": int(np.count_nonzero(gt[sel])),
            "p_cleared": p_cleared,
            "area_ha": population.get(name, 0) * p_cleared * pixel_area_m2 / 10_000.0,
            "weight": _safe_div(population.get(name, 0), total_pixels, 0.0),
        })

    return PointEvaluation(
        method_name=method_name,
        confusion=cm,
        metrics=metrics,
        precision_stratified=precision_s,
        recall_stratified=recall_s,
        iou_stratified=iou_s,
        f1_stratified=f1_s,
        accuracy_stratified=accuracy_s,
        area_cleared_ha=area_ha,
        area_total_ha=total_ha,
        area_bias_pct=bias,
        per_stratum=per_stratum,
        n_points=len(analysis_points),
        n_assessable=len(assessable),
        n_not_assessable=n_not,
        n_water=n_water,
    )


# ---------------------------------------------------------------------------
# 7.6 Metrik Tingkat Objek & Batas (Distance Transform FROM SCRATCH)
# ---------------------------------------------------------------------------


def distance_transform_scratch(
    feature_mask: np.ndarray,
    orthogonal_weight: float = 1.0,
    diagonal_weight: float = math.sqrt(2.0),
    big_value: float = 1e9,
) -> np.ndarray:
    """Distance transform chamfer dua-lintasan (3-4) dari scratch.

    Menghasilkan jarak (piksel) setiap piksel ke piksel `True` terdekat pada
    `feature_mask`. Lintasan maju (atas→bawah, kiri→kanan) dan mundur
    (bawah→atas, kanan→kiri) memakai bobot ortogonal & diagonal. Galat maksimum
    chamfer 3-4 sekitar 5% terhadap jarak Euclidean eksak — cukup untuk metrik
    toleransi batas.
    """
    mask = np.asarray(feature_mask, dtype=bool)
    h, w = mask.shape
    dist = np.where(mask, 0.0, big_value).astype(np.float64)
    if not np.any(mask):
        return np.full((h, w), np.nan, dtype=np.float64)

    w1, w2 = float(orthogonal_weight), float(diagonal_weight)
    cols = np.arange(w, dtype=np.float64)

    def _horizontal(row: np.ndarray) -> np.ndarray:
        # Propagasi kiri→kanan lalu kanan→kiri secara eksak (prefix-min)
        left = np.minimum.accumulate(row - cols * w1) + cols * w1
        rev = (np.minimum.accumulate((left + cols * w1)[::-1])[::-1]) - cols * w1
        return np.minimum(left, rev)

    # Lintasan maju
    for r in range(h):
        if r > 0:
            up = dist[r - 1]
            cand = up + w1
            cand[1:] = np.minimum(cand[1:], up[:-1] + w2)
            cand[:-1] = np.minimum(cand[:-1], up[1:] + w2)
            dist[r] = np.minimum(dist[r], cand)
        dist[r] = _horizontal(dist[r])

    # Lintasan mundur
    for r in range(h - 1, -1, -1):
        if r < h - 1:
            down = dist[r + 1]
            cand = down + w1
            cand[1:] = np.minimum(cand[1:], down[:-1] + w2)
            cand[:-1] = np.minimum(cand[:-1], down[1:] + w2)
            dist[r] = np.minimum(dist[r], cand)
        dist[r] = _horizontal(dist[r])

    return dist


def extract_boundary_scratch(mask: np.ndarray) -> np.ndarray:
    """Mengekstrak piksel batas objek: mask dikurangi hasil erosi (SE cross 3x3)."""
    binary = np.asarray(mask, dtype=bool)
    if not np.any(binary):
        return np.zeros_like(binary)
    se = create_structuring_element("cross", 1)
    return binary & ~erode_scratch(binary, se)


def boundary_metrics_scratch(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    pixel_size_m: float = 10.0,
    tolerance_px: float = 2.0,
) -> dict[str, float]:
    """Boundary F1 pada toleransi jarak + statistik jarak batas (pred↔ref)."""
    pred_b = extract_boundary_scratch(pred_mask)
    ref_b = extract_boundary_scratch(ref_mask)
    n_pred_b = int(np.count_nonzero(pred_b))
    n_ref_b = int(np.count_nonzero(ref_b))

    if n_pred_b == 0 or n_ref_b == 0:
        return {
            "tolerance_m": tolerance_px * pixel_size_m,
            "boundary_precision": float("nan"),
            "boundary_recall": float("nan"),
            "boundary_f1": float("nan"),
            "mean_distance_pred_to_ref_m": float("nan"),
            "mean_distance_ref_to_pred_m": float("nan"),
            "hd95_pred_to_ref_m": float("nan"),
            "hd95_ref_to_pred_m": float("nan"),
            "n_pred_boundary": n_pred_b,
            "n_ref_boundary": n_ref_b,
        }

    d_to_ref = distance_transform_scratch(ref_b)
    d_to_pred = distance_transform_scratch(pred_b)

    dist_pred = d_to_ref[pred_b]
    dist_ref = d_to_pred[ref_b]

    precision = float(np.count_nonzero(dist_pred <= tolerance_px)) / n_pred_b
    recall = float(np.count_nonzero(dist_ref <= tolerance_px)) / n_ref_b
    f1 = _safe_div(2.0 * precision * recall, precision + recall, 0.0)

    return {
        "tolerance_m": float(tolerance_px * pixel_size_m),
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": f1,
        "mean_distance_pred_to_ref_m": float(dist_pred.mean()) * pixel_size_m,
        "mean_distance_ref_to_pred_m": float(dist_ref.mean()) * pixel_size_m,
        "hd95_pred_to_ref_m": float(np.percentile(dist_pred, 95)) * pixel_size_m,
        "hd95_ref_to_pred_m": float(np.percentile(dist_ref, 95)) * pixel_size_m,
        "n_pred_boundary": n_pred_b,
        "n_ref_boundary": n_ref_b,
    }


def _label_centroids_and_areas(labels: np.ndarray, n_labels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Menghitung luas (piksel) dan centroid (row, col) setiap label via bincount."""
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=n_labels + 1).astype(np.float64)
    rows = np.bincount(flat, weights=np.repeat(np.arange(labels.shape[0]), labels.shape[1]),
                      minlength=n_labels + 1)
    cols = np.bincount(flat, weights=np.tile(np.arange(labels.shape[1]), labels.shape[0]),
                      minlength=n_labels + 1)
    safe = np.maximum(areas, 1.0)
    centroids = np.column_stack([rows / safe, cols / safe])
    return areas, centroids[:, 0], centroids[:, 1]


def match_objects_scratch(
    pred_labels: np.ndarray,
    ref_labels: np.ndarray,
    n_pred: int,
    n_ref: int,
    pixel_size_m: float = 10.0,
    min_iou: float = 0.5,
) -> tuple[list[ObjectMatch], dict[str, float]]:
    """Mencocokkan objek prediksi & referensi berdasarkan IoU (greedy, from scratch)."""
    p_flat = pred_labels.ravel().astype(np.int64)
    r_flat = ref_labels.ravel().astype(np.int64)
    overlap_sel = (p_flat > 0) & (r_flat > 0)

    pred_area, pred_r, pred_c = _label_centroids_and_areas(pred_labels, n_pred)
    ref_area, ref_r, ref_c = _label_centroids_and_areas(ref_labels, n_ref)

    matches: list[ObjectMatch] = []
    if np.any(overlap_sel):
        keys = p_flat[overlap_sel] * (n_ref + 1) + r_flat[overlap_sel]
        uniq, counts = np.unique(keys, return_counts=True)
        p_ids = uniq // (n_ref + 1)
        r_ids = uniq % (n_ref + 1)
        inter = counts.astype(np.float64)
        union = pred_area[p_ids] + ref_area[r_ids] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

        order = np.argsort(-iou)
        used_p: set[int] = set()
        used_r: set[int] = set()
        for idx in order.tolist():
            if iou[idx] < min_iou:
                break
            pid, rid = int(p_ids[idx]), int(r_ids[idx])
            if pid in used_p or rid in used_r:
                continue
            used_p.add(pid)
            used_r.add(rid)
            dist_m = float(math.hypot(pred_r[pid] - ref_r[rid], pred_c[pid] - ref_c[rid])) * pixel_size_m
            matches.append(
                ObjectMatch(
                    ref_id=rid,
                    pred_id=pid,
                    iou=float(iou[idx]),
                    ref_area_px=int(ref_area[rid]),
                    pred_area_px=int(pred_area[pid]),
                    area_ratio=_safe_div(pred_area[pid], ref_area[rid], 0.0),
                    centroid_distance_m=dist_m,
                )
            )

    n_matched = len(matches)
    obj_precision = _safe_div(n_matched, n_pred, 0.0)
    obj_recall = _safe_div(n_matched, n_ref, 0.0)
    obj_f1 = _safe_div(2.0 * obj_precision * obj_recall, obj_precision + obj_recall, 0.0)
    ious = [m.iou for m in matches]
    ratios = [m.area_ratio for m in matches]
    dists = [m.centroid_distance_m for m in matches]

    summary = {
        "n_reference_objects": float(n_ref),
        "n_predicted_objects": float(n_pred),
        "n_matched": float(n_matched),
        "object_precision": obj_precision,
        "object_recall": obj_recall,
        "object_f1": obj_f1,
        "mean_iou_matched": float(np.mean(ious)) if ious else float("nan"),
        "median_iou_matched": float(np.median(ious)) if ious else float("nan"),
        "median_area_ratio": float(np.median(ratios)) if ratios else float("nan"),
        "median_centroid_distance_m": float(np.median(dists)) if dists else float("nan"),
        "min_iou_threshold": float(min_iou),
    }
    return matches, summary


def evaluate_reference(
    method_mask: np.ndarray,
    method_labels: np.ndarray,
    n_method: int,
    reference_clean: np.ndarray,
    reference_labels: np.ndarray,
    n_reference: int,
    analysis_mask: np.ndarray,
    pixel_size_m: float,
    pixel_area_m2: float,
    method_name: str,
    tolerance_px: float = 2.0,
    min_object_iou: float = 0.5,
) -> ReferenceEvaluation:
    """Evaluasi lengkap satu metode terhadap peta referensi (piksel, batas, objek)."""
    cm = confusion_matrix_scratch(reference_clean, method_mask, analysis_mask)
    metrics = compute_binary_metrics(cm)
    boundary = boundary_metrics_scratch(method_mask, reference_clean, pixel_size_m, tolerance_px)
    matches, object_summary = match_objects_scratch(
        method_labels, reference_labels, n_method, n_reference, pixel_size_m, min_object_iou
    )
    ref_ha = float(np.count_nonzero(reference_clean)) * pixel_area_m2 / 10_000.0
    pred_ha = float(np.count_nonzero(method_mask)) * pixel_area_m2 / 10_000.0
    diff = pred_ha - ref_ha
    return ReferenceEvaluation(
        method_name=method_name,
        confusion=cm,
        metrics=metrics,
        boundary=boundary,
        object_summary=object_summary,
        object_matches=matches,
        reference_area_ha=ref_ha,
        predicted_area_ha=pred_ha,
        area_difference_ha=diff,
        area_difference_pct=_safe_div(diff, ref_ha, 0.0) * 100.0,
    )


# ---------------------------------------------------------------------------
# 7.7 Analisis Error: Atribusi Penyebab Komisi & Omisi
# ---------------------------------------------------------------------------

FP_CAUSES: tuple[str, ...] = (
    "kekeringan_musiman",
    "tanah_basah_genangan",
    "ambang_terlalu_rendah",
    "tepi_berlebih",
    "awan_bayangan",
    "salah_deteksi_lain",
)

FN_CAUSES: tuple[str, ...] = (
    "regrowth_vegetasi",
    "ambang_terlalu_tinggi",
    "objek_kecil",
    "tepi_terpotong",
    "sinyal_lemah_lain",
)


def _breakdown(category_map: np.ndarray, causes: Sequence[str], pixel_area_m2: float) -> list[dict[str, Any]]:
    """Menyusun tabel jumlah & luas per kategori penyebab error."""
    total = int(np.count_nonzero(category_map > 0))
    rows: list[dict[str, Any]] = []
    for code, name in enumerate(causes, start=1):
        count = int(np.count_nonzero(category_map == code))
        rows.append({
            "cause": name,
            "pixels": count,
            "area_ha": count * pixel_area_m2 / 10_000.0,
            "percent": _safe_div(count, total, 0.0) * 100.0,
        })
    rows.sort(key=lambda row: row["pixels"], reverse=True)
    return rows


def analyze_errors(
    method_mask: np.ndarray,
    method_labels: np.ndarray,
    reference_clean: np.ndarray,
    reference_labels: np.ndarray,
    segmentation: SegmentationResult,
    preprocessed: PreprocessedPair,
    brightness: np.ndarray,
    pixel_area_m2: float,
    pixel_size_m: float,
    method_name: str,
    method_threshold: float,
) -> ErrorSummary:
    """Mengklasifikasikan penyebab False Positive & False Negative per piksel."""
    analysis = segmentation.analysis_mask
    ndvi_after = segmentation.ndvi_after
    ndwi_after = segmentation.ndwi_after
    loss = segmentation.loss_score
    scl = preprocessed.scl_after
    scl_arr = np.asarray(scl) if scl is not None else None

    fp = method_mask & ~reference_clean & analysis
    fn = reference_clean & ~method_mask & analysis

    # Tetangga untuk mendeteksi error tepi
    se2 = create_structuring_element("cross", 2)
    ref_near = dilate_scratch(reference_clean, se2)
    pred_near = dilate_scratch(method_mask, se2)

    # Luas objek referensi per piksel (untuk mendeteksi objek kecil)
    ref_areas = np.bincount(reference_labels.ravel()).astype(np.float64)
    ref_area_map = ref_areas[reference_labels]

    # --- Atribusi False Positive (prioritas atas→bawah) ---
    fp_cat = np.zeros(fp.shape, dtype=np.uint8)
    unassigned = fp.copy()

    def _assign_fp(mask: np.ndarray, code: int) -> None:
        nonlocal unassigned
        sel = unassigned & mask
        fp_cat[sel] = code
        unassigned = unassigned & ~sel

    if scl_arr is not None:
        _assign_fp(np.isin(scl_arr, np.asarray(CLOUD_SHADOW_SCL, dtype=scl_arr.dtype)), 5)
    _assign_fp(np.isfinite(ndvi_after) & (ndvi_after >= 0.45), 1)
    _assign_fp(np.isfinite(ndwi_after) & (ndwi_after >= 0.05), 2)
    _assign_fp(np.isfinite(loss) & (loss < max(0.20, method_threshold)), 3)
    _assign_fp(ref_near, 4)
    _assign_fp(np.ones_like(fp), 6)

    # --- Atribusi False Negative ---
    fn_cat = np.zeros(fn.shape, dtype=np.uint8)
    unassigned = fn.copy()

    def _assign_fn(mask: np.ndarray, code: int) -> None:
        nonlocal unassigned
        sel = unassigned & mask
        fn_cat[sel] = code
        unassigned = unassigned & ~sel

    _assign_fn(np.isfinite(ndvi_after) & (ndvi_after >= 0.55), 1)
    _assign_fn(np.isfinite(loss) & (loss < method_threshold), 2)
    _assign_fn(ref_area_map < 100.0, 3)   # objek referensi < 1 ha
    _assign_fn(pred_near, 4)
    _assign_fn(np.ones_like(fn), 5)

    fp_breakdown = _breakdown(fp_cat, FP_CAUSES, pixel_area_m2)
    fn_breakdown = _breakdown(fn_cat, FN_CAUSES, pixel_area_m2)

    # Patch prediksi dengan komisi terbesar
    pred_counts = np.bincount(method_labels.ravel()).astype(np.float64)
    pred_fp_counts = np.bincount(method_labels.ravel(), weights=fp.ravel().astype(np.float64),
                                 minlength=pred_counts.size)
    worst_commission: list[dict[str, Any]] = []
    for pid in np.argsort(-pred_fp_counts)[:10].tolist():
        if pid == 0 or pred_fp_counts[pid] <= 0:
            continue
        worst_commission.append({
            "patch_id": int(pid),
            "area_ha": pred_counts[pid] * pixel_area_m2 / 10_000.0,
            "fp_ha": pred_fp_counts[pid] * pixel_area_m2 / 10_000.0,
            "commission_pct": _safe_div(pred_fp_counts[pid], pred_counts[pid], 0.0) * 100.0,
        })

    # Objek referensi dengan omisi terbesar
    ref_counts = np.bincount(reference_labels.ravel()).astype(np.float64)
    ref_fn_counts = np.bincount(reference_labels.ravel(), weights=fn.ravel().astype(np.float64),
                                minlength=ref_counts.size)
    worst_omission: list[dict[str, Any]] = []
    for rid in np.argsort(-ref_fn_counts)[:10].tolist():
        if rid == 0 or ref_fn_counts[rid] <= 0:
            continue
        worst_omission.append({
            "reference_id": int(rid),
            "area_ha": ref_counts[rid] * pixel_area_m2 / 10_000.0,
            "fn_ha": ref_fn_counts[rid] * pixel_area_m2 / 10_000.0,
            "omission_pct": _safe_div(ref_fn_counts[rid], ref_counts[rid], 0.0) * 100.0,
        })

    # Peta error kategorikal: 0=TN, 1=TP, 2=FP, 3=FN, 255=di luar analisis
    error_map = np.full(method_mask.shape, 255, dtype=np.uint8)
    error_map[analysis] = 0
    error_map[analysis & reference_clean & method_mask] = 1
    error_map[fp] = 2
    error_map[fn] = 3

    return ErrorSummary(
        method_name=method_name,
        fp_pixels=int(np.count_nonzero(fp)),
        fn_pixels=int(np.count_nonzero(fn)),
        fp_ha=float(np.count_nonzero(fp)) * pixel_area_m2 / 10_000.0,
        fn_ha=float(np.count_nonzero(fn)) * pixel_area_m2 / 10_000.0,
        fp_breakdown=fp_breakdown,
        fn_breakdown=fn_breakdown,
        worst_commission=worst_commission,
        worst_omission=worst_omission,
        error_map=error_map,
    )


# ---------------------------------------------------------------------------
# 7.8 Sensitivitas Ambang & Average Precision
# ---------------------------------------------------------------------------


def threshold_sensitivity(
    points: Sequence[GroundTruthPoint],
    thresholds: Sequence[float] | None = None,
    reference_thresholds: Mapping[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Kurva precision–recall terhadap ambang `loss_score` memakai titik GT.

    Memberi ambang F1 optimal yang independen dari Otsu, serta Average Precision
    (AP) yang dihitung dengan integrasi tangga presisi terhadap recall.
    """
    strata_names = {str(s["name"]) for s in STRATA_DEFINITION}
    pts = [p for p in points if p.role == "analysis" and p.stratum in strata_names
           and p.label in (LABEL_CLEARED, LABEL_INTACT)]
    if not pts:
        return [], {}

    scores = np.array([p.loss_score for p in pts], dtype=float)
    gt = np.array([p.label == LABEL_CLEARED for p in pts], dtype=bool)

    if thresholds is None:
        thresholds = np.round(np.arange(0.02, 0.92, 0.01), 3)
    rows: list[dict[str, Any]] = []
    for t in thresholds:
        pred = np.nan_to_num(scores, nan=0.0) >= float(t)
        cm = ConfusionMatrix(
            tp=int(np.count_nonzero(gt & pred)),
            fp=int(np.count_nonzero(~gt & pred)),
            fn=int(np.count_nonzero(gt & ~pred)),
            tn=int(np.count_nonzero(~gt & ~pred)),
        )
        m = compute_binary_metrics(cm)
        rows.append({
            "threshold": float(t),
            "tp": cm.tp, "fp": cm.fp, "fn": cm.fn, "tn": cm.tn,
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "accuracy": m.accuracy,
            "iou": m.iou,
        })

    best = max(rows, key=lambda row: row["f1"])

    # Average Precision dari kurva PR (urutan ambang naik = recall menurun)
    order = np.argsort(scores)[::-1]
    gt_sorted = gt[order]
    tp_cum = np.cumsum(gt_sorted)
    fp_cum = np.cumsum(~gt_sorted)
    precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recall_curve = tp_cum / max(int(gt.sum()), 1)
    ap = 0.0
    prev_recall = 0.0
    for p_val, r_val in zip(precision_curve, recall_curve):
        ap += max(r_val - prev_recall, 0.0) * p_val
        prev_recall = max(prev_recall, r_val)

    summary: dict[str, Any] = {
        "n_points": int(len(pts)),
        "n_positive": int(gt.sum()),
        "prevalence": float(gt.mean()),
        "average_precision": float(ap),
        "best_f1_threshold": float(best["threshold"]),
        "best_f1": float(best["f1"]),
        "best_precision": float(best["precision"]),
        "best_recall": float(best["recall"]),
    }
    if reference_thresholds:
        summary["method_thresholds"] = {k: float(v) for k, v in reference_thresholds.items()}
        for name, t in reference_thresholds.items():
            row = min(rows, key=lambda r: abs(r["threshold"] - float(t)))
            summary[f"{name}_operating"] = row
    return rows, summary


# ---------------------------------------------------------------------------
# 7.9 Visualisasi: Peta Ground Truth, Lembar Review, Metrik, Error, Ambang
# ---------------------------------------------------------------------------


def _require_matplotlib() -> None:
    if plt is None:
        raise ImportError("Library 'matplotlib' belum terpasang. Pasang dengan: pip install matplotlib")


def _compute_map_extent_km(
    shape: tuple[int, int],
    profile: Mapping[str, Any] | None,
    pixel_size_m: float,
) -> tuple[list[float], str, str]:
    """Menentukan extent peta [xmin, xmax, ymin, ymax] dalam kilometer."""
    h, w = shape
    if profile and profile.get("transform") is not None:
        tr = profile["transform"]
        x0 = float(tr.c) / 1_000.0
        x1 = float(tr.c + w * tr.a) / 1_000.0
        y1 = float(tr.f) / 1_000.0
        y0 = float(tr.f + h * tr.e) / 1_000.0
        crs_str = str(profile.get("crs", "peta"))
        return [x0, x1, y0, y1], f"Easting (km, {crs_str})", f"Northing (km, {crs_str})"
    return (
        [0.0, w * pixel_size_m / 1_000.0, 0.0, h * pixel_size_m / 1_000.0],
        "Jarak Timur–Barat (km)",
        "Jarak Utara–Selatan (km)",
    )


def _add_scalebar_and_north_arrow(ax: Any, extent_km: Sequence[float], bar_length_km: float = 5.0) -> None:
    """Menambahkan scale bar (km) dan panah utara pada sumbu peta."""
    x0, x1, y0, y1 = extent_km
    width = abs(x1 - x0)
    height = abs(y1 - y0)
    bar = min(bar_length_km, width * 0.25)
    x_start = x0 + width * 0.05
    y_bar = y0 + height * 0.05
    ax.plot([x_start, x_start + bar], [y_bar, y_bar], color="white", linewidth=3.0,
            solid_capstyle="butt", zorder=20)
    ax.plot([x_start, x_start + bar], [y_bar, y_bar], color="black", linewidth=1.2,
            solid_capstyle="butt", zorder=21)
    ax.text(x_start + bar / 2.0, y_bar + height * 0.012, f"{bar:.0f} km", color="white",
            fontsize=8, ha="center", va="bottom", zorder=22,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.55, edgecolor="none"))
    # Panah utara
    ax.annotate("N", xy=(x0 + width * 0.94, y0 + height * 0.94),
                xytext=(x0 + width * 0.94, y0 + height * 0.86),
                arrowprops=dict(facecolor="white", edgecolor="black", width=2.0, headwidth=7.0),
                ha="center", va="center", fontsize=9, fontweight="bold", color="white", zorder=22)


def plot_ground_truth_map(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    points: Sequence[GroundTruthPoint],
    output_path: Path | str | None = None,
    dpi: int = 170,
) -> Any:
    """Peta sebaran titik ground truth di atas citra before/after dan dNDVI."""
    _require_matplotlib()
    rgb_before = np.clip(preprocessed.rgb_before_stretched, 0.0, 1.0)
    rgb_after = np.clip(preprocessed.rgb_after_stretched, 0.0, 1.0)
    extent, xlabel, ylabel = _compute_map_extent_km(
        rgb_after.shape[:2], preprocessed.profile, math.sqrt(segmentation.pixel_area_m2)
    )

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.6), constrained_layout=True)
    axes[0].imshow(rgb_before, extent=extent, origin="upper")
    axes[0].set_title(f"Sebelum — {preprocessed.before_id}", fontsize=11, fontweight="bold")
    axes[1].imshow(rgb_after, extent=extent, origin="upper")
    axes[1].set_title(f"Sesudah — {preprocessed.after_id}", fontsize=11, fontweight="bold")
    im = axes[2].imshow(segmentation.delta_ndvi, cmap="RdBu", vmin=-0.6, vmax=0.6,
                        extent=extent, origin="upper")
    axes[2].set_title("ΔNDVI (Sesudah − Sebelum)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.042, pad=0.02, label="ΔNDVI")

    x0, x1, y0, y1 = extent
    h, w = rgb_after.shape[:2]
    for ax in axes:
        for pt in points:
            px = x0 + (pt.col + 0.5) / w * (x1 - x0)
            py = y1 - (pt.row + 0.5) / h * (y1 - y0)
            color = LABEL_PALETTE.get(pt.label, (0.0, 0.0, 0.0))
            ax.scatter([px], [py], s=26, facecolor=color, edgecolor="white",
                       linewidth=0.6, zorder=12, alpha=0.95)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.grid(color="white", alpha=0.22, linestyle="--", linewidth=0.5)
        _add_scalebar_and_north_arrow(ax, extent)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=7,
                      markerfacecolor=LABEL_PALETTE[label], markeredgecolor="white",
                      label={"cleared": "Lahan terbuka (cleared)",
                             "intact": "Vegetasi tetap (intact)",
                             "water": "Badan air",
                             "not_assessable": "Tidak dapat dinilai"}[label])
               for label in (LABEL_CLEARED, LABEL_INTACT, LABEL_WATER, LABEL_NOT_ASSESSABLE)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"Sebaran {len(points)} Titik Ground Truth — Food Estate Wanam, Merauke\n"
        "Sampling acak berlapis pada skor kehilangan vegetasi (loss_score)",
        fontsize=12.5, fontweight="bold",
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


def _strip_patch(
    rgb: tuple[np.ndarray, np.ndarray],
    dndvi: np.ndarray,
    row: int,
    col: int,
    half: int,
) -> np.ndarray:
    """Menyusun strip 3 panel (before RGB | after RGB | dNDVI) untuk satu titik."""
    h, w = dndvi.shape
    r0, r1 = max(row - half, 0), min(row + half + 1, h)
    c0, c1 = max(col - half, 0), min(col + half + 1, w)

    target = 2 * half + 1
    canvas = np.zeros((3, target, target, 3), dtype=np.float32)
    r_off = r0 - (row - half)
    c_off = c0 - (col - half)
    hgt, wid = r1 - r0, c1 - c0

    canvas[0, r_off:r_off + hgt, c_off:c_off + wid] = np.clip(rgb[0][r0:r1, c0:c1], 0.0, 1.0)
    canvas[1, r_off:r_off + hgt, c_off:c_off + wid] = np.clip(rgb[1][r0:r1, c0:c1], 0.0, 1.0)

    cmap = plt.get_cmap("RdBu")
    vals = np.clip((dndvi[r0:r1, c0:c1] + 0.6) / 1.2, 0.0, 1.0)
    canvas[2, r_off:r_off + hgt, c_off:c_off + wid] = cmap(vals)[..., :3]

    gap = np.ones((target, 1, 3), dtype=np.float32)
    return np.concatenate([canvas[0], gap, canvas[1], gap, canvas[2]], axis=1)


def plot_ground_truth_review_sheets(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    points: Sequence[GroundTruthPoint],
    output_dir: Path | str,
    sheet_size: int = 30,
    window_px: int = 6,
    dpi: int = 150,
) -> list[Path]:
    """Membuat lembar montase review visual (before/after/ΔNDVI) untuk pelabelan.

    Setiap sel menampilkan satu titik GT pada jendela `(2*window_px+1)` piksel,
    ditandai kotak putih pada piksel yang dievaluasi. Judul sel memuat label,
    strata, nilai NDVI, dan loss_score sehingga pelabelan dapat diverifikasi
    manual dengan cepat.
    """
    _require_matplotlib()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb = (np.clip(preprocessed.rgb_before_stretched, 0, 1),
           np.clip(preprocessed.rgb_after_stretched, 0, 1))
    dndvi = segmentation.delta_ndvi
    upscale = 5
    gap_px = 1
    panel_w = 2 * window_px + 1
    strip_w = 3 * panel_w + 2 * gap_px

    paths: list[Path] = []
    for sheet_idx, start in enumerate(range(0, len(points), sheet_size), start=1):
        chunk = points[start:start + sheet_size]
        ncols = 5
        nrows = math.ceil(len(chunk) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 1.55),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")

        for ax, pt in zip(axes.ravel(), chunk):
            strip = _strip_patch(rgb, dndvi, pt.row, pt.col, window_px)
            big = np.repeat(np.repeat(strip, upscale, axis=0), upscale, axis=1)
            ax.imshow(big, interpolation="nearest")

            # Kotak penanda piksel yang dievaluasi pada ketiga panel (hitam luar, kuning dalam)
            for k in range(3):
                x = (k * (panel_w + gap_px) + window_px) * upscale
                y = window_px * upscale
                ax.add_patch(mpatches.Rectangle((x - 0.9, y - 0.9), upscale + 1.8, upscale + 1.8,
                                                fill=False, edgecolor="black", linewidth=1.4))
                ax.add_patch(mpatches.Rectangle((x, y), upscale, upscale,
                                                fill=False, edgecolor="yellow", linewidth=0.9))
            short = {LABEL_CLEARED: "C", LABEL_INTACT: "I", LABEL_WATER: "W",
                     LABEL_NOT_ASSESSABLE: "N"}.get(pt.label, "?")
            color = LABEL_PALETTE.get(pt.label, (0, 0, 0))
            ax.set_title(
                f"#{pt.point_id} [{short}] {pt.stratum} ({pt.confidence[0]})\n"
                f"NDVI {pt.ndvi_before:.2f}→{pt.ndvi_after:.2f} | loss {pt.loss_score:.2f}",
                fontsize=5.4, color=color, fontweight="bold", pad=1.5,
            )

        fig.suptitle(
            f"Lembar Review Ground Truth {sheet_idx} — titik {chunk[0].point_id}–{chunk[-1].point_id}\n"
            "Panel: [Sebelum RGB] | [Sesudah RGB] | [ΔNDVI merah=penurunan] — kotak putih = piksel terlabel",
            fontsize=9.5, fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        path = out_dir / f"gt_review_sheet_{sheet_idx:02d}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_confusion_and_metrics(
    point_evaluations: Mapping[str, PointEvaluation],
    reference_evaluations: Mapping[str, ReferenceEvaluation],
    output_path: Path | str | None = None,
    dpi: int = 180,
) -> Any:
    """Confusion matrix titik & referensi serta perbandingan metrik antar metode."""
    _require_matplotlib()
    methods = list(point_evaluations.keys())
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 11.0), constrained_layout=True)

    def _draw_cm(ax: Any, cm: ConfusionMatrix, title: str, normalized: bool = True) -> None:
        arr = cm.as_array().astype(float)
        if normalized and arr.sum() > 0:
            arr_show = arr / arr.sum() * 100.0
            fmt = "{:.2f}%"
        else:
            arr_show = arr
            fmt = "{:,.0f}"
        im = ax.imshow(arr_show, cmap="Blues", vmin=0.0)
        labels = ["Bukan terbuka", "Terbuka"]
        ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Prediksi", fontsize=9.5)
        ax.set_ylabel("Ground truth", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        thresh = arr_show.max() * 0.55 if arr_show.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(j, i, fmt.format(arr_show[i, j]), ha="center", va="center",
                        fontsize=10.5, fontweight="bold",
                        color="white" if arr_show[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    for col, name in enumerate(methods[:2]):
        ev = point_evaluations[name]
        _draw_cm(axes[0, col], ev.confusion,
                 f"Titik GT — {METHOD_DISPLAY_NAMES.get(name, name)}\n"
                 f"IoU={ev.metrics.iou:.3f} | F1={ev.metrics.f1:.3f} | Akurasi={ev.metrics.accuracy:.3f}")

    # Bar chart metrik titik (stratified) dengan error bar IoU
    ax = axes[0, 2]
    metric_names = ["Presisi", "Recall", "F1", "IoU", "Akurasi"]
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(methods), 1)
    colors = {"otsu": "#d95f02", "adaptive": "#1b9e77"}
    for idx, name in enumerate(methods):
        ev = point_evaluations[name]
        vals = [ev.precision_stratified.estimate, ev.recall_stratified.estimate,
                ev.f1_stratified, ev.iou_stratified.estimate, ev.accuracy_stratified.estimate]
        errs = [None, None, None,
                [ev.iou_stratified.estimate - ev.iou_stratified.ci_low,
                 ev.iou_stratified.ci_high - ev.iou_stratified.estimate], None]
        err = None
        if errs[3] is not None:
            err = np.zeros((2, len(vals)))
            err[:, 3] = errs[3]
        ax.bar(x + idx * width - width * (len(methods) - 1) / 2, vals, width * 0.92,
               yerr=err, capsize=3, label=METHOD_DISPLAY_NAMES.get(name, name),
               color=colors.get(name, None), edgecolor="black", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(metric_names, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Nilai (berbobot strata)", fontsize=9.5)
    ax.set_title("Metrik Titik Ground Truth (95% CI pada IoU)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, loc="lower right")

    # Baris bawah: confusion matrix terhadap peta referensi (jumlah piksel)
    for col, name in enumerate(methods[:2]):
        rev = reference_evaluations.get(name)
        if rev is None:
            axes[1, col].axis("off")
            continue
        _draw_cm(axes[1, col], rev.confusion,
                 f"Peta Referensi — {METHOD_DISPLAY_NAMES.get(name, name)}\n"
                 f"IoU={rev.metrics.iou:.3f} | F1={rev.metrics.f1:.3f} | Batas F1={rev.boundary.get('boundary_f1', float('nan')):.3f}",
                 normalized=False)

    ax = axes[1, 2]
    ref_metric_names = ["Presisi", "Recall", "F1", "IoU", "Batas F1", "Objek F1"]
    x = np.arange(len(ref_metric_names))
    for idx, name in enumerate(methods):
        rev = reference_evaluations.get(name)
        if rev is None:
            continue
        vals = [rev.metrics.precision, rev.metrics.recall, rev.metrics.f1, rev.metrics.iou,
                rev.boundary.get("boundary_f1", float("nan")),
                rev.object_summary.get("object_f1", float("nan"))]
        ax.bar(x + idx * width - width * (len(methods) - 1) / 2, vals, width * 0.92,
               label=METHOD_DISPLAY_NAMES.get(name, name), color=colors.get(name, None),
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(ref_metric_names, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Nilai", fontsize=9.5)
    ax.set_title("Metrik terhadap Peta Referensi (piksel, batas, objek)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, loc="lower right")

    fig.suptitle("Evaluasi Kuantitatif Tahap 7 — Akurasi, Batas, dan Objek", fontsize=13.5, fontweight="bold")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


def plot_error_analysis(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    error_summary: ErrorSummary,
    reference_clean: np.ndarray,
    output_path: Path | str | None = None,
    dpi: int = 180,
) -> Any:
    """Peta error kategorikal + komposisi penyebab komisi & omisi."""
    _require_matplotlib()
    extent, xlabel, ylabel = _compute_map_extent_km(
        reference_clean.shape, preprocessed.profile, math.sqrt(segmentation.pixel_area_m2)
    )
    rgb_after = np.clip(preprocessed.rgb_after_stretched, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel 1: peta error (overlay pada citra after yang diredupkan)
    axes[0].imshow(rgb_after, extent=extent, origin="upper", alpha=0.55)
    palette = np.array([[0, 0, 0, 0], [0.15, 0.65, 0.25, 0.85], [0.90, 0.10, 0.10, 0.85],
                        [0.10, 0.35, 0.90, 0.85], [0, 0, 0, 0]], dtype=float)
    cmap = ListedColormap(palette)
    shown = error_summary.error_map.copy()
    shown[shown == 255] = 4
    axes[0].imshow(shown, cmap=cmap, vmin=0, vmax=4, extent=extent, origin="upper", interpolation="nearest")
    axes[0].set_title(
        f"Peta Error — {METHOD_DISPLAY_NAMES.get(error_summary.method_name, error_summary.method_name)}\n"
        f"Komisi (FP) {error_summary.fp_ha:,.1f} ha | Omisi (FN) {error_summary.fn_ha:,.1f} ha",
        fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel(xlabel, fontsize=8.5); axes[0].set_ylabel(ylabel, fontsize=8.5)
    axes[0].grid(color="white", alpha=0.2, linestyle="--", linewidth=0.5)
    _add_scalebar_and_north_arrow(axes[0], extent)
    handles = [mpatches.Patch(color=palette[1][:3], label="True Positive"),
               mpatches.Patch(color=palette[2][:3], label="False Positive (komisi)"),
               mpatches.Patch(color=palette[3][:3], label="False Negative (omisi)")]
    axes[0].legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)

    # Panel 2 & 3: komposisi penyebab
    for ax, rows, title in (
        (axes[1], error_summary.fp_breakdown, "Penyebab False Positive (komisi)"),
        (axes[2], error_summary.fn_breakdown, "Penyebab False Negative (omisi)"),
    ):
        names = [row["cause"].replace("_", " ") for row in rows][::-1]
        vals = [row["percent"] for row in rows][::-1]
        areas = [row["area_ha"] for row in rows][::-1]
        bars = ax.barh(names, vals, color="#c0504d" if "False Positive" in title else "#4f81bd",
                       edgecolor="black", linewidth=0.5)
        for bar, area in zip(bars, areas):
            ax.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.1f}% ({area:,.0f} ha)", va="center", fontsize=8)
        ax.set_xlim(0, max(vals + [1.0]) * 1.35)
        ax.set_xlabel("Proporsi piksel error (%)", fontsize=9)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle("Analisis Error Tahap 7 — Di Mana dan Mengapa Segmentasi Salah?",
                 fontsize=13.5, fontweight="bold")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


def plot_threshold_sensitivity(
    sensitivity_rows: Sequence[Mapping[str, Any]],
    pr_summary: Mapping[str, Any],
    output_path: Path | str | None = None,
    dpi: int = 170,
) -> Any:
    """Kurva presisi/recall/F1 terhadap ambang loss_score + kurva PR."""
    _require_matplotlib()
    if not sensitivity_rows:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "Tidak ada titik GT untuk analisis sensitivitas", ha="center")
        return fig

    t = np.array([row["threshold"] for row in sensitivity_rows])
    precision = np.array([row["precision"] for row in sensitivity_rows])
    recall = np.array([row["recall"] for row in sensitivity_rows])
    f1 = np.array([row["f1"] for row in sensitivity_rows])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    axes[0].plot(t, precision, label="Presisi", color="#1b9e77", linewidth=2)
    axes[0].plot(t, recall, label="Recall", color="#d95f02", linewidth=2)
    axes[0].plot(t, f1, label="F1", color="#7570b3", linewidth=2)
    best_t = float(pr_summary.get("best_f1_threshold", float("nan")))
    axes[0].axvline(best_t, color="black", linestyle="--", linewidth=1.2,
                    label=f"Ambang F1 optimal = {best_t:.2f}")
    otsu_t = pr_summary.get("method_thresholds", {}).get("otsu")
    if otsu_t is not None:
        axes[0].axvline(float(otsu_t), color="#d62728", linestyle=":", linewidth=1.4,
                        label=f"Ambang Otsu = {float(otsu_t):.2f}")
    axes[0].set_xlabel("Ambang loss_score", fontsize=10)
    axes[0].set_ylabel("Nilai metrik (titik GT)", fontsize=10)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Sensitivitas Ambang Segmentasi", fontsize=11, fontweight="bold")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(fontsize=8.5, loc="lower left")

    order = np.argsort(t)
    axes[1].plot(recall[order], precision[order], color="#7570b3", linewidth=1.8, marker="o",
                 markersize=2.5)
    axes[1].scatter([pr_summary.get("best_recall", float("nan"))],
                    [pr_summary.get("best_precision", float("nan"))],
                    s=90, color="#d62728", zorder=5, label="F1 optimal")
    axes[1].set_xlabel("Recall", fontsize=10)
    axes[1].set_ylabel("Presisi", fontsize=10)
    axes[1].set_xlim(0, 1.02); axes[1].set_ylim(0, 1.05)
    axes[1].set_title(
        f"Kurva Precision–Recall (AP = {pr_summary.get('average_precision', float('nan')):.3f})",
        fontsize=11, fontweight="bold")
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Pemilihan Ambang yang Optimal Berdasarkan Ground Truth",
                 fontsize=13, fontweight="bold")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 7.10 Orkestrasi Tahap 7 & Ekspor Tabel/Figure
# ---------------------------------------------------------------------------


def _write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> Path:
    """Menulis daftar dict ke CSV (stdlib, tanpa pandas)."""
    import csv

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fieldnames})
    return out


def _csv_value(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return round(value, 6)
    return value


def _gt_summary(
    points: Sequence[GroundTruthPoint],
    population: Mapping[str, int],
    total_pixels: int,
    pixel_area_m2: float = 100.0,
) -> dict[str, Any]:
    """Ringkasan komposisi label & strata ground truth."""
    counts = {label: sum(1 for p in points if p.label == label)
              for label in (LABEL_CLEARED, LABEL_INTACT, LABEL_WATER, LABEL_NOT_ASSESSABLE)}
    strata_rows: list[dict[str, Any]] = []
    for spec in STRATA_DEFINITION:
        name = str(spec["name"])
        sel = [p for p in points if p.stratum == name]
        strata_rows.append({
            "stratum": name,
            "label": spec["label"],
            "N_pixels": int(population.get(name, 0)),
            "area_total_ha": int(population.get(name, 0)) * pixel_area_m2 / 10_000.0,
            "weight": _safe_div(population.get(name, 0), total_pixels, 0.0),
            "n_points": len(sel),
            "n_cleared": sum(1 for p in sel if p.label == LABEL_CLEARED),
            "n_intact": sum(1 for p in sel if p.label == LABEL_INTACT),
            "n_other": sum(1 for p in sel if p.label in (LABEL_WATER, LABEL_NOT_ASSESSABLE)),
        })
    return {
        "n_points": len(points),
        "n_analysis": sum(1 for p in points if p.role == "analysis"),
        "n_diagnostic": sum(1 for p in points if p.role == "diagnostic"),
        "counts": counts,
        "prevalence_cleared": _safe_div(counts[LABEL_CLEARED],
                                        counts[LABEL_CLEARED] + counts[LABEL_INTACT], 0.0),
        "label_sources": sorted({p.label_source for p in points}),
        "reviewed": any(p.label_source == "visual_review" for p in points),
        "mean_confidence": _safe_div(
            sum(2 if p.confidence == "high" else 1 if p.confidence == "medium" else 0 for p in points),
            2.0 * len(points), 0.0),
        "strata": strata_rows,
        "total_population_pixels": int(total_pixels),
    }


def run_analysis_pipeline(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    ground_truth_path: Path | str | None = None,
    ground_truth_points: Sequence[GroundTruthPoint] | None = None,
    method_masks: Mapping[str, np.ndarray] | None = None,
    method_labels: Mapping[str, np.ndarray] | None = None,
    method_thresholds: Mapping[str, float] | None = None,
    reference_params: Mapping[str, float] | None = None,
    output_dir: Path | str | None = None,
    output_tables_dir: Path | str | None = None,
    output_figure_dir: Path | str | None = None,
    sample_seed: int = 42,
    sample_allocation: Mapping[str, int] | None = None,
    boundary_tolerance_px: float = 2.0,
    object_min_iou: float = 0.5,
    reference_min_pixels: int = REFERENCE_MIN_PIXELS,
    generate_figures: bool = True,
    dpi: int = 180,
) -> AnalysisResult:
    """Menjalankan seluruh Tahap 7 (evaluasi, analisis error, diskusi kuantitatif).

    Alur:
      1. Membangun peta referensi (aturan ambang tetap) + objek referensi (CCL).
      2. Memuat ground truth (GeoJSON terverifikasi) atau membuat sampel berlapis
         baru bila belum tersedia (disimpan sebagai kandidat untuk direview).
      3. Evaluasi titik (confusion matrix, metrik berbobot strata, estimasi luas).
      4. Evaluasi peta referensi (piksel, batas, objek).
      5. Analisis error (komisi/omisi + atribusi penyebab).
      6. Sensitivitas ambang & kurva precision–recall.
      7. Perbandingan metode (McNemar, IoU antar-metode) dan headline penelitian.
    """
    pixel_area_m2 = float(segmentation.pixel_area_m2)
    pixel_size_m = math.sqrt(pixel_area_m2)

    # --- 1. Peta referensi ---
    ref_mask_raw, ref_params = reference_delineation_mask(preprocessed, segmentation, reference_params)
    ref_clean, ref_labels, n_ref = build_reference_objects(ref_mask_raw, reference_min_pixels)
    brightness = compute_brightness_after(preprocessed)

    # --- 2. Ground truth ---
    reviewed = False
    points: list[GroundTruthPoint]
    if ground_truth_points is not None:
        points = list(ground_truth_points)
    elif ground_truth_path is not None and Path(ground_truth_path).exists():
        points = load_ground_truth_geojson(ground_truth_path)
    else:
        points = sample_ground_truth_points(
            preprocessed, segmentation, ref_clean, allocation=sample_allocation,
            seed=sample_seed, brightness=brightness,
        )
        if output_tables_dir is not None:
            save_ground_truth_geojson(points, Path(output_tables_dir) / "gt_points_candidates.geojson",
                                      preprocessed.profile)
    reviewed = any(p.label_source == "visual_review" for p in points)

    population, total_pixels = _analysis_population(segmentation)
    gt_summary = _gt_summary(points, population, total_pixels, pixel_area_m2)

    # --- 3. Metode yang dievaluasi ---
    masks: dict[str, np.ndarray] = {"otsu": segmentation.otsu_clean, "adaptive": segmentation.adaptive_clean}
    labels_map: dict[str, np.ndarray] = {"otsu": segmentation.otsu_labels, "adaptive": segmentation.adaptive_labels}
    if method_masks:
        masks.update({k: np.asarray(v, dtype=bool) for k, v in method_masks.items()})
    if method_labels:
        labels_map.update({k: np.asarray(v) for k, v in method_labels.items()})
    thresholds = {
        "otsu": float(segmentation.otsu_scratch.threshold_score),
        "adaptive": float(segmentation.adaptive_scratch.min_score),
    }
    if method_thresholds:
        thresholds.update({k: float(v) for k, v in method_thresholds.items()})

    # --- 4. Evaluasi titik ---
    point_evaluations: dict[str, PointEvaluation] = {}
    for name, mask in masks.items():
        point_evaluations[name] = evaluate_points(
            mask, points, population, total_pixels, pixel_area_m2, name
        )

    # --- 5. Evaluasi peta referensi ---
    reference_evaluations: dict[str, ReferenceEvaluation] = {}
    for name, mask in masks.items():
        n_pred = int(labels_map[name].max()) if name in labels_map else 0
        reference_evaluations[name] = evaluate_reference(
            mask, labels_map.get(name, np.zeros_like(ref_labels)), n_pred,
            ref_clean, ref_labels, n_ref, segmentation.analysis_mask,
            pixel_size_m, pixel_area_m2, name, boundary_tolerance_px, object_min_iou,
        )

    # --- 6. Analisis error ---
    error_summaries: dict[str, ErrorSummary] = {}
    for name, mask in masks.items():
        error_summaries[name] = analyze_errors(
            mask, labels_map.get(name, np.zeros_like(ref_labels)),
            ref_clean, ref_labels, segmentation, preprocessed, brightness,
            pixel_area_m2, pixel_size_m, name, thresholds.get(name, 0.0),
        )

    # --- 7. Perbandingan metode ---
    comparison: dict[str, Any] = {}
    if "otsu" in point_evaluations and "adaptive" in point_evaluations:
        strata_names = {str(s["name"]) for s in STRATA_DEFINITION}
        shared = [p for p in points if p.role == "analysis" and p.stratum in strata_names
                  and p.label in (LABEL_CLEARED, LABEL_INTACT)]
        gt_shared = np.array([p.label == LABEL_CLEARED for p in shared], dtype=bool)
        corr_otsu = np.array([bool(masks["otsu"][p.row, p.col]) == g for p, g in zip(shared, gt_shared)])
        corr_adapt = np.array([bool(masks["adaptive"][p.row, p.col]) == g for p, g in zip(shared, gt_shared)])
        mcnemar = mcnemar_test_scratch(corr_otsu, corr_adapt)
        cm_between = confusion_matrix_scratch(masks["otsu"], masks["adaptive"], segmentation.analysis_mask)
        metrics_between = compute_binary_metrics(cm_between)
        area_otsu = float(np.count_nonzero(masks["otsu"])) * pixel_area_m2 / 10_000.0
        area_adapt = float(np.count_nonzero(masks["adaptive"])) * pixel_area_m2 / 10_000.0
        comparison = {
            "mcnemar_point": mcnemar,
            "iou_between_methods": metrics_between.iou,
            "dice_between_methods": metrics_between.dice,
            "agreement_percent": metrics_between.accuracy * 100.0,
            "area_otsu_ha": area_otsu,
            "area_adaptive_ha": area_adapt,
            "area_difference_ha": area_otsu - area_adapt,
            "area_difference_pct": _safe_div(area_otsu - area_adapt, area_adapt, 0.0) * 100.0,
            "point_accuracy_otsu": float(np.mean(corr_otsu)),
            "point_accuracy_adaptive": float(np.mean(corr_adapt)),
        }

    # --- 8. Sensitivitas ambang ---
    sensitivity_rows, pr_summary = threshold_sensitivity(points, reference_thresholds=thresholds)

    # --- 9. Headline penelitian ---
    best_name = max(point_evaluations, key=lambda k: point_evaluations[k].f1_stratified)
    best_point = point_evaluations[best_name]
    best_error = error_summaries.get(best_name)
    headline = {
        "n_gt_points": len(points),
        "gt_reviewed": reviewed,
        "prevalence_cleared_points": gt_summary["prevalence_cleared"],
        "area_estimate_ha": best_point.area_cleared_ha.estimate,
        "area_estimate_ci_low_ha": best_point.area_cleared_ha.ci_low,
        "area_estimate_ci_high_ha": best_point.area_cleared_ha.ci_high,
        "area_estimate_se_ha": best_point.area_cleared_ha.std_error,
        "analysis_area_ha": best_point.area_total_ha,
        "reference_area_ha": float(np.count_nonzero(ref_clean)) * pixel_area_m2 / 10_000.0,
        "best_method": best_name,
        "best_method_point_f1": best_point.f1_stratified,
        "best_method_point_iou": best_point.iou_stratified.estimate,
        "best_method_point_iou_ci": [best_point.iou_stratified.ci_low, best_point.iou_stratified.ci_high],
        "best_method_point_precision": best_point.precision_stratified.estimate,
        "best_method_point_recall": best_point.recall_stratified.estimate,
        "dominant_fp_cause": best_error.fp_breakdown[0]["cause"] if best_error and best_error.fp_breakdown else None,
        "dominant_fn_cause": best_error.fn_breakdown[0]["cause"] if best_error and best_error.fn_breakdown else None,
        "optimal_threshold": pr_summary.get("best_f1_threshold"),
        "average_precision": pr_summary.get("average_precision"),
        "mcnemar_p_value": comparison.get("mcnemar_point", {}).get("p_value"),
        "method_agreement_percent": comparison.get("agreement_percent"),
        "pixel_area_m2": pixel_area_m2,
        "pixel_size_m": pixel_size_m,
    }

    # --- 10. Ekspor tabel & figure ---
    outputs: dict[str, list[str]] = {"tables": [], "figures": [], "raster": []}
    tables_dir = Path(output_tables_dir) if output_tables_dir is not None else None
    figures_dir = Path(output_figure_dir) if output_figure_dir is not None else None
    data_dir = Path(output_dir) if output_dir is not None else None

    if tables_dir is not None:
        outputs["tables"].append(str(_write_csv(tables_dir / "gt_points.csv",
                                                [p.to_dict() for p in points])))
        outputs["tables"].append(str(_write_csv(tables_dir / "gt_strata_summary.csv", gt_summary["strata"])))
        outputs["tables"].append(str(_write_csv(
            tables_dir / "point_metrics_comparison.csv",
            [ev.to_dict() for ev in point_evaluations.values()])))
        for name, ev in point_evaluations.items():
            outputs["tables"].append(str(_write_csv(
                tables_dir / f"point_evaluation_{name}.csv", ev.per_stratum)))
        outputs["tables"].append(str(_write_csv(
            tables_dir / "reference_metrics_comparison.csv",
            [ev.to_dict() for ev in reference_evaluations.values()])))
        for name, rev in reference_evaluations.items():
            outputs["tables"].append(str(_write_csv(
                tables_dir / f"object_matches_{name}.csv",
                [m.to_dict() for m in rev.object_matches])))
        for name, err in error_summaries.items():
            rows = [{"error_type": "FP", **row} for row in err.fp_breakdown]
            rows += [{"error_type": "FN", **row} for row in err.fn_breakdown]
            outputs["tables"].append(str(_write_csv(tables_dir / f"error_breakdown_{name}.csv", rows)))
            outputs["tables"].append(str(_write_csv(
                tables_dir / f"error_worst_{name}.csv",
                [{"error_type": "commission", **row} for row in err.worst_commission]
                + [{"error_type": "omission", **row} for row in err.worst_omission])))
        outputs["tables"].append(str(_write_csv(tables_dir / "threshold_sensitivity.csv", sensitivity_rows)))
        outputs["tables"].append(str(_write_csv(
            tables_dir / "method_comparison.csv",
            [{"metric": k, "value": (json.dumps(v) if isinstance(v, (dict, list)) else v)}
             for k, v in comparison.items()])))
        headline_path = tables_dir / "analysis_headline.json"
        headline_path.write_text(json.dumps(headline, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs["tables"].append(str(headline_path))

    if data_dir is not None:
        data_dir.mkdir(parents=True, exist_ok=True)
        mask_path = data_dir / "reference_mask.tif"
        save_geotiff(mask_path, ref_clean.astype(np.uint8), preprocessed.profile,
                     dtype="uint8", nodata=255)
        outputs["raster"].append(str(mask_path))

    if figures_dir is not None and generate_figures:
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig_gt = plot_ground_truth_map(preprocessed, segmentation, points,
                                       figures_dir / "stage7_ground_truth_map.png", dpi)
        plt.close(fig_gt)
        outputs["figures"].append(str(figures_dir / "stage7_ground_truth_map.png"))

        fig_metrics = plot_confusion_and_metrics(point_evaluations, reference_evaluations,
                                                 figures_dir / "stage7_metrics_comparison.png", dpi)
        plt.close(fig_metrics)
        outputs["figures"].append(str(figures_dir / "stage7_metrics_comparison.png"))

        for name, err in error_summaries.items():
            fig_err = plot_error_analysis(preprocessed, segmentation, err, ref_clean,
                                          figures_dir / f"stage7_error_{name}.png", dpi)
            plt.close(fig_err)
            outputs["figures"].append(str(figures_dir / f"stage7_error_{name}.png"))

        fig_thr = plot_threshold_sensitivity(sensitivity_rows, pr_summary,
                                             figures_dir / "stage7_threshold_sensitivity.png", dpi)
        plt.close(fig_thr)
        outputs["figures"].append(str(figures_dir / "stage7_threshold_sensitivity.png"))

        review_paths = plot_ground_truth_review_sheets(preprocessed, segmentation, points,
                                                       figures_dir / "review", dpi=130)
        outputs["figures"].extend(str(p) for p in review_paths)

    return AnalysisResult(
        before_id=preprocessed.before_id,
        after_id=preprocessed.after_id,
        pixel_area_m2=pixel_area_m2,
        ground_truth=points,
        gt_summary=gt_summary,
        reference_mask=ref_clean,
        reference_labels=ref_labels,
        reference_params=ref_params,
        point_evaluations=point_evaluations,
        reference_evaluations=reference_evaluations,
        error_summaries=error_summaries,
        method_comparison=comparison,
        threshold_sensitivity=sensitivity_rows,
        pr_summary=pr_summary,
        headline=headline,
        outputs=outputs,
    )


