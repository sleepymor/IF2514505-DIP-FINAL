"""Tahap 4: Processing & Segmentation (Merauke Food Estate — Wanam)

Modul ini mengimplementasikan seluruh tahapan processing dan segmentasi untuk
mendeteksi pembukaan lahan (land clearing) antara citra before dan after:
  1. Komputasi indeks spektral: NDVI dan NDWI
  2. Change detection: Delta NDVI, Delta NDWI, water masking, dan skor kehilangan vegetasi
  3. Thresholding — minimal 2 metode dibandingkan, keduanya ditulis FROM SCRATCH
     berdasarkan definisi matematis dan dibandingkan dengan implementasi library:
       a. Otsu Thresholding (from scratch vs OpenCV / scikit-image)
       b. Adaptive Thresholding berbasis Integral Image (from scratch vs OpenCV / scikit-image)
  4. Pembersihan morfologi biner (from scratch: erosi, dilasi, opening, closing)
     dibandingkan dengan OpenCV / scikit-image
  5. Connected Component Labeling (from scratch: Two-Pass Run-Length Union-Find)
     dan penyaringan patch noise berdasarkan luas minimum

Ditulis oleh: Anggota 2 (Algoritma Pemrosesan Citra — Core DIP)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from skimage import filters as sk_filters
    from skimage import measure as sk_measure
    from skimage import morphology as sk_morphology
except ImportError:  # pragma: no cover
    sk_filters = None  # type: ignore[assignment]
    sk_measure = None  # type: ignore[assignment]
    sk_morphology = None  # type: ignore[assignment]

from src.preprocessing import PreprocessedPair, save_geotiff


# ---------------------------------------------------------------------------
# Struktur data hasil Tahap 4
# ---------------------------------------------------------------------------


@dataclass
class OtsuResult:
    """Hasil segmentasi Otsu thresholding."""

    threshold_uint8: int
    threshold_score: float
    between_class_variance: np.ndarray
    mask: np.ndarray
    implementation: str = "scratch"


@dataclass
class AdaptiveResult:
    """Hasil segmentasi Adaptive thresholding."""

    window_size: int
    offset_c: float
    min_score: float
    local_mean: np.ndarray
    mask: np.ndarray
    implementation: str = "scratch"


@dataclass
class MaskComparison:
    """Metrik kesepakatan antara dua mask biner."""

    name_a: str
    name_b: str
    pixels_a: int
    pixels_b: int
    area_a_ha: float
    area_b_ha: float
    intersection: int
    union: int
    iou: float
    dice: float
    agreement_percent: float


@dataclass
class SegmentationResult:
    """Kumpulan lengkap hasil Tahap 4 (Processing & Segmentation)."""

    ndvi_before: np.ndarray
    ndvi_after: np.ndarray
    ndwi_before: np.ndarray
    ndwi_after: np.ndarray
    delta_ndvi: np.ndarray
    delta_ndwi: np.ndarray
    loss_score: np.ndarray
    loss_uint8: np.ndarray
    analysis_mask: np.ndarray
    otsu_scratch: OtsuResult
    adaptive_scratch: AdaptiveResult
    otsu_clean: np.ndarray
    adaptive_clean: np.ndarray
    otsu_labels: np.ndarray
    adaptive_labels: np.ndarray
    otsu_n_patches: int
    adaptive_n_patches: int
    pixel_area_m2: float
    comparisons: list[MaskComparison] = field(default_factory=list)
    library_checks: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 4.1 Komputasi Indeks Spektral (NDVI & NDWI)
# ---------------------------------------------------------------------------


def _normalized_difference(band_a: np.ndarray, band_b: np.ndarray) -> np.ndarray:
    """Menghitung (band_a - band_b) / (band_a + band_b) secara aman terhadap NaN/0."""
    a = np.asarray(band_a, dtype=np.float32)
    b = np.asarray(band_b, dtype=np.float32)
    num = a - b
    den = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > 1e-6)
    np.divide(num, den, out=out, where=valid)
    return np.clip(out, -1.0, 1.0)


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Menghitung Normalized Difference Vegetation Index.

    NDVI = (B08 - B04) / (B08 + B04), rentang [-1, 1].
    Vegetasi rapat bernilai tinggi (~0,5–0,9); lahan terbuka / tanah kosong rendah (~0,0–0,25).
    """
    return _normalized_difference(nir, red)


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Menghitung Normalized Difference Water Index (McFeeters, 1996).

    NDWI = (B03 - B08) / (B03 + B08), rentang [-1, 1].
    Badan air bernilai positif (> 0,0 s.d. > 0,2); vegetasi bernilai negatif.
    """
    return _normalized_difference(green, nir)


# ---------------------------------------------------------------------------
# 4.2 Change Detection (Delta NDVI, Delta NDWI, Water Masking, Skor Loss)
# ---------------------------------------------------------------------------


def compute_change_maps(
    ndvi_before: np.ndarray,
    ndvi_after: np.ndarray,
    ndwi_before: np.ndarray,
    ndwi_after: np.ndarray,
    valid_mask: np.ndarray,
    scl_water_mask: np.ndarray | None = None,
    ndwi_water_threshold: float = 0.20,
    min_initial_ndvi: float = 0.30,
) -> dict[str, np.ndarray]:
    """Menghitung peta perubahan spektral dan skor kehilangan vegetasi (land clearing).

    Aturan analisis:
      - `delta_ndvi` = NDVI_after - NDVI_before (negatif -> penurunan vegetasi).
      - `delta_ndwi` = NDWI_after - NDWI_before.
      - Badan air (berdasarkan SCL == 6 atau NDWI_before > `ndwi_water_threshold`)
        dikecualikan dari `analysis_mask` agar fluktuasi permukaan air tidak
        terdeteksi sebagai pembukaan lahan.
      - `loss_score` = max(0, -delta_ndvi) pada piksel yang awalnya bervegetasi
        (`ndvi_before >= min_initial_ndvi`), bernilai 0 pada piksel non-vegetasi awal,
        dan NaN di luar `analysis_mask`.
    """
    finite = (
        valid_mask
        & np.isfinite(ndvi_before)
        & np.isfinite(ndvi_after)
        & np.isfinite(ndwi_before)
        & np.isfinite(ndwi_after)
    )
    water = ndwi_before > ndwi_water_threshold
    if scl_water_mask is not None:
        water = water | np.asarray(scl_water_mask, dtype=bool)

    analysis_mask = finite & (~water)

    delta_ndvi = np.full(ndvi_before.shape, np.nan, dtype=np.float32)
    delta_ndwi = np.full(ndvi_before.shape, np.nan, dtype=np.float32)
    delta_ndvi[finite] = ndvi_after[finite] - ndvi_before[finite]
    delta_ndwi[finite] = ndwi_after[finite] - ndwi_before[finite]

    loss_score = np.full(ndvi_before.shape, np.nan, dtype=np.float32)
    raw_loss = np.clip(-delta_ndvi, 0.0, 2.0)
    initially_vegetated = ndvi_before >= min_initial_ndvi
    loss_score[analysis_mask] = np.where(
        initially_vegetated[analysis_mask],
        raw_loss[analysis_mask],
        0.0,
    )

    return {
        "delta_ndvi": delta_ndvi,
        "delta_ndwi": delta_ndwi,
        "water_mask": water,
        "analysis_mask": analysis_mask,
        "loss_score": loss_score,
    }


def quantize_score_uint8(
    score: np.ndarray,
    max_score: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mengkuantisasi skor kontinu [0, max_score] ke skala 8-bit [0, 255]."""
    arr = np.asarray(score, dtype=np.float32)
    scaled = np.clip(np.nan_to_num(arr, nan=0.0) / max_score, 0.0, 1.0) * 255.0
    q = np.rint(scaled).astype(np.uint8)
    if valid_mask is not None:
        q = np.where(valid_mask, q, 0).astype(np.uint8)
    return q


# ---------------------------------------------------------------------------
# 4.3 Algoritma Core #1 (FROM SCRATCH): Otsu Thresholding
# ---------------------------------------------------------------------------


def otsu_threshold_scratch(
    image_uint8: np.ndarray,
    valid_mask: np.ndarray | None = None,
    max_score: float = 1.0,
    ignore_zero: bool = False,
) -> OtsuResult:
    """Implementasi Otsu Thresholding dari scratch berdasarkan definisi matematis.

    Tujuan Otsu (1979): mencari ambang t in {0, ..., 254} yang memaksimalkan
    varians antar-kelas (between-class variance):
        sigma_B^2(t) = omega_0(t) * omega_1(t) * (mu_0(t) - mu_1(t))^2
    dengan:
        p_i       = h_i / N                     (probabilitas intensitas ke-i)
        omega_0(t)= sum_{i=0}^{t} p_i           (probabilitas kelas latar)
        omega_1(t)= 1 - omega_0(t)              (probabilitas kelas objek)
        mu_0(t)   = (1 / omega_0(t)) * sum_{i=0}^{t} i * p_i
        mu_1(t)   = (mu_T - sum_{i=0}^{t} i * p_i) / omega_1(t)

    Aturan segmentasi: piksel termasuk kelas perubahan (foreground) jika > t.
    """
    img = np.asarray(image_uint8, dtype=np.uint8)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
    else:
        mask = np.ones(img.shape, dtype=bool)

    sample_mask = mask & (img > 0) if ignore_zero else mask
    vals = img[sample_mask]
    if vals.size == 0:
        empty = np.zeros(img.shape, dtype=bool)
        return OtsuResult(
            threshold_uint8=0,
            threshold_score=0.0,
            between_class_variance=np.zeros(256, dtype=np.float64),
            mask=empty,
            implementation="scratch",
        )

    # 1. Histogram 256 bin dan probabilitas p_i
    hist = np.bincount(vals, minlength=256).astype(np.float64)
    total = float(vals.size)
    prob = hist / total
    intensities = np.arange(256, dtype=np.float64)

    # 2. Probabilitas kumulatif omega_0(t) dan mean kumulatif
    omega_0 = np.cumsum(prob)
    omega_1 = 1.0 - omega_0
    cum_mean = np.cumsum(intensities * prob)
    mu_total = cum_mean[-1]

    # 3. Varians antar-kelas sigma_B^2(t) = (mu_T * omega_0 - cum_mean)^2 / (omega_0 * omega_1)
    #    (identitas aljabar eksak dari omega_0 * omega_1 * (mu_0 - mu_1)^2)
    denom = omega_0 * omega_1
    sigma_b2 = np.zeros(256, dtype=np.float64)
    valid_bins = denom > 1e-12
    sigma_b2[valid_bins] = ((mu_total * omega_0[valid_bins] - cum_mean[valid_bins]) ** 2) / denom[valid_bins]

    # 4. Pilih threshold t yang memaksimalkan sigma_B^2(t)
    #    Jika terdapat lembah datar (beberapa bin bernilai maksimum identik),
    #    ambil titik tengahnya agar sejajar dengan konvensi OpenCV / scikit-image.
    max_val = float(np.max(sigma_b2))
    if max_val <= 0.0:
        best_t = 0
    else:
        best_indices = np.flatnonzero(np.isclose(sigma_b2, max_val, rtol=1e-12, atol=1e-12))
        best_t = int(round(float(np.mean(best_indices))))
    seg_mask = mask & (img > best_t)

    return OtsuResult(
        threshold_uint8=best_t,
        threshold_score=float(best_t / 255.0 * max_score),
        between_class_variance=sigma_b2,
        mask=seg_mask,
        implementation="scratch",
    )


def otsu_threshold_library(
    image_uint8: np.ndarray,
    valid_mask: np.ndarray | None = None,
    max_score: float = 1.0,
    ignore_zero: bool = False,
) -> OtsuResult | None:
    """Pembanding Otsu Thresholding menggunakan library (OpenCV atau scikit-image)."""
    img = np.asarray(image_uint8, dtype=np.uint8)
    mask = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else np.ones(img.shape, dtype=bool)
    sample_mask = mask & (img > 0) if ignore_zero else mask
    vals = img[sample_mask]
    if vals.size == 0:
        return None

    if cv2 is not None:
        thresh_val, _ = cv2.threshold(
            vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        t_int = int(round(float(thresh_val)))
        return OtsuResult(
            threshold_uint8=t_int,
            threshold_score=float(t_int / 255.0 * max_score),
            between_class_variance=np.zeros(256, dtype=np.float64),
            mask=mask & (img > t_int),
            implementation="opencv",
        )

    if sk_filters is not None:
        t_int = int(round(float(sk_filters.threshold_otsu(vals))))
        return OtsuResult(
            threshold_uint8=t_int,
            threshold_score=float(t_int / 255.0 * max_score),
            between_class_variance=np.zeros(256, dtype=np.float64),
            mask=mask & (img > t_int),
            implementation="skimage",
        )

    return None


# ---------------------------------------------------------------------------
# 4.4 Algoritma Core #2 (FROM SCRATCH): Adaptive Thresholding (Integral Image)
# ---------------------------------------------------------------------------


def compute_integral_image_scratch(image: np.ndarray) -> np.ndarray:
    """Membangun Integral Image (Summed-Area Table) dari scratch dengan padding nol.

    Untuk citra berukuran (H, W), output berukuran (H+1, W+1) dengan baris-0 dan
    kolom-0 bernilai 0, sehingga jumlah piksel pada kotak [r0, r1) x [c0, c1) adalah:
        S = II[r1, c1] - II[r0, c1] - II[r1, c0] + II[r0, c0]
    Kompleksitas komputasi: O(H*W) untuk pembuatan, O(1) per piksel untuk query.
    """
    arr = np.asarray(image, dtype=np.float64)
    h, w = arr.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return integral


def adaptive_threshold_scratch(
    score: np.ndarray,
    valid_mask: np.ndarray | None = None,
    window_size: int = 51,
    offset_c: float = 0.08,
    min_score: float = 0.15,
) -> AdaptiveResult:
    """Implementasi Adaptive Mean Thresholding dari scratch berbasis Integral Image.

    Setiap piksel dibandingkan terhadap rata-rata lokal jendela W x W di sekitarnya:
        T(y, x) = mu_local(y, x) + offset_c
    Piksel diklasifikasikan sebagai pembukaan lahan jika:
        score(y, x) > T(y, x)  DAN  score(y, x) >= min_score

    Keunggulan dibanding library standar:
      - Menggunakan dua integral image (nilai & mask valid) sehingga piksel awan/NaN
        di dalam jendela lokal tidak membias rata-rata lokal.
      - Syarat `min_score` mencegah false positive pada area homogen tanpa perubahan.
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size harus bilangan ganjil >= 3, diterima: {window_size}")

    arr = np.asarray(score, dtype=np.float64)
    finite = np.isfinite(arr)
    mask = (np.asarray(valid_mask, dtype=bool) & finite) if valid_mask is not None else finite

    clean_vals = np.where(mask, arr, 0.0)
    mask_float = mask.astype(np.float64)

    ii_val = compute_integral_image_scratch(clean_vals)
    ii_cnt = compute_integral_image_scratch(mask_float)

    h, w = arr.shape
    r = window_size // 2

    rows = np.arange(h)
    cols = np.arange(w)
    r0 = np.clip(rows - r, 0, h)
    r1 = np.clip(rows + r + 1, 0, h)
    c0 = np.clip(cols - r, 0, w)
    c1 = np.clip(cols + r + 1, 0, w)

    # Query kotak lokal dalam O(1) per piksel secara tervektorisasi
    local_sum = (
        ii_val[np.ix_(r1, c1)]
        - ii_val[np.ix_(r0, c1)]
        - ii_val[np.ix_(r1, c0)]
        + ii_val[np.ix_(r0, c0)]
    )
    local_cnt = (
        ii_cnt[np.ix_(r1, c1)]
        - ii_cnt[np.ix_(r0, c1)]
        - ii_cnt[np.ix_(r1, c0)]
        + ii_cnt[np.ix_(r0, c0)]
    )

    local_mean = np.zeros((h, w), dtype=np.float32)
    has_support = local_cnt > 0
    local_mean[has_support] = (local_sum[has_support] / local_cnt[has_support]).astype(np.float32)

    threshold_map = local_mean + offset_c
    seg_mask = mask & (arr > threshold_map) & (arr >= min_score)

    return AdaptiveResult(
        window_size=window_size,
        offset_c=offset_c,
        min_score=min_score,
        local_mean=local_mean,
        mask=seg_mask,
        implementation="scratch",
    )


def adaptive_threshold_library(
    image_uint8: np.ndarray,
    valid_mask: np.ndarray | None = None,
    window_size: int = 51,
    offset_c_uint8: int = 20,
    min_uint8: int = 38,
) -> np.ndarray | None:
    """Pembanding Adaptive Thresholding menggunakan library (OpenCV atau scikit-image)."""
    img = np.asarray(image_uint8, dtype=np.uint8)
    mask = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else np.ones(img.shape, dtype=bool)

    if cv2 is not None:
        # Di OpenCV: dst = 255 jika src > mean - C -> untuk src > mean + offset, gunakan C = -offset
        out = cv2.adaptiveThreshold(
            img,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            window_size,
            -int(offset_c_uint8),
        )
        return mask & (out > 0) & (img >= min_uint8)

    if sk_filters is not None:
        local_thresh = sk_filters.threshold_local(
            img.astype(np.float32), block_size=window_size, method="mean", offset=-float(offset_c_uint8)
        )
        return mask & (img > local_thresh) & (img >= min_uint8)

    return None


# ---------------------------------------------------------------------------
# 4.5 Algoritma Core #3 (FROM SCRATCH): Operasi Morfologi Biner
# ---------------------------------------------------------------------------


def create_structuring_element(shape: str = "disk", radius: int = 1) -> np.ndarray:
    """Membuat Structuring Element (SE) biner dari definisi geometris.

    Pilihan bentuk:
      - `disk`:   dy^2 + dx^2 <= radius^2
      - `cross`:  |dy| + |dx| <= radius
      - `square`: max(|dy|, |dx|) <= radius
    """
    if radius < 1:
        raise ValueError(f"Radius structuring element harus >= 1, diterima: {radius}")

    coords = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    if shape == "disk":
        se = (yy * yy + xx * xx) <= (radius * radius)
    elif shape == "cross":
        se = (np.abs(yy) + np.abs(xx)) <= radius
    elif shape == "square":
        se = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    else:
        raise ValueError(f"Bentuk SE tidak dikenal: {shape}. Pilih: 'disk', 'cross', 'square'.")
    return se


def erode_scratch(binary_mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Erosi biner dari scratch berdasarkan definisi himpunan: A (-) B.

    Piksel (y, x) bernilai True jika dan hanya jika seluruh piksel tetangga
    pada offset (dy, dx) yang aktif di SE bernilai True.
    """
    mask = np.asarray(binary_mask, dtype=bool)
    kernel = np.asarray(se, dtype=bool)
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2

    padded = np.pad(mask, ((py, py), (px, px)), mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.ones((h, w), dtype=bool)

    ys, xs = np.nonzero(kernel)
    for dy, dx in zip(ys, xs):
        out &= padded[dy : dy + h, dx : dx + w]
    return out


def dilate_scratch(binary_mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Dilasi biner dari scratch berdasarkan definisi himpunan: A (+) B.

    Piksel (y, x) bernilai True jika minimal satu piksel tetangga pada offset
    (dy, dx) yang aktif di SE (terefleksi) bernilai True.
    """
    mask = np.asarray(binary_mask, dtype=bool)
    kernel = np.asarray(se, dtype=bool)[::-1, ::-1]  # refleksi B^hat
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2

    padded = np.pad(mask, ((py, py), (px, px)), mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.zeros((h, w), dtype=bool)

    ys, xs = np.nonzero(kernel)
    for dy, dx in zip(ys, xs):
        out |= padded[dy : dy + h, dx : dx + w]
    return out


def opening_scratch(binary_mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Morphological Opening dari scratch: (A (-) B) (+) B.

    Menghapus noise titik terisolasi (salt noise) dan jembatan tipis tanpa
    mengubah ukuran objek besar secara drastis.
    """
    return dilate_scratch(erode_scratch(binary_mask, se), se)


def closing_scratch(binary_mask: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Morphological Closing dari scratch: (A (+) B) (-) B.

    Menutup lubang kecil (pepper noise) dan celah sempit di dalam patch objek.
    """
    return erode_scratch(dilate_scratch(binary_mask, se), se)


def morphological_cleanup_scratch(
    binary_mask: np.ndarray,
    open_radius: int = 1,
    close_radius: int = 2,
    se_shape: str = "disk",
) -> np.ndarray:
    """Pembersihan morfologi standar (Opening diikuti Closing) dari scratch."""
    cleaned = np.asarray(binary_mask, dtype=bool)
    if open_radius > 0:
        se_open = create_structuring_element(se_shape, open_radius)
        cleaned = opening_scratch(cleaned, se_open)
    if close_radius > 0:
        se_close = create_structuring_element(se_shape, close_radius)
        cleaned = closing_scratch(cleaned, se_close)
    return cleaned


def morphological_cleanup_library(
    binary_mask: np.ndarray,
    open_radius: int = 1,
    close_radius: int = 2,
    se_shape: str = "disk",
) -> np.ndarray | None:
    """Pembanding pembersihan morfologi menggunakan library (OpenCV / scikit-image)."""
    mask = np.asarray(binary_mask, dtype=bool)

    if cv2 is not None:
        out = mask.astype(np.uint8) * 255
        if open_radius > 0:
            se_open = create_structuring_element(se_shape, open_radius).astype(np.uint8)
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, se_open)
        if close_radius > 0:
            se_close = create_structuring_element(se_shape, close_radius).astype(np.uint8)
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, se_close)
        return out > 0

    if sk_morphology is not None:
        out = mask.copy()
        if open_radius > 0:
            se_open = create_structuring_element(se_shape, open_radius)
            out = sk_morphology.binary_opening(out, footprint=se_open)
        if close_radius > 0:
            se_close = create_structuring_element(se_shape, close_radius)
            out = sk_morphology.binary_closing(out, footprint=se_close)
        return out

    return None


# ---------------------------------------------------------------------------
# 4.6 Algoritma Core #4 (FROM SCRATCH): Connected Component Labeling (Two-Pass RLE)
# ---------------------------------------------------------------------------


def connected_components_scratch(
    binary_mask: np.ndarray,
    connectivity: int = 8,
) -> tuple[np.ndarray, int]:
    """Connected Component Labeling (CCL) dari scratch menggunakan Run-Length Two-Pass + Union-Find.

    Algoritma:
      - Pass 1: Ekstraksi segmen (run) horizontal piksel True di setiap baris, lalu
        cek tumpang tindih dengan run pada baris sebelumnya (selisih kolom <= 1
        untuk 8-connectivity, atau tumpang tindih langsung untuk 4-connectivity)
        menggunakan struktur data Union-Find (Disjoint Set Union + path compression).
      - Pass 2: Normalisasi akar label menjadi 1..K dan tulis ke matriks label (H, W).

    Keunggulan: 100% eksak dari definisi graf konektivitas, jauh lebih cepat daripada
    loop piksel-per-piksel pada citra satelit beresolusi 2032 x 2041 piksel.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity harus 4 atau 8, diterima: {connectivity}")

    mask = np.asarray(binary_mask, dtype=bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not np.any(mask):
        return labels, 0

    parent: list[int] = [0]

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if ra < rb:
            parent[rb] = ra
            return ra
        parent[ra] = rb
        return rb

    pad_extra = 1 if connectivity == 8 else 0
    row_runs: list[list[tuple[int, int, int]]] = []  # per baris: [(start, end, label), ...]

    prev_runs: list[tuple[int, int, int]] = []
    for r in range(h):
        row = mask[r]
        if not np.any(row):
            row_runs.append([])
            prev_runs = []
            continue

        # Temukan batas awal & akhir setiap run piksel True pada baris r
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1  # inklusif

        curr_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)

        for s, e in zip(starts.tolist(), ends.tolist()):
            # Maju ke run sebelumnya yang mungkin bersentuhan
            while p_idx < n_prev and prev_runs[p_idx][1] < s - pad_extra:
                p_idx += 1

            assigned_label = 0
            scan = p_idx
            while scan < n_prev and prev_runs[scan][0] <= e + pad_extra:
                prev_label = prev_runs[scan][2]
                if assigned_label == 0:
                    assigned_label = find(prev_label)
                else:
                    assigned_label = union(assigned_label, prev_label)
                scan += 1

            if assigned_label == 0:
                assigned_label = len(parent)
                parent.append(assigned_label)

            curr_runs.append((s, e, assigned_label))

        row_runs.append(curr_runs)
        prev_runs = curr_runs

    # Pass 2: Remapping akar ke indeks berurutan 1..K
    root_to_final: dict[int, int] = {}
    next_id = 1
    for r, runs in enumerate(row_runs):
        for s, e, lbl in runs:
            root = find(lbl)
            final_id = root_to_final.get(root)
            if final_id is None:
                final_id = next_id
                root_to_final[root] = final_id
                next_id += 1
            labels[r, s : e + 1] = final_id

    return labels, next_id - 1


def connected_components_library(
    binary_mask: np.ndarray,
    connectivity: int = 8,
) -> tuple[np.ndarray, int] | None:
    """Pembanding Connected Component Labeling menggunakan library (OpenCV / scikit-image)."""
    mask = np.asarray(binary_mask, dtype=bool)
    if cv2 is not None:
        n_labels, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
        return labels.astype(np.int32), int(n_labels - 1)
    if sk_measure is not None:
        conn = 2 if connectivity == 8 else 1
        labels, n_labels = sk_measure.label(mask, connectivity=conn, return_num=True)
        return labels.astype(np.int32), int(n_labels)
    return None


def filter_small_components(
    binary_mask: np.ndarray,
    min_pixels: int = 25,
    connectivity: int = 8,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Menghapus patch berukuran lebih kecil dari `min_pixels` menggunakan CCL scratch.

    Default `min_pixels=25` pada resolusi 10 m setara dengan 2.500 m2 (0,25 ha),
    sehingga titik noise kecil tersaring sementara blok pembukaan lahan tetap utuh.

    Mengembalikan:
        (filtered_mask, relabeled_array, num_components)
    """
    labels, n_raw = connected_components_scratch(binary_mask, connectivity=connectivity)
    if n_raw == 0:
        return np.zeros_like(binary_mask, dtype=bool), labels, 0

    counts = np.bincount(labels.ravel())
    keep_ids = np.flatnonzero(counts >= min_pixels)
    keep_ids = keep_ids[keep_ids > 0]  # kecualikan background (0)

    remap = np.zeros(n_raw + 1, dtype=np.int32)
    remap[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)

    relabeled = remap[labels]
    filtered_mask = relabeled > 0
    return filtered_mask, relabeled, int(len(keep_ids))


# ---------------------------------------------------------------------------
# 4.7 Evaluasi Perbandingan Metode (Otsu vs Adaptive & Scratch vs Library)
# ---------------------------------------------------------------------------


def compare_binary_masks(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    name_a: str,
    name_b: str,
    valid_mask: np.ndarray | None = None,
    pixel_area_m2: float = 100.0,
) -> MaskComparison:
    """Menghitung IoU, Dice/F1, pixel agreement, dan estimasi luas (ha) dua mask biner."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else np.ones(a.shape, dtype=bool)

    a_v = a & valid
    b_v = b & valid
    inter = int(np.sum(a_v & b_v))
    union = int(np.sum(a_v | b_v))
    px_a = int(np.sum(a_v))
    px_b = int(np.sum(b_v))
    n_valid = int(np.sum(valid))

    iou = float(inter / union) if union > 0 else 1.0
    dice = float(2 * inter / (px_a + px_b)) if (px_a + px_b) > 0 else 1.0
    agreement = float(np.sum((a_v == b_v) & valid) / n_valid * 100.0) if n_valid > 0 else 100.0

    ha_factor = pixel_area_m2 / 10_000.0
    return MaskComparison(
        name_a=name_a,
        name_b=name_b,
        pixels_a=px_a,
        pixels_b=px_b,
        area_a_ha=px_a * ha_factor,
        area_b_ha=px_b * ha_factor,
        intersection=inter,
        union=union,
        iou=iou,
        dice=dice,
        agreement_percent=agreement,
    )


# ---------------------------------------------------------------------------
# Orchestrator Tahap 4 End-to-End
# ---------------------------------------------------------------------------


def run_segmentation_pipeline(
    preprocessed: PreprocessedPair,
    use_normalized_after: bool = True,
    ndwi_water_threshold: float = 0.20,
    min_initial_ndvi: float = 0.30,
    adaptive_window: int = 51,
    adaptive_offset_c: float = 0.08,
    adaptive_min_score: float = 0.15,
    morph_open_radius: int = 1,
    morph_close_radius: int = 2,
    min_patch_pixels: int = 25,
    output_dir: Path | str | None = None,
) -> SegmentationResult:
    """Menjalankan seluruh Tahap 4 (Processing & Segmentation) dari output Tahap 3.

    Langkah:
      1. Hitung NDVI & NDWI untuk citra before dan after.
      2. Hitung peta change detection (Delta NDVI, Delta NDWI, water mask, loss score).
      3. Segmentasi dengan 2 metode utama dari scratch:
         - Otsu Thresholding (global)
         - Adaptive Mean Thresholding berbasis Integral Image (lokal)
      4. Pembersihan morfologi dari scratch (Opening + Closing) dan penyaringan
         patch kecil menggunakan Connected Component Labeling (Two-Pass Union-Find).
      5. Bandingkan Otsu vs Adaptive, serta validasi implementasi scratch terhadap
         library (OpenCV / scikit-image) bila tersedia.
      6. (Opsional) Simpan raster hasil ke `output_dir`.
    """
    b_before = preprocessed.bands_before
    b_after = preprocessed.bands_after_norm if use_normalized_after else preprocessed.bands_after_raw

    # 1. Komputasi NDVI & NDWI
    ndvi_before = compute_ndvi(b_before["B04"], b_before["B08"])
    ndvi_after = compute_ndvi(b_after["B04"], b_after["B08"])
    ndwi_before = compute_ndwi(b_before["B03"], b_before["B08"])
    ndwi_after = compute_ndwi(b_after["B03"], b_after["B08"])

    # 2. Change detection
    changes = compute_change_maps(
        ndvi_before=ndvi_before,
        ndvi_after=ndvi_after,
        ndwi_before=ndwi_before,
        ndwi_after=ndwi_after,
        valid_mask=preprocessed.common_valid_mask,
        scl_water_mask=preprocessed.water_mask,
        ndwi_water_threshold=ndwi_water_threshold,
        min_initial_ndvi=min_initial_ndvi,
    )
    analysis_mask = changes["analysis_mask"]
    loss_score = changes["loss_score"]
    loss_uint8 = quantize_score_uint8(loss_score, max_score=1.0, valid_mask=analysis_mask)

    # Estimasi luas piksel dari affine transform (default 100 m2 untuk 10m x 10m)
    transform = preprocessed.profile.get("transform")
    if transform is not None:
        pixel_area_m2 = float(abs(transform.a * transform.e))
    else:
        pixel_area_m2 = 100.0

    # 3. Thresholding: Otsu (scratch) vs Adaptive (scratch)
    #    ignore_zero=False agar kelas latar (piksel tanpa kehilangan vegetasi / loss=0)
    #    tetap ikut membentuk distribusi bimodal bersama kelas pembukaan lahan.
    otsu_res = otsu_threshold_scratch(
        loss_uint8, valid_mask=analysis_mask, max_score=1.0, ignore_zero=False
    )
    adaptive_res = adaptive_threshold_scratch(
        loss_score,
        valid_mask=analysis_mask,
        window_size=adaptive_window,
        offset_c=adaptive_offset_c,
        min_score=adaptive_min_score,
    )

    # 4. Pembersihan morfologi + filter komponen kecil (from scratch)
    otsu_morph = morphological_cleanup_scratch(
        otsu_res.mask, open_radius=morph_open_radius, close_radius=morph_close_radius
    )
    otsu_clean, otsu_labels, otsu_n = filter_small_components(
        otsu_morph, min_pixels=min_patch_pixels
    )

    adaptive_morph = morphological_cleanup_scratch(
        adaptive_res.mask, open_radius=morph_open_radius, close_radius=morph_close_radius
    )
    adaptive_clean, adaptive_labels, adaptive_n = filter_small_components(
        adaptive_morph, min_pixels=min_patch_pixels
    )

    # 5. Perbandingan Otsu vs Adaptive (raw & clean)
    comparisons: list[MaskComparison] = [
        compare_binary_masks(
            otsu_res.mask,
            adaptive_res.mask,
            "Otsu (raw)",
            "Adaptive (raw)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        ),
        compare_binary_masks(
            otsu_clean,
            adaptive_clean,
            "Otsu (clean)",
            "Adaptive (clean)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        ),
        compare_binary_masks(
            otsu_res.mask,
            otsu_clean,
            "Otsu (raw)",
            "Otsu (clean)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        ),
        compare_binary_masks(
            adaptive_res.mask,
            adaptive_clean,
            "Adaptive (raw)",
            "Adaptive (clean)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        ),
    ]

    # Validasi silang algoritma scratch vs library (bila library terpasang)
    library_checks: dict[str, Any] = {}
    otsu_lib = otsu_threshold_library(
        loss_uint8, valid_mask=analysis_mask, max_score=1.0, ignore_zero=False
    )
    if otsu_lib is not None:
        comp_otsu_lib = compare_binary_masks(
            otsu_res.mask,
            otsu_lib.mask,
            "Otsu (scratch)",
            f"Otsu ({otsu_lib.implementation})",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        )
        comparisons.append(comp_otsu_lib)
        library_checks["otsu"] = {
            "library": otsu_lib.implementation,
            "threshold_scratch": otsu_res.threshold_uint8,
            "threshold_library": otsu_lib.threshold_uint8,
            "iou": comp_otsu_lib.iou,
        }

    adaptive_lib = adaptive_threshold_library(
        loss_uint8,
        valid_mask=analysis_mask,
        window_size=adaptive_window,
        offset_c_uint8=int(round(adaptive_offset_c * 255)),
        min_uint8=int(round(adaptive_min_score * 255)),
    )
    if adaptive_lib is not None:
        comp_adapt_lib = compare_binary_masks(
            adaptive_res.mask,
            adaptive_lib,
            "Adaptive (scratch)",
            "Adaptive (library)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        )
        comparisons.append(comp_adapt_lib)
        library_checks["adaptive"] = {"iou": comp_adapt_lib.iou}

    morph_lib = morphological_cleanup_library(
        otsu_res.mask, open_radius=morph_open_radius, close_radius=morph_close_radius
    )
    if morph_lib is not None:
        comp_morph_lib = compare_binary_masks(
            otsu_morph,
            morph_lib,
            "Morphology (scratch)",
            "Morphology (library)",
            valid_mask=analysis_mask,
            pixel_area_m2=pixel_area_m2,
        )
        comparisons.append(comp_morph_lib)
        library_checks["morphology"] = {"iou": comp_morph_lib.iou}

    ccl_lib = connected_components_library(otsu_clean, connectivity=8)
    if ccl_lib is not None:
        _, n_lib = ccl_lib
        library_checks["ccl"] = {
            "n_patches_scratch": otsu_n,
            "n_patches_library": n_lib,
            "exact_count_match": otsu_n == n_lib,
        }

    # 6. Simpan hasil GeoTIFF bila output_dir diberikan dan profile tersedia
    if output_dir is not None and preprocessed.profile:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        prof = preprocessed.profile
        save_geotiff(out / "ndvi_before.tif", ndvi_before, prof)
        save_geotiff(out / "ndvi_after.tif", ndvi_after, prof)
        save_geotiff(out / "ndwi_before.tif", ndwi_before, prof)
        save_geotiff(out / "ndwi_after.tif", ndwi_after, prof)
        save_geotiff(out / "delta_ndvi.tif", changes["delta_ndvi"], prof)
        save_geotiff(out / "delta_ndwi.tif", changes["delta_ndwi"], prof)
        save_geotiff(out / "loss_score.tif", loss_score, prof)
        save_geotiff(
            out / "mask_otsu_raw.tif",
            otsu_res.mask.astype(np.uint8),
            prof,
            dtype="uint8",
            nodata=255,
        )
        save_geotiff(
            out / "mask_otsu_clean.tif",
            otsu_clean.astype(np.uint8),
            prof,
            dtype="uint8",
            nodata=255,
        )
        save_geotiff(
            out / "mask_adaptive_raw.tif",
            adaptive_res.mask.astype(np.uint8),
            prof,
            dtype="uint8",
            nodata=255,
        )
        save_geotiff(
            out / "mask_adaptive_clean.tif",
            adaptive_clean.astype(np.uint8),
            prof,
            dtype="uint8",
            nodata=255,
        )
        save_geotiff(
            out / "labels_otsu.tif",
            otsu_labels.astype(np.int32),
            prof,
            dtype="int32",
            nodata=0,
        )
        save_geotiff(
            out / "labels_adaptive.tif",
            adaptive_labels.astype(np.int32),
            prof,
            dtype="int32",
            nodata=0,
        )

    return SegmentationResult(
        ndvi_before=ndvi_before,
        ndvi_after=ndvi_after,
        ndwi_before=ndwi_before,
        ndwi_after=ndwi_after,
        delta_ndvi=changes["delta_ndvi"],
        delta_ndwi=changes["delta_ndwi"],
        loss_score=loss_score,
        loss_uint8=loss_uint8,
        analysis_mask=analysis_mask,
        otsu_scratch=otsu_res,
        adaptive_scratch=adaptive_res,
        otsu_clean=otsu_clean,
        adaptive_clean=adaptive_clean,
        otsu_labels=otsu_labels,
        adaptive_labels=adaptive_labels,
        otsu_n_patches=otsu_n,
        adaptive_n_patches=adaptive_n,
        pixel_area_m2=pixel_area_m2,
        comparisons=comparisons,
        library_checks=library_checks,
    )


if __name__ == "__main__":
    print("Modul Tahap 4 (src/segmentation.py) siap digunakan.")
    print("Fungsi utama: run_segmentation_pipeline(preprocessed_pair)")
