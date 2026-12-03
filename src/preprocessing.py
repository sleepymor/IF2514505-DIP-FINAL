"""Tahap 3: Preprocessing Citra Satelit (Merauke Food Estate — Wanam)

Modul ini mengimplementasikan seluruh tahapan preprocessing untuk pasangan citra
Sentinel-2 L2A (before & after) pada Area of Interest (AOI) Wanam, Merauke:
  1. Cropping AOI berdasarkan poligon GeoJSON (`data/ground_truth/aoi_wanam.geojson`)
  2. Alignment resolusi dan grid (CRS, dimensi, dan affine transform yang identik)
  3. Cloud masking berbasis Scene Classification Layer (SCL — mendukung format
     preview RGB Copernicus Browser maupun raster integer 1-band Sentinel-2 L2A)
  4. Contrast stretching (percentile clipping p2–p98 dan min-max linear, from scratch)
  5. Normalisasi temporal / radiometrik antar tanggal (PIF linear regression,
     z-score matching, dan robust median-IQR matching, from scratch)

Catatan kompatibilitas:
  - Dirancang mengikuti struktur data mentah Anggota 1 di
    `data/raw/Wanam01_YYYY-MM-DD/*.tiff` dengan pasangan utama rekomendasi EDA:
    `2024-10-21` (before) -> `2026-08-17` (after).
  - Algoritma contrast stretching dan normalisasi temporal diimplementasikan
    langsung dari definisi matematis menggunakan NumPy.

Ditulis oleh: Anggota 2 (Algoritma Pemrosesan Citra — Core DIP)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import rasterio
    from rasterio.mask import mask as rio_mask
    from rasterio.warp import Resampling, reproject, transform_geom
except ImportError:  # pragma: no cover - memungkinkan uji fungsi array tanpa rasterio
    rasterio = None  # type: ignore[assignment]
    rio_mask = None  # type: ignore[assignment]
    Resampling = None  # type: ignore[assignment]
    reproject = None  # type: ignore[assignment]
    transform_geom = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Konstanta SCL Sentinel-2 L2A (konsisten dengan EDA Anggota 1)
# ---------------------------------------------------------------------------

REQUIRED_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")

# Palet warna RGB 8-bit yang digunakan preview Scene_classification_map_.tiff
SCL_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),          # No data
    1: (255, 0, 0),        # Saturated / defective
    2: (47, 47, 47),       # Dark area / topographic shadow
    3: (128, 128, 128),    # Cloud shadow
    4: (0, 160, 0),        # Vegetation
    5: (255, 230, 90),     # Not vegetated (bare soil / cleared land)
    6: (0, 0, 255),        # Water
    7: (100, 50, 0),       # Unclassified
    8: (192, 192, 192),    # Cloud medium probability
    9: (255, 255, 255),    # Cloud high probability
    10: (100, 200, 255),   # Thin cirrus
    11: (255, 150, 255),   # Snow / ice
}

SCL_LABELS: dict[int, str] = {
    0: "No data",
    1: "Saturated / defective",
    2: "Dark area",
    3: "Cloud shadow",
    4: "Vegetation",
    5: "Not vegetated",
    6: "Water",
    7: "Unclassified",
    8: "Cloud medium",
    9: "Cloud high",
    10: "Thin cirrus",
    11: "Snow / ice",
}

CLOUD_CLASSES: tuple[int, ...] = (3, 8, 9, 10)
INVALID_CLASSES: tuple[int, ...] = (0, 1, 2)
WATER_CLASS: int = 6


# ---------------------------------------------------------------------------
# Struktur data hasil preprocessing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneFiles:
    """Lokasi file band mentah dan SCL untuk satu tanggal akuisisi."""

    scene_id: str
    date_str: str
    directory: Path
    bands: dict[str, Path]
    scl_path: Path | None = None


@dataclass
class NormalizationStats:
    """Ringkasan parameter dan kualitas normalisasi temporal untuk satu band."""

    band: str
    method: str
    gain: float
    offset: float
    pif_count: int
    rmse_before: float
    rmse_after: float
    corr_before: float
    corr_after: float


@dataclass
class PreprocessedPair:
    """Kumpulan array siap olah hasil Tahap 3 untuk pasangan before & after."""

    before_id: str
    after_id: str
    bands_before: dict[str, np.ndarray]
    bands_after_raw: dict[str, np.ndarray]
    bands_after_norm: dict[str, np.ndarray]
    scl_before: np.ndarray | None
    scl_after: np.ndarray | None
    valid_mask_before: np.ndarray
    valid_mask_after: np.ndarray
    common_valid_mask: np.ndarray
    water_mask: np.ndarray
    rgb_before_stretched: np.ndarray
    rgb_after_stretched: np.ndarray
    profile: dict[str, Any] = field(default_factory=dict)
    norm_stats: list[NormalizationStats] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utilitas penemuan scene & pembacaan GeoTIFF / AOI
# ---------------------------------------------------------------------------


def _require_rasterio() -> None:
    if rasterio is None:
        raise ImportError(
            "Library 'rasterio' belum terpasang. Pasang dengan: pip install rasterio"
        )


def discover_scene_files(scene_dir: Path | str) -> SceneFiles:
    """Memindai folder scene `Wanam01_YYYY-MM-DD` untuk menemukan band dan SCL."""
    directory = Path(scene_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Folder scene tidak ditemukan: {directory}")

    match = re.search(r"(\d{4}-\d{2}-\d{2})$", directory.name)
    date_str = match.group(1) if match else directory.name

    bands: dict[str, Path] = {}
    scl_path: Path | None = None

    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
            continue
        band_match = re.search(r"_(B\d{2})_\(Raw\)\.tiff?$", path.name, re.IGNORECASE)
        if band_match:
            bands[band_match.group(1).upper()] = path
            continue

        # Fallback nama sederhana seperti B04.tif atau S2_B04.tif
        simple_match = re.search(r"(?:^|_)(B0[2-8]|B8A|B1[12])\.tiff?$", path.name, re.IGNORECASE)
        if simple_match:
            bands[simple_match.group(1).upper()] = path
            continue

        lower_name = path.name.lower()
        if "scene_classification" in lower_name or re.search(r"(?:^|_)scl\.tiff?$", lower_name):
            scl_path = path

    return SceneFiles(
        scene_id=directory.name,
        date_str=date_str,
        directory=directory,
        bands=bands,
        scl_path=scl_path,
    )


def load_aoi_geometries(aoi_path: Path | str) -> tuple[list[dict[str, Any]], str]:
    """Membaca geometri poligon dari file GeoJSON AOI beserta CRS sumbernya."""
    path = Path(aoi_path)
    if not path.exists():
        raise FileNotFoundError(f"File AOI GeoJSON tidak ditemukan: {path}")

    geojson = json.loads(path.read_text(encoding="utf-8"))
    src_crs = "EPSG:4326"
    if isinstance(geojson, dict) and "crs" in geojson:
        crs_props = geojson["crs"].get("properties", {})
        if "name" in crs_props:
            src_crs = str(crs_props["name"])

    geometries: list[dict[str, Any]] = []
    if geojson.get("type") == "FeatureCollection":
        for feat in geojson.get("features", []):
            if feat.get("geometry"):
                geometries.append(feat["geometry"])
    elif geojson.get("type") == "Feature":
        if geojson.get("geometry"):
            geometries.append(geojson["geometry"])
    elif geojson.get("type") in ("Polygon", "MultiPolygon"):
        geometries.append(geojson)

    if not geometries:
        raise ValueError(f"Tidak ada geometri poligon valid pada {path}")
    return geometries, src_crs


# ---------------------------------------------------------------------------
# 3.1 Cropping AOI
# ---------------------------------------------------------------------------


def crop_raster_to_aoi(
    raster_path: Path | str,
    aoi_path: Path | str,
    nodata_value: float = np.nan,
    all_touched: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Memotong raster GeoTIFF sesuai poligon AOI GeoJSON.

    Poligon AOI otomatis direproyeksi dari CRS GeoJSON (default EPSG:4326)
    ke CRS raster target sebelum dilakukan pemotongan.

    Mengembalikan:
        (array_cropped, updated_profile)
        - Jika raster 1-band -> array shape (H, W)
        - Jika raster multi-band -> array shape (C, H, W)
    """
    _require_rasterio()
    geometries, src_crs = load_aoi_geometries(aoi_path)

    with rasterio.open(raster_path) as src:
        projected_geoms = [
            transform_geom(src_crs, src.crs, geom) for geom in geometries
        ]

        is_float = np.issubdtype(np.dtype(src.dtypes[0]), np.floating)
        fill_val: float | int = nodata_value if is_float else (src.nodata if src.nodata is not None else 0)

        out_image, out_transform = rio_mask(
            src,
            projected_geoms,
            crop=True,
            all_touched=all_touched,
            nodata=fill_val,
        )
        profile = src.profile.copy()
        profile.update(
            height=out_image.shape[1],
            width=out_image.shape[2],
            transform=out_transform,
            nodata=fill_val,
        )

    if out_image.shape[0] == 1:
        data = out_image[0].astype(np.float32) if is_float else out_image[0]
        if is_float and not np.isnan(fill_val):
            data = np.where(data == fill_val, np.nan, data)
        return data, profile

    return out_image, profile


# ---------------------------------------------------------------------------
# 3.2 Alignment Resolusi & Grid
# ---------------------------------------------------------------------------


def align_array_to_reference(
    source_array: np.ndarray,
    source_profile: Mapping[str, Any],
    reference_profile: Mapping[str, Any],
    resampling: str = "bilinear",
    dst_nodata: float | int | None = np.nan,
) -> np.ndarray:
    """Menyelaraskan array raster ke CRS, dimensi, dan transform grid referensi.

    Parameter:
        source_array: Array 2D (H, W) atau 3D (C, H, W).
        source_profile: Profile raster sumber (crs, transform).
        reference_profile: Profile raster referensi (crs, transform, height, width).
        resampling: 'bilinear' (untuk reflektansi kontinu) atau 'nearest' (untuk kelas SCL).
        dst_nodata: Nilai nodata pada output.
    """
    _require_rasterio()

    resampling_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    if resampling not in resampling_map:
        raise ValueError(f"Metode resampling tidak dikenal: {resampling}")

    dst_h = int(reference_profile["height"])
    dst_w = int(reference_profile["width"])
    same_grid = (
        source_profile.get("crs") == reference_profile.get("crs")
        and source_array.shape[-2] == dst_h
        and source_array.shape[-1] == dst_w
        and np.allclose(
            tuple(source_profile["transform"])[:6],
            tuple(reference_profile["transform"])[:6],
            atol=1e-6,
        )
    )
    if same_grid:
        return source_array.copy()

    is_2d = source_array.ndim == 2
    src_3d = source_array[np.newaxis, ...] if is_2d else source_array
    out_dtype = np.float32 if np.issubdtype(src_3d.dtype, np.floating) else src_3d.dtype
    dst_3d = np.empty((src_3d.shape[0], dst_h, dst_w), dtype=out_dtype)

    for idx in range(src_3d.shape[0]):
        reproject(
            source=src_3d[idx],
            destination=dst_3d[idx],
            src_transform=source_profile["transform"],
            src_crs=source_profile["crs"],
            src_nodata=source_profile.get("nodata"),
            dst_transform=reference_profile["transform"],
            dst_crs=reference_profile["crs"],
            dst_nodata=dst_nodata,
            resampling=resampling_map[resampling],
        )

    return dst_3d[0] if is_2d else dst_3d


# ---------------------------------------------------------------------------
# 3.3 Cloud Masking (SCL)
# ---------------------------------------------------------------------------


def decode_scl_rgb(
    rgb: np.ndarray,
    allow_nearest_fallback: bool = False,
    max_color_dist: float = 15.0,
) -> np.ndarray:
    """Men-decode preview RGB SCL (3, H, W) atau (H, W, 3) menjadi kelas integer (0..11).

    Jika `rgb` berada pada rentang [0, 1], otomatis dikonversi ke 8-bit [0, 255].
    Piksel yang warnanya tidak cocok dengan palet diberi kode -1 (kecuali
    `allow_nearest_fallback=True` yang mencocokkan warna terdekat dalam toleransi).
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Array SCL RGB harus 3D, diterima shape {arr.shape}")

    if arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr[:3], (1, 2, 0))
    elif arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Dimensi kanal RGB tidak valid: {arr.shape}")

    finite_vals = arr[np.isfinite(arr)]
    if finite_vals.size > 0 and float(finite_vals.max()) <= 1.5:
        arr = arr * 255.0

    rgb8 = np.rint(np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 255.0)).astype(np.uint8)
    classes = np.full(rgb8.shape[:2], -1, dtype=np.int16)

    for class_id, color in SCL_PALETTE.items():
        match = (
            (rgb8[:, :, 0] == color[0])
            & (rgb8[:, :, 1] == color[1])
            & (rgb8[:, :, 2] == color[2])
        )
        classes[match] = class_id

    if allow_nearest_fallback and np.any(classes < 0):
        unmatched = classes < 0
        palette_ids = np.array(list(SCL_PALETTE.keys()), dtype=np.int16)
        palette_rgb = np.array(list(SCL_PALETTE.values()), dtype=np.float32)
        pixels = rgb8[unmatched].astype(np.float32)
        # Jarak Euclidean terhadap setiap warna palet
        dists = np.linalg.norm(pixels[:, None, :] - palette_rgb[None, :, :], axis=2)
        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(len(pixels)), nearest_idx]
        assigned = np.where(nearest_dist <= max_color_dist, palette_ids[nearest_idx], -1)
        classes[unmatched] = assigned

    return classes


def build_scl_masks(
    scl_classes: np.ndarray,
    cloud_classes: Sequence[int] = CLOUD_CLASSES,
    invalid_classes: Sequence[int] = INVALID_CLASSES,
) -> dict[str, np.ndarray]:
    """Membangun mask boolean dari array kelas SCL integer (H, W).

    Mengembalikan dictionary berisi:
      - `valid_mask`: True untuk piksel jernih & valid (bukan awan/bayangan/invalid)
      - `cloud_mask`: True untuk awan, bayangan awan, dan thin cirrus
      - `invalid_mask`: True untuk no-data, saturated, dark area, atau tidak dikenal
      - `water_mask`: True untuk kelas air (SCL == 6)
    """
    scl = np.asarray(scl_classes, dtype=np.int16)
    cloud_mask = np.isin(scl, cloud_classes)
    invalid_mask = np.isin(scl, invalid_classes) | (scl < 0)
    water_mask = scl == WATER_CLASS
    valid_mask = (~cloud_mask) & (~invalid_mask)
    return {
        "valid_mask": valid_mask,
        "cloud_mask": cloud_mask,
        "invalid_mask": invalid_mask,
        "water_mask": water_mask,
    }


def apply_cloud_mask(
    band: np.ndarray,
    valid_mask: np.ndarray,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Menerapkan mask valid pada band reflektansi (piksel tidak valid -> NaN)."""
    out = np.asarray(band, dtype=np.float32).copy()
    out[~valid_mask] = fill_value
    return out


# ---------------------------------------------------------------------------
# 3.4 Contrast Stretching (From Scratch)
# ---------------------------------------------------------------------------


def contrast_stretch_percentile(
    image: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Linear percentile contrast stretching dari scratch ke rentang [0, 1].

    Rumus per kanal:
        I_out = clip((I - P_low) / (P_high - P_low), 0, 1)

    Mendukung array 2D (H, W) maupun 3D (H, W, C). Nilai NaN atau di luar
    `valid_mask` diabaikan saat menghitung persentil dan dipetakan ke 0 pada output.
    """
    if not (0.0 <= p_low < p_high <= 100.0):
        raise ValueError(f"Persentil tidak valid: p_low={p_low}, p_high={p_high}")

    arr = np.asarray(image, dtype=np.float32)

    def _stretch_2d(channel: np.ndarray) -> np.ndarray:
        finite = np.isfinite(channel)
        mask = finite & valid_mask if valid_mask is not None else finite
        vals = channel[mask]
        if vals.size == 0:
            return np.zeros_like(channel, dtype=np.float32)
        low = float(np.percentile(vals, p_low))
        high = float(np.percentile(vals, p_high))
        if high <= low + 1e-12:
            return np.zeros_like(channel, dtype=np.float32)
        stretched = (channel - low) / (high - low)
        stretched = np.clip(stretched, 0.0, 1.0)
        stretched[~finite] = 0.0
        return stretched.astype(np.float32)

    if arr.ndim == 2:
        return _stretch_2d(arr)
    if arr.ndim == 3:
        channels = [_stretch_2d(arr[:, :, c]) for c in range(arr.shape[2])]
        return np.stack(channels, axis=-1)
    raise ValueError(f"Dimensi array tidak didukung untuk contrast stretching: {arr.ndim}")


def contrast_stretch_minmax(
    image: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Min-max linear contrast stretching ke rentang [0, 1] (kasus khusus p0–p100)."""
    return contrast_stretch_percentile(image, p_low=0.0, p_high=100.0, valid_mask=valid_mask)


def make_rgb_composite(
    red: np.ndarray,
    green: np.ndarray,
    blue: np.ndarray,
    p_low: float = 2.0,
    p_high: float = 98.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Menyusun komposit True Color RGB (H, W, 3) dengan percentile contrast stretching."""
    rgb = np.stack([red, green, blue], axis=-1).astype(np.float32)
    return contrast_stretch_percentile(rgb, p_low=p_low, p_high=p_high, valid_mask=valid_mask)


# ---------------------------------------------------------------------------
# 3.5 Normalisasi Temporal / Radiometrik (From Scratch)
# ---------------------------------------------------------------------------


def select_pif_mask(
    before_band: np.ndarray,
    after_band: np.ndarray,
    valid_mask: np.ndarray,
    diff_quantile: float = 0.50,
    min_pif_pixels: int = 100,
) -> np.ndarray:
    """Memilih piksel Pseudo-Invariant Features (PIF) secara otomatis.

    Piksel PIF adalah piksel yang diasumsikan relatif stabil secara radiometrik
    di antara dua tanggal akuisisi. Caranya:
      1. Hitung selisih terpusat |(after - median_after) - (before - median_before)|
         pada piksel valid.
      2. Pilih piksel dengan deviasi <= kuantil `diff_quantile` (default 50%
         paling stabil) sehingga area yang mengalami pembukaan lahan (outlier
         perubahan besar) tidak memengaruhi estimasi regresi.
    """
    valid = valid_mask & np.isfinite(before_band) & np.isfinite(after_band)
    if int(valid.sum()) < min_pif_pixels:
        return valid

    b_vals = before_band[valid]
    a_vals = after_band[valid]
    med_b = float(np.median(b_vals))
    med_a = float(np.median(a_vals))

    # Deviasi absolut relatif terhadap pergeseran median global
    residual = np.abs((after_band - med_a) - (before_band - med_b))
    threshold = float(np.quantile(residual[valid], diff_quantile))

    pif_mask = valid & (residual <= threshold)
    if int(pif_mask.sum()) < min_pif_pixels:
        return valid
    return pif_mask


def _safe_corr_rmse(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Menghitung RMSE dan koefisien korelasi Pearson secara aman."""
    if x.size < 2:
        return float("nan"), float("nan")
    diff = y - x
    rmse = float(np.sqrt(np.mean(diff * diff)))
    std_x = float(np.std(x))
    std_y = float(np.std(y))
    if std_x < 1e-12 or std_y < 1e-12:
        return rmse, 0.0
    corr = float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / (std_x * std_y))
    return rmse, corr


def normalize_temporal_band(
    before_band: np.ndarray,
    after_band: np.ndarray,
    valid_mask: np.ndarray,
    method: str = "pif_linear",
    band_name: str = "Band",
    pif_mask: np.ndarray | None = None,
    clip_range: tuple[float, float] | None = (0.0, 1.5),
) -> tuple[np.ndarray, NormalizationStats]:
    """Menormalisasi skala radiometrik band `after` agar setara dengan `before`.

    Metode yang didukung (semua dihitung dari scratch):
      - `pif_linear` (direkomendasikan): Regresi linear OLS (y_ref = gain * x_after + offset)
        yang diestimasi hanya pada piksel Pseudo-Invariant Features (PIF).
      - `zscore`: Penyelarasan mean & standar deviasi (gain = std_b / std_a).
      - `robust`: Penyelarasan median & IQR (tahan terhadap outlier awan/perubahan).

    Mengembalikan:
        (normalized_after, NormalizationStats)
    """
    b = np.asarray(before_band, dtype=np.float32)
    a = np.asarray(after_band, dtype=np.float32)
    valid = valid_mask & np.isfinite(b) & np.isfinite(a)

    if int(valid.sum()) < 10:
        stats = NormalizationStats(
            band=band_name,
            method=method,
            gain=1.0,
            offset=0.0,
            pif_count=int(valid.sum()),
            rmse_before=float("nan"),
            rmse_after=float("nan"),
            corr_before=float("nan"),
            corr_after=float("nan"),
        )
        return a.copy(), stats

    if pif_mask is None:
        fit_mask = select_pif_mask(b, a, valid) if method == "pif_linear" else valid
    else:
        fit_mask = valid & pif_mask
        if int(fit_mask.sum()) < 10:
            fit_mask = valid

    ref_vals = b[fit_mask].astype(np.float64)
    tgt_vals = a[fit_mask].astype(np.float64)

    if method == "pif_linear":
        # Regresi Linear Ordinary Least Squares (OLS): ref = gain * tgt + offset
        mean_x = float(np.mean(tgt_vals))
        mean_y = float(np.mean(ref_vals))
        var_x = float(np.mean((tgt_vals - mean_x) ** 2))
        cov_xy = float(np.mean((tgt_vals - mean_x) * (ref_vals - mean_y)))
        if var_x > 1e-12:
            gain = cov_xy / var_x
            # Jaga agar gain tetap positif dan wajar secara fisika
            gain = float(np.clip(gain, 0.2, 5.0))
        else:
            gain = 1.0
        offset = mean_y - gain * mean_x

    elif method == "zscore":
        mean_x = float(np.mean(tgt_vals))
        mean_y = float(np.mean(ref_vals))
        std_x = float(np.std(tgt_vals))
        std_y = float(np.std(ref_vals))
        gain = float(std_y / std_x) if std_x > 1e-12 else 1.0
        offset = mean_y - gain * mean_x

    elif method == "robust":
        med_x = float(np.median(tgt_vals))
        med_y = float(np.median(ref_vals))
        iqr_x = float(np.percentile(tgt_vals, 75) - np.percentile(tgt_vals, 25))
        iqr_y = float(np.percentile(ref_vals, 75) - np.percentile(ref_vals, 25))
        gain = float(iqr_y / iqr_x) if iqr_x > 1e-12 else 1.0
        offset = med_y - gain * med_x

    else:
        raise ValueError(
            f"Metode normalisasi tidak dikenal: {method}. "
            "Pilih salah satu: 'pif_linear', 'zscore', 'robust'."
        )

    normalized = (a.astype(np.float64) * gain + offset).astype(np.float32)
    if clip_range is not None:
        normalized = np.clip(normalized, clip_range[0], clip_range[1])
    normalized[~np.isfinite(a)] = np.nan

    rmse_before, corr_before = _safe_corr_rmse(ref_vals, tgt_vals)
    norm_fit_vals = normalized[fit_mask].astype(np.float64)
    rmse_after, corr_after = _safe_corr_rmse(ref_vals, norm_fit_vals)

    stats = NormalizationStats(
        band=band_name,
        method=method,
        gain=float(gain),
        offset=float(offset),
        pif_count=int(fit_mask.sum()),
        rmse_before=rmse_before,
        rmse_after=rmse_after,
        corr_before=corr_before,
        corr_after=corr_after,
    )
    return normalized, stats


# ---------------------------------------------------------------------------
# Utilitas penulisan GeoTIFF hasil preprocessing
# ---------------------------------------------------------------------------


def save_geotiff(
    path: Path | str,
    array: np.ndarray,
    reference_profile: Mapping[str, Any],
    dtype: str = "float32",
    nodata: float | int | None = np.nan,
) -> Path:
    """Menyimpan array 2D (H, W) atau 3D (C, H, W) sebagai GeoTIFF terkompresi."""
    _require_rasterio()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(array)
    if arr.ndim == 2:
        count = 1
        height, width = arr.shape
        write_arr = arr[np.newaxis, ...].astype(dtype)
    elif arr.ndim == 3:
        count, height, width = arr.shape
        write_arr = arr.astype(dtype)
    else:
        raise ValueError(f"Array harus 2D atau 3D, diterima shape {arr.shape}")

    profile = dict(reference_profile)
    profile.update(
        driver="GTiff",
        count=count,
        height=height,
        width=width,
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
    )

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(write_arr)
    return out_path


# ---------------------------------------------------------------------------
# Orchestrator Tahap 3 End-to-End
# ---------------------------------------------------------------------------


def _read_and_decode_scl(
    scl_path: Path,
    aoi_path: Path | str | None,
    reference_profile: Mapping[str, Any],
) -> np.ndarray:
    """Membaca, memotong ke AOI, menyelaraskan grid, dan men-decode SCL."""
    _require_rasterio()
    if aoi_path is not None:
        scl_raw, scl_prof = crop_raster_to_aoi(scl_path, aoi_path)
    else:
        with rasterio.open(scl_path) as src:
            scl_raw = src.read() if src.count > 1 else src.read(1)
            scl_prof = src.profile.copy()

    if scl_raw.ndim == 3 and scl_raw.shape[0] >= 3:
        scl_classes = decode_scl_rgb(scl_raw[:3], allow_nearest_fallback=True)
    else:
        scl_2d = scl_raw[0] if scl_raw.ndim == 3 else scl_raw
        scl_classes = np.rint(np.nan_to_num(scl_2d, nan=0.0)).astype(np.int16)

    scl_prof_single = dict(scl_prof)
    scl_prof_single.update(count=1, dtype="int16", nodata=-1)
    aligned = align_array_to_reference(
        scl_classes,
        scl_prof_single,
        reference_profile,
        resampling="nearest",
        dst_nodata=-1,
    )
    return aligned.astype(np.int16)


def run_preprocessing_pipeline(
    before_scene_dir: Path | str,
    after_scene_dir: Path | str,
    aoi_path: Path | str | None = None,
    bands: Sequence[str] = REQUIRED_BANDS,
    norm_method: str = "pif_linear",
    output_dir: Path | str | None = None,
) -> PreprocessedPair:
    """Menjalankan seluruh Tahap 3 Preprocessing untuk pasangan scene before & after.

    Langkah:
      1. Temukan file band (B02, B03, B04, B08) dan SCL pada folder before & after.
      2. Crop seluruh raster ke poligon AOI (jika `aoi_path` diberikan).
      3. Align seluruh band & SCL ke grid referensi (`before/B04`).
      4. Cloud masking berbasis SCL untuk masing-masing tanggal & common valid mask.
      5. Normalisasi temporal band `after` terhadap `before` pada piksel PIF.
      6. Contrast stretching (p2–p98) untuk komposit True Color RGB before & after.
      7. (Opsional) Simpan seluruh hasil GeoTIFF ke `output_dir`.
    """
    _require_rasterio()
    before_scene = discover_scene_files(before_scene_dir)
    after_scene = discover_scene_files(after_scene_dir)

    missing_b = [b for b in bands if b not in before_scene.bands]
    missing_a = [b for b in bands if b not in after_scene.bands]
    if missing_b:
        raise FileNotFoundError(f"Band hilang pada scene before ({before_scene.scene_id}): {missing_b}")
    if missing_a:
        raise FileNotFoundError(f"Band hilang pada scene after ({after_scene.scene_id}): {missing_a}")

    # Tentukan grid referensi dari band B04 (atau band pertama) milik scene before
    ref_band_name = "B04" if "B04" in bands else bands[0]
    if aoi_path is not None:
        ref_arr, ref_profile = crop_raster_to_aoi(before_scene.bands[ref_band_name], aoi_path)
    else:
        with rasterio.open(before_scene.bands[ref_band_name]) as src:
            ref_arr = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            ref_profile = src.profile.copy()

    bands_before: dict[str, np.ndarray] = {}
    bands_after_raw: dict[str, np.ndarray] = {}

    for band in bands:
        if band == ref_band_name:
            bands_before[band] = ref_arr.astype(np.float32)
        else:
            if aoi_path is not None:
                arr_b, prof_b = crop_raster_to_aoi(before_scene.bands[band], aoi_path)
            else:
                with rasterio.open(before_scene.bands[band]) as src:
                    arr_b = src.read(1, masked=True).astype(np.float32).filled(np.nan)
                    prof_b = src.profile.copy()
            bands_before[band] = align_array_to_reference(
                arr_b.astype(np.float32), prof_b, ref_profile, resampling="bilinear"
            )

        if aoi_path is not None:
            arr_a, prof_a = crop_raster_to_aoi(after_scene.bands[band], aoi_path)
        else:
            with rasterio.open(after_scene.bands[band]) as src:
                arr_a = src.read(1, masked=True).astype(np.float32).filled(np.nan)
                prof_a = src.profile.copy()
        bands_after_raw[band] = align_array_to_reference(
            arr_a.astype(np.float32), prof_a, ref_profile, resampling="bilinear"
        )

    # Cloud masking berbasis SCL
    shape = (int(ref_profile["height"]), int(ref_profile["width"]))
    scl_before = (
        _read_and_decode_scl(before_scene.scl_path, aoi_path, ref_profile)
        if before_scene.scl_path is not None
        else None
    )
    scl_after = (
        _read_and_decode_scl(after_scene.scl_path, aoi_path, ref_profile)
        if after_scene.scl_path is not None
        else None
    )

    finite_before = np.ones(shape, dtype=bool)
    finite_after = np.ones(shape, dtype=bool)
    for band in bands:
        finite_before &= np.isfinite(bands_before[band])
        finite_after &= np.isfinite(bands_after_raw[band])

    if scl_before is not None:
        masks_b = build_scl_masks(scl_before)
        valid_before = masks_b["valid_mask"] & finite_before
        water_b = masks_b["water_mask"]
    else:
        valid_before = finite_before
        water_b = np.zeros(shape, dtype=bool)

    if scl_after is not None:
        masks_a = build_scl_masks(scl_after)
        valid_after = masks_a["valid_mask"] & finite_after
        water_a = masks_a["water_mask"]
    else:
        valid_after = finite_after
        water_a = np.zeros(shape, dtype=bool)

    common_valid_mask = valid_before & valid_after
    water_mask = water_b | water_a

    # Terapkan cloud mask ke semua band
    masked_before = {
        b: apply_cloud_mask(arr, valid_before) for b, arr in bands_before.items()
    }
    masked_after_raw = {
        b: apply_cloud_mask(arr, valid_after) for b, arr in bands_after_raw.items()
    }

    # Normalisasi temporal per band
    bands_after_norm: dict[str, np.ndarray] = {}
    norm_stats: list[NormalizationStats] = []
    for band in bands:
        norm_arr, stat = normalize_temporal_band(
            masked_before[band],
            masked_after_raw[band],
            common_valid_mask,
            method=norm_method,
            band_name=band,
        )
        bands_after_norm[band] = apply_cloud_mask(norm_arr, valid_after)
        norm_stats.append(stat)

    # Contrast stretching RGB untuk visualisasi (jika B04, B03, B02 tersedia)
    if all(b in masked_before for b in ("B04", "B03", "B02")):
        rgb_before = make_rgb_composite(
            masked_before["B04"],
            masked_before["B03"],
            masked_before["B02"],
            valid_mask=common_valid_mask,
        )
        rgb_after = make_rgb_composite(
            bands_after_norm["B04"],
            bands_after_norm["B03"],
            bands_after_norm["B02"],
            valid_mask=common_valid_mask,
        )
    else:
        rgb_before = np.zeros((*shape, 3), dtype=np.float32)
        rgb_after = np.zeros((*shape, 3), dtype=np.float32)

    result = PreprocessedPair(
        before_id=before_scene.scene_id,
        after_id=after_scene.scene_id,
        bands_before=masked_before,
        bands_after_raw=masked_after_raw,
        bands_after_norm=bands_after_norm,
        scl_before=scl_before,
        scl_after=scl_after,
        valid_mask_before=valid_before,
        valid_mask_after=valid_after,
        common_valid_mask=common_valid_mask,
        water_mask=water_mask,
        rgb_before_stretched=rgb_before,
        rgb_after_stretched=rgb_after,
        profile=ref_profile,
        norm_stats=norm_stats,
    )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for band in bands:
            save_geotiff(out / f"before_{band}.tif", masked_before[band], ref_profile)
            save_geotiff(out / f"after_{band}_norm.tif", bands_after_norm[band], ref_profile)
        save_geotiff(
            out / "common_valid_mask.tif",
            common_valid_mask.astype(np.uint8),
            ref_profile,
            dtype="uint8",
            nodata=255,
        )
        save_geotiff(
            out / "water_mask.tif",
            water_mask.astype(np.uint8),
            ref_profile,
            dtype="uint8",
            nodata=255,
        )

    return result


if __name__ == "__main__":
    print("Modul Tahap 3 (src/preprocessing.py) siap digunakan.")
    print("Fungsi utama: run_preprocessing_pipeline(before_scene_dir, after_scene_dir, aoi_path)")
