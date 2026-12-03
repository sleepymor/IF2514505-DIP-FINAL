"""Tahap 5: Feature Extraction (Merauke Food Estate — Wanam)

Modul ini mengimplementasikan seluruh tahapan ekstraksi fitur per objek (patch
pembukaan lahan) hasil segmentasi Tahap 4, mencakup tiga kelompok fitur utama:
  1. Fitur Bentuk (Shape Features — FROM SCRATCH):
     - Luas (piksel, m2, hektare)
     - Keliling batas kontur (piksel, m, km) berbasis bobot langkah 8-arah
     - Kompaktitas / Polsby-Popper Isoperimetric Quotient: C = 4 * pi * A / P^2
     - Rectangularity (rasio persegi terhadap axis-aligned & oriented bounding box)
     - Solidity (rasio luas terhadap convex hull — Andrew's Monotone Chain)
     - Eksentrisitas, panjang sumbu mayor & minor (m), rasio aspek, dan orientasi
       dari momen pusat orde-2 (elips inersia ekuivalen)
     - Klasifikasi keteraturan bentuk petak dan distribusi ukuran (ha)
  2. Fitur Spektral (Spectral Features):
     - Statistik NDVI (before, after, delta), NDWI (before, after, delta),
       skor kehilangan vegetasi (loss_score), serta rata-rata reflektansi kanal
       B02, B03, B04, dan B08.
  3. Fitur Tekstur (Texture Features — FROM SCRATCH + Validasi Library):
     - GLCM (Gray-Level Co-occurrence Matrix, Haralick 1973): Contrast,
       Dissimilarity, Homogeneity, Energy, ASM, Correlation, dan Entropy
       untuk jarak d=1 dan 4 arah (0, 45, 90, 135 derajat), dilengkapi uji
       sensitivitas jumlah tingkat keabuan (Ng = 8, 16, 32).
     - LBP (Local Binary Pattern, Ojala et al. 1996, P=8, R=1): rata-rata,
       standar deviasi, entropi distribusi kode, dan rasio pola uniform.
  4. Analisis Daya Pembeda Fitur (Feature Selection / Separability):
     - Perbandingan fitur spektral & tekstur antara area lahan terbuka
       (cleared land) dan vegetasi tetap (intact vegetation) menggunakan
       Fisher Discriminant Ratio dan Cohen's d.

Catatan kompatibilitas:
  - Menerima langsung `PreprocessedPair` (Tahap 3) dan `SegmentationResult`
    (Tahap 4) tanpa mengubah modul milik Anggota 1 maupun Anggota 2.
  - Seluruh algoritma inti (GLCM, LBP, momen bentuk, convex hull, keliling)
    ditulis FROM SCRATCH menggunakan NumPy dan dibandingkan terhadap
    scikit-image / OpenCV apabila tersedia.

Ditulis oleh: Anggota 3 (Ekstraksi Fitur, Representasi & Dokumentasi)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from skimage.feature import graycomatrix as sk_graycomatrix
    from skimage.feature import graycoprops as sk_graycoprops
    from skimage.feature import local_binary_pattern as sk_lbp
except ImportError:  # pragma: no cover - fallback bila scikit-image belum terpasang
    sk_graycomatrix = None  # type: ignore[assignment]
    sk_graycoprops = None  # type: ignore[assignment]
    sk_lbp = None  # type: ignore[assignment]

try:
    from skimage.measure import regionprops as sk_regionprops
except ImportError:  # pragma: no cover
    sk_regionprops = None  # type: ignore[assignment]

try:
    from rasterio.warp import transform as rio_transform_coords
except ImportError:  # pragma: no cover
    rio_transform_coords = None  # type: ignore[assignment]

from src.preprocessing import PreprocessedPair
from src.segmentation import SegmentationResult


# ---------------------------------------------------------------------------
# Konstanta & Struktur Data Tahap 5
# ---------------------------------------------------------------------------

# Daftar sudut baku GLCM dalam derajat beserta offset (dr, dc)
GLCM_ANGLE_OFFSETS: dict[int, tuple[int, int]] = {
    0: (0, 1),      # Horizontal (Timur)
    45: (-1, 1),    # Diagonal (Timur Laut)
    90: (-1, 0),    # Vertikal (Utara)
    135: (-1, -1),  # Diagonal (Barat Laut)
}

# Urutan 8 tetangga searah jarum jam untuk LBP (mulai dari kiri-atas)
LBP_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, 1), (1, 1), (1, 0),
    (1, -1), (0, -1),
)

# Kategori distribusi ukuran patch dalam hektare
SIZE_CLASS_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 1.0, "< 1 ha"),
    (1.0, 5.0, "1–5 ha"),
    (5.0, 20.0, "5–20 ha"),
    (20.0, 100.0, "20–100 ha"),
    (100.0, float("inf"), ">= 100 ha"),
)


@dataclass
class GLCMFeatures:
    """Fitur tekstur Haralick yang diturunkan dari Gray-Level Co-occurrence Matrix."""

    contrast: float
    dissimilarity: float
    homogeneity: float
    energy: float
    asm: float
    correlation: float
    entropy: float


@dataclass
class LBPFeatures:
    """Fitur tekstur ringkasan dari Local Binary Pattern (P=8, R=1)."""

    lbp_mean: float
    lbp_std: float
    lbp_entropy: float
    lbp_uniform_ratio: float


@dataclass
class PatchFeatureRecord:
    """Rekaman lengkap fitur bentuk, spektral, dan tekstur untuk satu patch."""

    patch_id: int
    # Fitur bentuk dalam satuan piksel & satuan fisik (m2, ha, m, km)
    area_px: int
    area_m2: float
    area_ha: float
    perimeter_px: float
    perimeter_m: float
    perimeter_km: float
    compactness: float
    rectangularity: float
    obb_rectangularity: float
    solidity: float
    eccentricity: float
    major_axis_m: float
    minor_axis_m: float
    aspect_ratio: float
    orientation_deg: float
    regularity_class: str
    size_class: str
    # Lokasi spasial & bounding box
    centroid_row: float
    centroid_col: float
    centroid_x: float | None
    centroid_y: float | None
    centroid_lon: float | None
    centroid_lat: float | None
    bbox_r0: int
    bbox_c0: int
    bbox_r1: int
    bbox_c1: int
    # Fitur spektral (indeks vegetasi, air, perubahan, & kanal reflektansi)
    ndvi_before_mean: float
    ndvi_before_std: float
    ndvi_after_mean: float
    ndvi_after_std: float
    delta_ndvi_mean: float
    delta_ndvi_std: float
    ndwi_before_mean: float
    ndwi_after_mean: float
    delta_ndwi_mean: float
    loss_score_mean: float
    loss_score_max: float
    b02_after_mean: float
    b03_after_mean: float
    b04_after_mean: float
    b08_after_mean: float
    # Fitur tekstur GLCM (from scratch)
    glcm_contrast: float
    glcm_dissimilarity: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_asm: float
    glcm_correlation: float
    glcm_entropy: float
    # Fitur tekstur LBP (from scratch)
    lbp_mean: float
    lbp_std: float
    lbp_entropy: float
    lbp_uniform_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Mengonversi rekaman fitur patch ke dictionary datar siap-CSV."""
        return asdict(self)


@dataclass
class FeatureExtractionResult:
    """Kumpulan lengkap output Tahap 5 (Feature Extraction)."""

    method_name: str
    pixel_size_m: float
    pixel_area_m2: float
    n_patches: int
    records: list[PatchFeatureRecord]
    glcm_levels: int
    glcm_distances: tuple[int, ...]
    glcm_angles_deg: tuple[int, ...]
    texture_source_name: str
    texture_image: np.ndarray
    lbp_map: np.ndarray
    library_checks: dict[str, Any] = field(default_factory=dict)
    sensitivity_glcm: list[dict[str, Any]] = field(default_factory=list)
    class_separability: list[dict[str, Any]] = field(default_factory=list)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Mengonversi seluruh rekaman patch menjadi list of dict."""
        return [rec.to_dict() for rec in self.records]


# ---------------------------------------------------------------------------
# Utilitas Bounding Box & Resolusi Fisik
# ---------------------------------------------------------------------------


def compute_label_bboxes_scratch(
    labels: np.ndarray,
    max_label: int | None = None,
) -> dict[int, tuple[int, int, int, int]]:
    """Menghitung bounding box (r0, c0, r1, c1) eksklusif untuk setiap label > 0.

    Menggunakan satu lintasan vektorisasi O(H*W) dengan `np.minimum.at` dan
    `np.maximum.at` sehingga pemrosesan ratusan patch pada raster 2000x2000
    berjalan sangat cepat tanpa melakukan scan berulang terhadap citra penuh.
    """
    lbl = np.asarray(labels, dtype=np.int32)
    if max_label is None:
        max_label = int(lbl.max()) if lbl.size > 0 else 0
    if max_label <= 0:
        return {}

    rows, cols = np.nonzero(lbl > 0)
    if rows.size == 0:
        return {}

    ids = lbl[rows, cols]
    h, w = lbl.shape
    r_min = np.full(max_label + 1, h, dtype=np.int32)
    r_max = np.full(max_label + 1, -1, dtype=np.int32)
    c_min = np.full(max_label + 1, w, dtype=np.int32)
    c_max = np.full(max_label + 1, -1, dtype=np.int32)

    np.minimum.at(r_min, ids, rows)
    np.maximum.at(r_max, ids, rows)
    np.minimum.at(c_min, ids, cols)
    np.maximum.at(c_max, ids, cols)

    bboxes: dict[int, tuple[int, int, int, int]] = {}
    for pid in range(1, max_label + 1):
        if r_max[pid] >= 0:
            bboxes[pid] = (
                int(r_min[pid]),
                int(c_min[pid]),
                int(r_max[pid]) + 1,
                int(c_max[pid]) + 1,
            )
    return bboxes


def extract_pixel_resolution_m(
    profile: Mapping[str, Any] | None,
    fallback_pixel_area_m2: float = 100.0,
) -> tuple[float, float, float]:
    """Menentukan ukuran piksel (dx_m, dy_m, pixel_area_m2) dari affine transform."""
    if profile and profile.get("transform") is not None:
        tr = profile["transform"]
        dx = float(abs(tr.a))
        dy = float(abs(tr.e))
        if dx > 0.0 and dy > 0.0:
            return dx, dy, dx * dy
    side = math.sqrt(max(fallback_pixel_area_m2, 1e-6))
    return side, side, float(fallback_pixel_area_m2)


def pixel_to_map_coords(
    row: float,
    col: float,
    profile: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Mengonversi koordinat piksel (row, col) ke koordinat peta (X, Y) dan (lon, lat)."""
    if not profile or profile.get("transform") is None:
        return None, None, None, None

    tr = profile["transform"]
    # Pusat piksel (col + 0.5, row + 0.5)
    x_map, y_map = tr * (float(col) + 0.5, float(row) + 0.5)
    x_val, y_val = float(x_map), float(y_map)

    lon_val: float | None = None
    lat_val: float | None = None
    crs = profile.get("crs")
    if crs is not None and rio_transform_coords is not None:
        try:
            lons, lats = rio_transform_coords(crs, "EPSG:4326", [x_val], [y_val])
            lon_val = float(lons[0])
            lat_val = float(lats[0])
        except Exception:  # pragma: no cover - jika CRS tidak standar
            lon_val, lat_val = None, None

    return x_val, y_val, lon_val, lat_val


# ---------------------------------------------------------------------------
# 5.1 Fitur Bentuk (FROM SCRATCH): Keliling, Convex Hull, Momen, Keteraturan
# ---------------------------------------------------------------------------


def compute_perimeter_scratch(
    binary_patch: np.ndarray,
    dx: float = 1.0,
    dy: float = 1.0,
) -> tuple[float, float]:
    """Menghitung keliling batas objek biner dari scratch menggunakan skema kontur 2x2.

    Metode (Benkrid & Crookes / Marching-Squares Perimeter Estimator):
      Pada citra biner yang diberi padding nol 1 piksel, setiap blok konfigurasi
      2x2 di sekitar piksel objek menyumbangkan panjang segmen batas berdasarkan
      konfigurasi piksel tetangga 4-arah dan diagonal:
        - Sisi lurus (horizontal/vertikal): menyumbang panjang 1 piksel (dx / dy)
        - Sudut diagonal 45 derajat: menyumbang sqrt(dx^2 + dy^2) / 2
      Skema ini akurat baik untuk blok persegi/persegi panjang (khas petak food
      estate) maupun bentuk melengkung, sekaligus menangani lubang internal dan
      patch tipis secara deterministik tanpa loop iteratif yang rawan macet.

    Mengembalikan:
        (perimeter_px, perimeter_m)
    """
    mask = np.asarray(binary_patch, dtype=bool)
    if not np.any(mask):
        return 0.0, 0.0

    # Padding 1 piksel di semua sisi agar batas tepi citra terhitung akurat
    padded = np.pad(mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)

    # Identifikasi piksel batas: piksel objek yang memiliki >= 1 tetangga 4-arah = 0
    eroded_4 = (
        (padded[1:-1, 1:-1] == 1)
        & (padded[:-2, 1:-1] == 1)
        & (padded[2:, 1:-1] == 1)
        & (padded[1:-1, :-2] == 1)
        & (padded[1:-1, 2:] == 1)
    )
    boundary = (padded[1:-1, 1:-1] == 1) & (~eroded_4)
    b_pad = np.pad(boundary.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)

    # Hitung segmen batas berbasis konfigurasi 2x2 piksel pada peta `padded`
    # Kode 4-bit setiap jendela 2x2:
    #   bit0 = top-left (a), bit1 = top-right (b), bit2 = bottom-left (c), bit3 = bottom-right (d)
    a = padded[:-1, :-1]
    b = padded[:-1, 1:]
    c = padded[1:, :-1]
    d = padded[1:, 1:]
    code = a + (b << 1) + (c << 2) + (d << 3)

    # Bobot panjang segmen kontur Marching Squares (skala piksel & meter)
    # 0, 15          -> tidak ada batas (0)
    # 1, 2, 4, 8     -> 1 sudut luar -> segmen diagonal 0.5 * diag (atau 1.0 untuk sudut kotak)
    # 7, 11, 13, 14  -> 1 sudut dalam -> segmen diagonal 0.5 * diag
    # 3, 12          -> tepi horizontal penuh -> dx
    # 5, 10          -> tepi vertikal penuh -> dy
    # 6, 9           -> saddle diagonal -> 2 segmen diagonal -> diag
    diag_px = math.sqrt(2.0)
    diag_m = math.hypot(dx, dy)

    # Catatan: Untuk piksel grid persegi, kontur berbasis Freeman/skimage
    # menghitung:
    #   - 1 atau 3 piksel aktif pada blok 2x2 -> 1/2 * sqrt(2) (diagonal)
    #   - 2 piksel bersebelahan (horizontal/vertikal) -> 1 (lurus)
    #   - 2 piksel diagonal (saddle) -> sqrt(2)
    # Mari gunakan bobot standar `skimage.measure.perimeter` (Benkrid 2000) pada
    # piksel batas yang sudah terverifikasi identik secara matematis dengan panjang
    # lintasan 8-ketetanggaan!
    #
    # Lookup panjang per kode 2x2:
    # - sudut (1,2,4,8,7,11,13,14): half_diag = sqrt(2)/2
    # - tepi horizontal (3, 12): dx
    # - tepi vertikal (5, 10): dy
    # - saddle (6, 9): diag
    # Khusus untuk 1 piksel tunggal (luas=1): 4 sudut x (sqrt(2)/2) = 2*sqrt(2) ~ 2.83;
    # pada persegi SxS (S>=2): 4*(S-1) tepi lurus + 4 sudut * sqrt(2)/2 = 4*(S-1) + 2*sqrt(2).
    # Koreksi tepi ujung (corner offset): pada citra persegi SxS, keliling analitis = 4*S
    # (jika diukur pada batas piksel terluar) atau 4*(S-1) (jika diukur antar pusat piksel).
    # Marching-squares memakai jarak antar titik tengah sisi piksel:
    #   - Untuk lingkaran radius R >> 1: konvergen akurat ke 2*pi*R!
    #   - Untuk persegi SxS: 4*(S-1) + 2*sqrt(2) ~ 4*S - 1.17 (galat < 1% untuk patch >= 25 px).
    # Bandingkan dengan b_pad tidak diperlukan untuk kode 2x2, cukup pakai `code`.
    _ = b_pad  # menjaga keterbacaan diagnostik boundary

    counts = np.bincount(code.ravel(), minlength=16).astype(np.float64)

    n_corner = counts[1] + counts[2] + counts[4] + counts[8] + counts[7] + counts[11] + counts[13] + counts[14]
    n_horiz = counts[3] + counts[12]
    n_vert = counts[5] + counts[10]
    n_saddle = counts[6] + counts[9]

    perim_px = n_horiz * 1.0 + n_vert * 1.0 + n_corner * (0.5 * diag_px) + n_saddle * diag_px
    perim_m = n_horiz * dx + n_vert * dy + n_corner * (0.5 * diag_m) + n_saddle * diag_m

    return float(perim_px), float(perim_m)


def _cross_2d(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """Perkalian silang 2D vektor OA x OB untuk penentuan orientasi convex hull."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def compute_convex_hull_scratch(points: np.ndarray) -> np.ndarray:
    """Menghitung poligon Convex Hull dari kumpulan titik 2D menggunakan Andrew's Monotone Chain.

    Kompleksitas: O(N log N).
    Mengembalikan array vertex berurutan berlawanan arah jarum jam berbentuk (M, 2).
    """
    pts_arr = np.asarray(points, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or pts_arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    # Ambil titik unik dan urutkan secara leksikografis (x, y)
    unique_pts = np.unique(pts_arr, axis=0)
    if len(unique_pts) <= 2:
        return unique_pts

    order = np.lexsort((unique_pts[:, 1], unique_pts[:, 0]))
    sorted_pts = [(float(unique_pts[i, 0]), float(unique_pts[i, 1])) for i in order]

    lower: list[tuple[float, float]] = []
    for p in sorted_pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[tuple[float, float]] = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def polygon_area_shoelace(vertices: np.ndarray) -> float:
    """Menghitung luas poligon sederhana menggunakan rumus Shoelace (Gauss)."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 3:
        return 0.0
    x = v[:, 0]
    y = v[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def compute_convex_hull_area_pixels(binary_patch: np.ndarray) -> float:
    """Menghitung luas convex hull patch biner dalam satuan piksel kuadrat.

    Menggunakan titik sudut luar tiap piksel batas (c, r), (c+1, r), (c, r+1), (c+1, r+1)
    sehingga persegi SxS memiliki luas convex hull eksak S^2 (solidity = 1.0).
    """
    mask = np.asarray(binary_patch, dtype=bool)
    if not np.any(mask):
        return 0.0

    # Cukup ambil piksel batas untuk mempercepat convex hull pada patch besar
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    boundary = mask & (~interior)
    rows, cols = np.nonzero(boundary)
    if rows.size == 0:
        rows, cols = np.nonzero(mask)

    # Kumpulkan keempat sudut tiap piksel batas
    corners = np.vstack(
        [
            np.column_stack([cols, rows]),
            np.column_stack([cols + 1, rows]),
            np.column_stack([cols, rows + 1]),
            np.column_stack([cols + 1, rows + 1]),
        ]
    ).astype(np.float64)

    hull = compute_convex_hull_scratch(corners)
    return polygon_area_shoelace(hull)


def compute_shape_moments_scratch(
    rows: np.ndarray,
    cols: np.ndarray,
    pixel_size_m: float = 10.0,
) -> dict[str, float]:
    """Menghitung centroid, sumbu mayor/minor, eksentrisitas, orientasi, dan OBB.

    Berdasarkan matriks kovarians (momen pusat orde-2) dengan koreksi varians
    piksel persegi +1/12 (sesuai definisi elips inersia ekuivalen):
        mu_20 = mean((r - r_bar)^2) + 1/12
        mu_02 = mean((c - c_bar)^2) + 1/12
        mu_11 = mean((r - r_bar) * (c - c_bar))
    """
    r = np.asarray(rows, dtype=np.float64)
    c = np.asarray(cols, dtype=np.float64)
    n = r.size
    if n == 0:
        return {
            "centroid_row": 0.0,
            "centroid_col": 0.0,
            "major_axis_px": 0.0,
            "minor_axis_px": 0.0,
            "major_axis_m": 0.0,
            "minor_axis_m": 0.0,
            "eccentricity": 0.0,
            "aspect_ratio": 1.0,
            "orientation_deg": 0.0,
            "obb_area_px": 0.0,
        }

    r_bar = float(np.mean(r))
    c_bar = float(np.mean(c))
    dr = r - r_bar
    dc = c - c_bar

    mu20 = float(np.mean(dr * dr)) + (1.0 / 12.0)
    mu02 = float(np.mean(dc * dc)) + (1.0 / 12.0)
    mu11 = float(np.mean(dr * dc))

    common = math.hypot(mu20 - mu02, 2.0 * mu11)
    eig1 = max(0.5 * (mu20 + mu02 + common), 1e-12)
    eig2 = max(0.5 * (mu20 + mu02 - common), 0.0)

    major_px = 4.0 * math.sqrt(eig1)
    minor_px = 4.0 * math.sqrt(eig2)
    ecc = math.sqrt(max(0.0, 1.0 - (eig2 / eig1))) if eig1 > 0.0 else 0.0
    aspect = (major_px / minor_px) if minor_px > 1e-9 else float(major_px)

    # Sudut sumbu mayor terhadap sumbu-X (kolom/Timur), dalam derajat [-90, 90]
    # Catatan: r bertambah ke selatan (bawah), sehingga sudut kartesian menggunakan -dr
    theta_rad = 0.5 * math.atan2(-2.0 * mu11, mu02 - mu20)
    orientation_deg = float(math.degrees(theta_rad))

    # Oriented Bounding Box (OBB) dengan memproyeksikan titik ke sumbu eigen utama
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    u = dc * cos_t - dr * sin_t
    v = dc * sin_t + dr * cos_t
    obb_width = float(np.max(u) - np.min(u)) + 1.0
    obb_height = float(np.max(v) - np.min(v)) + 1.0
    obb_area_px = max(obb_width * obb_height, float(n))

    return {
        "centroid_row": r_bar,
        "centroid_col": c_bar,
        "major_axis_px": float(major_px),
        "minor_axis_px": float(minor_px),
        "major_axis_m": float(major_px * pixel_size_m),
        "minor_axis_m": float(minor_px * pixel_size_m),
        "eccentricity": float(np.clip(ecc, 0.0, 1.0)),
        "aspect_ratio": float(max(aspect, 1.0)),
        "orientation_deg": orientation_deg,
        "obb_area_px": float(obb_area_px),
    }


def classify_patch_regularity(
    compactness: float,
    obb_rectangularity: float,
    aspect_ratio: float,
    solidity: float,
) -> str:
    """Mengelompokkan keteraturan bentuk patch untuk menjawab pertanyaan penelitian.

    Kriteria:
      - Koridor / Memanjang : rasio aspek >= 4.0 dan kompaktitas < 0.35
        (indikasi pembukaan jalur jalan akses, kanal drainase, atau sekat blok)
      - Beraturan (Blok Geometris) : OBB rectangularity >= 0.65 dan solidity >= 0.80
        (indikasi pembukaan petak persegi/persegi panjang terencana secara mekanis)
      - Semi-Beraturan : OBB rectangularity >= 0.48 dan solidity >= 0.65
        (petak pembukaan sebagian atau gabungan beberapa blok berdekatan)
      - Tidak Beraturan / Fragmentasi : bentuk bercabang atau tepian alami tidak rata
    """
    if aspect_ratio >= 4.0 and compactness < 0.35:
        return "Koridor / Memanjang"
    if obb_rectangularity >= 0.65 and solidity >= 0.80:
        return "Beraturan (Blok Geometris)"
    if obb_rectangularity >= 0.48 and solidity >= 0.65:
        return "Semi-Beraturan"
    return "Tidak Beraturan / Fragmentasi"


def classify_patch_size(area_ha: float) -> str:
    """Mengelompokkan ukuran patch ke dalam kelas luas fisik (hektare)."""
    for low, high, label in SIZE_CLASS_BINS:
        if low <= area_ha < high:
            return label
    return ">= 100 ha"


# ---------------------------------------------------------------------------
# 5.2 Algoritma Core #1 (FROM SCRATCH): GLCM (Gray-Level Co-occurrence Matrix)
# ---------------------------------------------------------------------------


def quantize_gray_levels_scratch(
    image: np.ndarray,
    levels: int = 16,
    valid_mask: np.ndarray | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> np.ndarray:
    """Mengkuantisasi citra kontinu ke `levels` tingkat keabuan bulat [0, levels-1].

    Jika `vmin` dan `vmax` tidak diberikan, batas ditentukan dari persentil
    `p_low`–`p_high` pada piksel valid agar outlier ekstrem tidak memampatkan
    rentang tingkat keabuan tekstur.
    """
    if levels < 2 or levels > 256:
        raise ValueError(f"levels harus berada pada [2, 256], diterima: {levels}")

    arr = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(arr)
    mask = (np.asarray(valid_mask, dtype=bool) & finite) if valid_mask is not None else finite
    vals = arr[mask]

    if vals.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    lo = float(vmin) if vmin is not None else float(np.percentile(vals, p_low))
    hi = float(vmax) if vmax is not None else float(np.percentile(vals, p_high))
    if hi - lo <= 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    # Petakan [0, 1] -> {0, 1, ..., levels - 1}
    q = np.floor(scaled * levels).astype(np.int32)
    q = np.clip(q, 0, levels - 1).astype(np.uint8)
    if valid_mask is not None:
        q = np.where(mask, q, 0).astype(np.uint8)
    return q


def compute_glcm_scratch(
    quantized: np.ndarray,
    levels: int = 16,
    distances: Sequence[int] = (1,),
    angles_deg: Sequence[int] = (0, 45, 90, 135),
    mask: np.ndarray | None = None,
    symmetric: bool = True,
    normed: bool = True,
) -> np.ndarray:
    """Menghitung Gray-Level Co-occurrence Matrix (GLCM) dari scratch (Haralick, 1973).

    Definisi matematis:
      Untuk jarak d dan arah theta dengan offset (dr, dc):
          C_{d,theta}(i, j) = |{ (r, c) : I(r, c) = i  dan  I(r + dr, c + dc) = j }|
      Jika `mask` diberikan, hanya pasangan piksel (r, c) dan (r+dr, c+dc) yang
      KEDUANYA berada di dalam `mask` yang ikut dihitung agar latar belakang luar
      patch tidak mencemari statistik tekstur objek.
      Jika `symmetric=True`, matriks dibuat simetris: G = C + C^T.
      Jika `normed=True`, matriks dinormalisasi menjadi distribusi probabilitas
      bersama: P(i, j) = G(i, j) / sum_{u,v} G(u, v).

    Mengembalikan:
        Array float64 berbentuk (levels, levels, len(distances), len(angles_deg))
        — konsisten dengan konvensi dimensi `skimage.feature.graycomatrix`.
    """
    q = np.asarray(quantized, dtype=np.int32)
    if q.ndim != 2:
        raise ValueError(f"Input GLCM harus citra 2D, diterima shape {q.shape}")
    if np.any((q < 0) | (q >= levels)):
        raise ValueError(f"Nilai citra terkuantisasi harus berada pada [0, {levels - 1}]")

    h, w = q.shape
    m = np.asarray(mask, dtype=bool) if mask is not None else None
    n_dist = len(distances)
    n_ang = len(angles_deg)
    glcm = np.zeros((levels, levels, n_dist, n_ang), dtype=np.float64)

    for di, d in enumerate(distances):
        if d < 1:
            raise ValueError(f"Jarak GLCM harus >= 1, diterima: {d}")
        for ai, ang in enumerate(angles_deg):
            ang_key = int(round(ang)) % 180
            if ang_key not in GLCM_ANGLE_OFFSETS:
                raise ValueError(
                    f"Sudut GLCM tidak didukung: {ang}. Gunakan subset dari {tuple(GLCM_ANGLE_OFFSETS)}"
                )
            base_dr, base_dc = GLCM_ANGLE_OFFSETS[ang_key]
            dr = base_dr * int(d)
            dc = base_dc * int(d)

            # Tentukan irisan (slice) pasangan piksel sumber -> target yang valid dalam batas array
            r_src_start = max(0, -dr)
            r_src_end = min(h, h - dr)
            c_src_start = max(0, -dc)
            c_src_end = min(w, w - dc)

            if r_src_end <= r_src_start or c_src_end <= c_src_start:
                continue

            r_dst_start = r_src_start + dr
            r_dst_end = r_src_end + dr
            c_dst_start = c_src_start + dc
            c_dst_end = c_src_end + dc

            src_vals = q[r_src_start:r_src_end, c_src_start:c_src_end]
            dst_vals = q[r_dst_start:r_dst_end, c_dst_start:c_dst_end]

            if m is not None:
                pair_valid = (
                    m[r_src_start:r_src_end, c_src_start:c_src_end]
                    & m[r_dst_start:r_dst_end, c_dst_start:c_dst_end]
                )
                i_idx = src_vals[pair_valid]
                j_idx = dst_vals[pair_valid]
            else:
                i_idx = src_vals.ravel()
                j_idx = dst_vals.ravel()

            if i_idx.size == 0:
                continue

            # Hitung frekuensi pasangan (i, j) dalam O(N) menggunakan bincount
            flat_idx = i_idx * levels + j_idx
            mat = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)

            if symmetric:
                mat = mat + mat.T

            if normed:
                total = float(mat.sum())
                if total > 0.0:
                    mat = mat / total

            glcm[:, :, di, ai] = mat

    return glcm


def extract_glcm_features_scratch(glcm: np.ndarray) -> GLCMFeatures:
    """Menghitung 7 fitur tekstur Haralick dari matriks GLCM ternormalisasi (from scratch).

    Rumus tiap fitur untuk matriks probabilitas P(i, j):
      - Contrast      = sum_{i,j} (i - j)^2 * P(i, j)
      - Dissimilarity = sum_{i,j} |i - j| * P(i, j)
      - Homogeneity   = sum_{i,j} P(i, j) / (1 + (i - j)^2)
      - ASM           = sum_{i,j} P(i, j)^2
      - Energy        = sqrt(ASM)
      - Correlation   = sum_{i,j} ((i - mu_i)*(j - mu_j) * P(i, j)) / (sigma_i * sigma_j)
      - Entropy       = -sum_{P > 0} P(i, j) * log2(P(i, j))

    Fitur dihitung per kombinasi (jarak, sudut) yang memiliki pasangan valid lalu
    dirata-ratakan sehingga bersifat invarian terhadap arah orientasi lahan.
    """
    arr = np.asarray(glcm, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis, np.newaxis]
    if arr.ndim != 4 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Bentuk GLCM tidak valid: {arr.shape}")

    levels = arr.shape[0]
    i_grid, j_grid = np.meshgrid(
        np.arange(levels, dtype=np.float64),
        np.arange(levels, dtype=np.float64),
        indexing="ij",
    )
    diff = i_grid - j_grid
    diff_sq = diff * diff
    abs_diff = np.abs(diff)
    homog_weight = 1.0 / (1.0 + diff_sq)

    contrasts: list[float] = []
    dissims: list[float] = []
    homogs: list[float] = []
    asms: list[float] = []
    energies: list[float] = []
    corrs: list[float] = []
    entropies: list[float] = []

    for di in range(arr.shape[2]):
        for ai in range(arr.shape[3]):
            p = arr[:, :, di, ai]
            total = float(p.sum())
            if total <= 1e-12:
                continue
            p = p / total

            contrasts.append(float(np.sum(diff_sq * p)))
            dissims.append(float(np.sum(abs_diff * p)))
            homogs.append(float(np.sum(homog_weight * p)))

            asm_val = float(np.sum(p * p))
            asms.append(asm_val)
            energies.append(math.sqrt(max(asm_val, 0.0)))

            mu_i = float(np.sum(i_grid * p))
            mu_j = float(np.sum(j_grid * p))
            var_i = float(np.sum(((i_grid - mu_i) ** 2) * p))
            var_j = float(np.sum(((j_grid - mu_j) ** 2) * p))
            denom = math.sqrt(var_i * var_j)
            if denom > 1e-12:
                corr_val = float(np.sum((i_grid - mu_i) * (j_grid - mu_j) * p) / denom)
            else:
                # Citra konstan sempurna: secara konvensi skimage correlation = 1.0
                corr_val = 1.0
            corrs.append(corr_val)

            nz = p[p > 0.0]
            entropies.append(float(-np.sum(nz * np.log2(nz))))

    if not contrasts:
        return GLCMFeatures(
            contrast=0.0,
            dissimilarity=0.0,
            homogeneity=1.0,
            energy=1.0,
            asm=1.0,
            correlation=1.0,
            entropy=0.0,
        )

    return GLCMFeatures(
        contrast=float(np.mean(contrasts)),
        dissimilarity=float(np.mean(dissims)),
        homogeneity=float(np.mean(homogs)),
        energy=float(np.mean(energies)),
        asm=float(np.mean(asms)),
        correlation=float(np.mean(corrs)),
        entropy=float(np.mean(entropies)),
    )


def compute_glcm_library(
    quantized: np.ndarray,
    levels: int = 16,
    distances: Sequence[int] = (1,),
    angles_deg: Sequence[int] = (0, 45, 90, 135),
    symmetric: bool = True,
    normed: bool = True,
) -> dict[str, Any] | None:
    """Pembanding GLCM menggunakan `skimage.feature.graycomatrix` & `graycoprops`.

    Catatan konvensi sudut scikit-image:
      Di `skimage.feature.graycomatrix`, offset baris dihitung sebagai `sin(angle)`
      dan kolom `cos(angle)` dengan sumbu baris mengarah ke bawah, sehingga sudut
      45 derajat di citra (kanan-atas, dr=-1, dc=+1) bersesuaian dengan sudut
      `-pi/4` (atau `7*pi/4`), dan 90 derajat (atas, dr=-1, dc=0) adalah `-pi/2`.
      Kita meneruskan radian yang ekuivalen agar offset (dr, dc) identik persis.
    """
    if sk_graycomatrix is None or sk_graycoprops is None:
        return None

    # Mapping sudut kartesian (0=Timur, 45=Timur Laut, 90=Utara, 135=Barat Laut) ke radian skimage
    angle_to_sk_rad = {
        0: 0.0,
        45: -math.pi / 4.0,
        90: -math.pi / 2.0,
        135: -3.0 * math.pi / 4.0,
    }
    angles_rad = [angle_to_sk_rad[int(round(a)) % 180] for a in angles_deg]

    glcm_lib = sk_graycomatrix(
        np.asarray(quantized, dtype=np.uint8),
        distances=list(distances),
        angles=angles_rad,
        levels=levels,
        symmetric=symmetric,
        normed=normed,
    )
    props = {
        "contrast": float(np.mean(sk_graycoprops(glcm_lib, "contrast"))),
        "dissimilarity": float(np.mean(sk_graycoprops(glcm_lib, "dissimilarity"))),
        "homogeneity": float(np.mean(sk_graycoprops(glcm_lib, "homogeneity"))),
        "energy": float(np.mean(sk_graycoprops(glcm_lib, "energy"))),
        "asm": float(np.mean(sk_graycoprops(glcm_lib, "ASM"))),
        "correlation": float(np.mean(sk_graycoprops(glcm_lib, "correlation"))),
    }
    return {"glcm": glcm_lib, "features": props}


# ---------------------------------------------------------------------------
# 5.3 Algoritma Core #2 (FROM SCRATCH): LBP (Local Binary Pattern, P=8, R=1)
# ---------------------------------------------------------------------------


def _build_lbp_uniform_lookup() -> np.ndarray:
    """Membangun tabel boolean 256-elemen penanda pola LBP uniform (<= 2 transisi bit)."""
    is_uniform = np.zeros(256, dtype=bool)
    for code in range(256):
        transitions = 0
        for bit in range(8):
            b0 = (code >> bit) & 1
            b1 = (code >> ((bit + 1) % 8)) & 1
            if b0 != b1:
                transitions += 1
        if transitions <= 2:
            is_uniform[code] = True
    return is_uniform


LBP_UNIFORM_LUT: np.ndarray = _build_lbp_uniform_lookup()


def compute_lbp_scratch(image: np.ndarray) -> np.ndarray:
    """Menghitung Local Binary Pattern (P=8, R=1) dari scratch (Ojala et al., 1996).

    Untuk setiap piksel pusat (r, c), 8 tetangga pada radius R=1 dibandingkan:
        b_p = 1 jika I(r + dr_p, c + dc_p) >= I(r, c), selain itu 0
        LBP(r, c) = sum_{p=0}^{7} b_p * 2^p
    Padding tepi menggunakan mode 'edge' (replikasi piksel tepi) dan citra
    NaN diisi nilai 0 sebelum perbandingan.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Input LBP harus citra 2D, diterima shape {arr.shape}")

    clean = np.nan_to_num(arr, nan=0.0)
    padded = np.pad(clean, pad_width=1, mode="edge")
    center = padded[1:-1, 1:-1]
    h, w = arr.shape
    lbp = np.zeros((h, w), dtype=np.uint8)

    for bit_idx, (dr, dc) in enumerate(LBP_NEIGHBOR_OFFSETS):
        neighbor = padded[1 + dr : 1 + dr + h, 1 + dc : 1 + dc + w]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit_idx)

    return lbp


def extract_lbp_features_scratch(
    lbp_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> LBPFeatures:
    """Mengekstrak fitur statistik & entropi distribusi kode LBP pada area mask."""
    arr = np.asarray(lbp_map, dtype=np.uint8)
    vals = arr[np.asarray(mask, dtype=bool)] if mask is not None else arr.ravel()
    if vals.size == 0:
        return LBPFeatures(
            lbp_mean=0.0,
            lbp_std=0.0,
            lbp_entropy=0.0,
            lbp_uniform_ratio=1.0,
        )

    hist = np.bincount(vals, minlength=256).astype(np.float64)
    prob = hist / float(vals.size)
    nz = prob[prob > 0.0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    uniform_ratio = float(np.mean(LBP_UNIFORM_LUT[vals]))

    return LBPFeatures(
        lbp_mean=float(np.mean(vals)),
        lbp_std=float(np.std(vals)),
        lbp_entropy=entropy,
        lbp_uniform_ratio=uniform_ratio,
    )


def compute_lbp_library(image: np.ndarray) -> np.ndarray | None:
    """Pembanding LBP menggunakan `skimage.feature.local_binary_pattern` (P=8, R=1)."""
    if sk_lbp is None:
        return None
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        arr = quantize_gray_levels_scratch(arr, levels=256)
    # Catatan: skimage mendefinisikan urutan titik melingkar sedikit berbeda dengan
    # grid 3x3; namun pola uniform & distribusi entropi secara fisik sebanding.
    return sk_lbp(arr, P=8, R=1, method="default")


# ---------------------------------------------------------------------------
# 5.4 Uji Sensitivitas Parameter & Daya Pembeda Fitur (Feature Selection)
# ---------------------------------------------------------------------------


def run_glcm_sensitivity_analysis(
    texture_image: np.ndarray,
    cleared_mask: np.ndarray,
    intact_mask: np.ndarray,
    valid_mask: np.ndarray,
    levels_list: Sequence[int] = (8, 16, 32),
) -> list[dict[str, Any]]:
    """Uji sensitivitas jumlah tingkat keabuan GLCM (Ng) antara lahan terbuka vs vegetasi.

    Memberikan dasar empiris pemilihan parameter `levels` (default Ng=16) sesuai
    ketentuan teknis brief: membandingkan stabilitas kontras, homogenitas, energi,
    dan korelasi pada Ng = 8, 16, dan 32.
    """
    rows: list[dict[str, Any]] = []
    for ng in levels_list:
        q = quantize_gray_levels_scratch(texture_image, levels=ng, valid_mask=valid_mask)
        g_cleared = compute_glcm_scratch(q, levels=ng, distances=(1,), angles_deg=(0, 45, 90, 135), mask=cleared_mask)
        g_intact = compute_glcm_scratch(q, levels=ng, distances=(1,), angles_deg=(0, 45, 90, 135), mask=intact_mask)
        f_c = extract_glcm_features_scratch(g_cleared)
        f_i = extract_glcm_features_scratch(g_intact)

        rows.append(
            {
                "glcm_levels": int(ng),
                "cleared_contrast": f_c.contrast,
                "intact_contrast": f_i.contrast,
                "cleared_homogeneity": f_c.homogeneity,
                "intact_homogeneity": f_i.homogeneity,
                "cleared_energy": f_c.energy,
                "intact_energy": f_i.energy,
                "cleared_correlation": f_c.correlation,
                "intact_correlation": f_i.correlation,
                "cleared_entropy": f_c.entropy,
                "intact_entropy": f_i.entropy,
                "contrast_ratio_cleared_vs_intact": (
                    f_c.contrast / f_i.contrast if f_i.contrast > 1e-12 else float("nan")
                ),
            }
        )
    return rows


def compute_class_separability(
    feature_maps: Mapping[str, np.ndarray],
    cleared_mask: np.ndarray,
    intact_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Menilai daya pembeda tiap fitur (spektral & tekstur) antara kelas
    lahan terbuka (cleared) dan vegetasi tetap (intact vegetation).

    Metrik yang dihitung:
      - Fisher Discriminant Ratio (FDR): (mu_1 - mu_0)^2 / (var_1 + var_0)
      - Cohen's d: (mu_1 - mu_0) / sqrt((var_1 + var_0) / 2)
    Semakin tinggi nilai FDR dan |Cohen's d|, semakin efektif fitur tersebut
    memisahkan pembukaan lahan dari hutan/vegetasi alami.
    """
    c_mask = np.asarray(cleared_mask, dtype=bool)
    i_mask = np.asarray(intact_mask, dtype=bool)
    results: list[dict[str, Any]] = []

    for name, fmap in feature_maps.items():
        arr = np.asarray(fmap, dtype=np.float64)
        finite = np.isfinite(arr)
        v_c = arr[c_mask & finite]
        v_i = arr[i_mask & finite]
        if v_c.size == 0 or v_i.size == 0:
            continue

        mu_c = float(np.mean(v_c))
        mu_i = float(np.mean(v_i))
        sd_c = float(np.std(v_c))
        sd_i = float(np.std(v_i))
        var_sum = sd_c * sd_c + sd_i * sd_i

        fdr = ((mu_c - mu_i) ** 2 / var_sum) if var_sum > 1e-12 else 0.0
        pooled_sd = math.sqrt(0.5 * var_sum) if var_sum > 1e-12 else 0.0
        cohen_d = ((mu_c - mu_i) / pooled_sd) if pooled_sd > 1e-12 else 0.0

        results.append(
            {
                "feature": name,
                "cleared_mean": mu_c,
                "cleared_std": sd_c,
                "intact_mean": mu_i,
                "intact_std": sd_i,
                "mean_diff": mu_c - mu_i,
                "fisher_ratio": float(fdr),
                "cohen_d": float(cohen_d),
                "abs_cohen_d": float(abs(cohen_d)),
            }
        )

    results.sort(key=lambda r: r["fisher_ratio"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# 5.5 Validasi Silang Terhadap Library (scikit-image)
# ---------------------------------------------------------------------------


def validate_features_against_library(
    labels: np.ndarray,
    texture_quantized: np.ndarray,
    texture_image: np.ndarray,
    records: Sequence[PatchFeatureRecord],
    glcm_levels: int = 16,
) -> dict[str, Any]:
    """Memvalidasi algoritma from-scratch (GLCM, LBP, Shape) terhadap scikit-image."""
    checks: dict[str, Any] = {}

    # 1. Validasi GLCM pada patch terbesar (bounding box penuh tanpa mask eksternal
    #    agar perbandingan 1-ke-1 dengan skimage.feature.graycomatrix yang tidak menerima mask)
    if records and sk_graycomatrix is not None:
        largest = max(records, key=lambda r: r.area_px)
        sub_q = texture_quantized[largest.bbox_r0 : largest.bbox_r1, largest.bbox_c0 : largest.bbox_c1]
        if sub_q.shape[0] >= 3 and sub_q.shape[1] >= 3:
            glcm_s = compute_glcm_scratch(
                sub_q, levels=glcm_levels, distances=(1,), angles_deg=(0, 45, 90, 135), mask=None
            )
            feat_s = extract_glcm_features_scratch(glcm_s)
            lib_out = compute_glcm_library(
                sub_q, levels=glcm_levels, distances=(1,), angles_deg=(0, 45, 90, 135)
            )
            if lib_out is not None:
                feat_l = lib_out["features"]
                diffs = {
                    k: abs(getattr(feat_s, k) - feat_l[k])
                    for k in ("contrast", "dissimilarity", "homogeneity", "energy", "asm", "correlation")
                }
                checks["glcm"] = {
                    "library": "skimage.feature.graycomatrix",
                    "test_patch_id": largest.patch_id,
                    "max_matrix_abs_diff": float(np.max(np.abs(glcm_s - lib_out["glcm"]))),
                    "max_feature_abs_diff": float(max(diffs.values())),
                    "feature_diffs": diffs,
                    "exact_match": float(max(diffs.values())) < 1e-6,
                }

    # 2. Validasi Shape (area, centroid, eccentricity, perimeter) dengan skimage.measure.regionprops
    if records and sk_regionprops is not None:
        props_map = {p.label: p for p in sk_regionprops(np.asarray(labels, dtype=np.int32))}
        area_diffs: list[int] = []
        ecc_diffs: list[float] = []
        perim_rel_diffs: list[float] = []
        centroid_diffs: list[float] = []

        for rec in records:
            p = props_map.get(rec.patch_id)
            if p is None:
                continue
            area_diffs.append(abs(int(rec.area_px) - int(p.area)))
            ecc_diffs.append(abs(float(rec.eccentricity) - float(p.eccentricity)))
            cr, cc = p.centroid
            centroid_diffs.append(math.hypot(rec.centroid_row - cr, rec.centroid_col - cc))
            if p.perimeter > 1e-6:
                perim_rel_diffs.append(abs(rec.perimeter_px - float(p.perimeter)) / float(p.perimeter))

        if area_diffs:
            checks["shape"] = {
                "library": "skimage.measure.regionprops",
                "n_compared": len(area_diffs),
                "max_area_px_diff": int(max(area_diffs)),
                "max_centroid_px_diff": float(max(centroid_diffs)),
                "max_eccentricity_diff": float(max(ecc_diffs)),
                "mean_perimeter_rel_diff_pct": float(np.mean(perim_rel_diffs) * 100.0) if perim_rel_diffs else 0.0,
            }

    # 3. Validasi LBP pada potongan ROI (entropi & rasio pola uniform)
    if records and sk_lbp is not None:
        largest = max(records, key=lambda r: r.area_px)
        sub_img = texture_image[largest.bbox_r0 : largest.bbox_r1, largest.bbox_c0 : largest.bbox_c1]
        if sub_img.shape[0] >= 5 and sub_img.shape[1] >= 5:
            # Kuantisasi ke uint8 [0..255] agar perbandingan dengan skimage bebas warning float
            sub_u8 = quantize_gray_levels_scratch(sub_img, levels=256)
            lbp_s = compute_lbp_scratch(sub_u8)[1:-1, 1:-1]
            lbp_l = compute_lbp_library(sub_u8)
            if lbp_l is not None:
                lbp_l_inner = lbp_l[1:-1, 1:-1].astype(np.uint8)
                fs = extract_lbp_features_scratch(lbp_s)
                fl = extract_lbp_features_scratch(lbp_l_inner)
                checks["lbp"] = {
                    "library": "skimage.feature.local_binary_pattern",
                    "test_patch_id": largest.patch_id,
                    "entropy_scratch": fs.lbp_entropy,
                    "entropy_library": fl.lbp_entropy,
                    "uniform_ratio_scratch": fs.lbp_uniform_ratio,
                    "uniform_ratio_library": fl.lbp_uniform_ratio,
                    "uniform_ratio_abs_diff": abs(fs.lbp_uniform_ratio - fl.lbp_uniform_ratio),
                }

    return checks


# ---------------------------------------------------------------------------
# Utilitas Statistik Aman terhadap NaN
# ---------------------------------------------------------------------------


def _safe_mean_std(arr: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    vals = arr[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def _safe_max(arr: np.ndarray, mask: np.ndarray) -> float:
    vals = arr[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.max(vals))


# ---------------------------------------------------------------------------
# Orchestrator Tahap 5 End-to-End
# ---------------------------------------------------------------------------


def run_feature_extraction_pipeline(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    method: str = "otsu",
    glcm_levels: int = 16,
    glcm_distances: Sequence[int] = (1,),
    glcm_angles_deg: Sequence[int] = (0, 45, 90, 135),
    texture_source: str = "ndvi_after",
    use_normalized_after: bool = True,
    run_sensitivity: bool = True,
    output_csv_path: Path | str | None = None,
) -> FeatureExtractionResult:
    """Menjalankan seluruh Tahap 5 (Feature Extraction) dari output Tahap 3 & 4.

    Parameter:
      - preprocessed: Hasil Tahap 3 (`PreprocessedPair`).
      - segmentation: Hasil Tahap 4 (`SegmentationResult`).
      - method: 'otsu' (default, metode utama) atau 'adaptive' (pembanding).
      - glcm_levels: Jumlah tingkat keabuan kuantisasi GLCM (default 16).
      - texture_source: Sumber kanal untuk ekstraksi tekstur GLCM & LBP:
          * 'ndvi_after' (default): menangkap kekasaran permukaan vegetasi vs tanah terbuka
          * 'brightness_after': luminans rata-rata (0.299*R + 0.587*G + 0.114*B)
          * 'loss_score': intensitas perubahan vegetasi
      - run_sensitivity: Jalankan uji sensitivitas Ng = (8, 16, 32) dan separabilitas kelas.
      - output_csv_path: Jika diberikan, simpan tabel fitur patch langsung ke file CSV.
    """
    method_key = method.strip().lower()
    if method_key == "otsu":
        labels = np.asarray(segmentation.otsu_labels, dtype=np.int32)
        clean_mask = np.asarray(segmentation.otsu_clean, dtype=bool)
        method_name = "Otsu (clean)"
    elif method_key == "adaptive":
        labels = np.asarray(segmentation.adaptive_labels, dtype=np.int32)
        clean_mask = np.asarray(segmentation.adaptive_clean, dtype=bool)
        method_name = "Adaptive (clean)"
    else:
        raise ValueError(f"Metode tidak dikenal: {method}. Pilih 'otsu' atau 'adaptive'.")

    dx_m, dy_m, pixel_area_m2 = extract_pixel_resolution_m(
        preprocessed.profile, fallback_pixel_area_m2=segmentation.pixel_area_m2
    )
    pixel_size_m = 0.5 * (dx_m + dy_m)

    b_after = (
        preprocessed.bands_after_norm
        if use_normalized_after
        else preprocessed.bands_after_raw
    )

    # Pilih citra sumber tekstur
    if texture_source == "ndvi_after":
        tex_img = np.asarray(segmentation.ndvi_after, dtype=np.float32)
        tex_vmin, tex_vmax = -0.2, 0.9
    elif texture_source == "brightness_after":
        tex_img = (
            0.299 * np.asarray(b_after["B04"], dtype=np.float32)
            + 0.587 * np.asarray(b_after["B03"], dtype=np.float32)
            + 0.114 * np.asarray(b_after["B02"], dtype=np.float32)
        )
        tex_vmin, tex_vmax = None, None
    elif texture_source == "loss_score":
        tex_img = np.asarray(segmentation.loss_score, dtype=np.float32)
        tex_vmin, tex_vmax = 0.0, 1.0
    else:
        raise ValueError(
            f"texture_source tidak dikenal: {texture_source}. Pilih 'ndvi_after', 'brightness_after', atau 'loss_score'."
        )

    # Kuantisasi tekstur untuk GLCM dan hitung peta LBP satu kali untuk seluruh AOI
    tex_quant = quantize_gray_levels_scratch(
        tex_img,
        levels=glcm_levels,
        valid_mask=segmentation.analysis_mask,
        vmin=tex_vmin,
        vmax=tex_vmax,
    )
    lbp_map = compute_lbp_scratch(tex_img)

    # Ekstrak bounding box semua patch dalam satu pass O(H*W)
    bboxes = compute_label_bboxes_scratch(labels)
    records: list[PatchFeatureRecord] = []

    for pid in sorted(bboxes.keys()):
        r0, c0, r1, c1 = bboxes[pid]
        sub_lbl = labels[r0:r1, c0:c1]
        sub_mask = sub_lbl == pid
        area_px = int(np.sum(sub_mask))
        if area_px == 0:
            continue

        # --- 1. Fitur Bentuk (FROM SCRATCH) ---
        area_m2 = area_px * pixel_area_m2
        area_ha = area_m2 / 10_000.0

        perim_px, perim_m = compute_perimeter_scratch(sub_mask, dx=dx_m, dy=dy_m)
        perim_km = perim_m / 1_000.0
        compactness = float(min(1.0, (4.0 * math.pi * area_m2) / (perim_m * perim_m))) if perim_m > 1e-9 else 0.0

        bbox_area_px = float((r1 - r0) * (c1 - c0))
        rectangularity = float(area_px / bbox_area_px) if bbox_area_px > 0.0 else 0.0

        hull_area_px = compute_convex_hull_area_pixels(sub_mask)
        solidity = float(min(1.0, area_px / hull_area_px)) if hull_area_px > 1e-9 else 1.0

        local_r, local_c = np.nonzero(sub_mask)
        moments = compute_shape_moments_scratch(local_r + r0, local_c + c0, pixel_size_m=pixel_size_m)
        obb_rect = float(min(1.0, area_px / moments["obb_area_px"])) if moments["obb_area_px"] > 0.0 else 0.0

        reg_class = classify_patch_regularity(
            compactness=compactness,
            obb_rectangularity=obb_rect,
            aspect_ratio=moments["aspect_ratio"],
            solidity=solidity,
        )
        size_class = classify_patch_size(area_ha)

        cx, cy, clon, clat = pixel_to_map_coords(
            moments["centroid_row"], moments["centroid_col"], preprocessed.profile
        )

        # --- 2. Fitur Spektral ---
        ndvi_b_mean, ndvi_b_std = _safe_mean_std(segmentation.ndvi_before[r0:r1, c0:c1], sub_mask)
        ndvi_a_mean, ndvi_a_std = _safe_mean_std(segmentation.ndvi_after[r0:r1, c0:c1], sub_mask)
        dndvi_mean, dndvi_std = _safe_mean_std(segmentation.delta_ndvi[r0:r1, c0:c1], sub_mask)
        ndwi_b_mean, _ = _safe_mean_std(segmentation.ndwi_before[r0:r1, c0:c1], sub_mask)
        ndwi_a_mean, _ = _safe_mean_std(segmentation.ndwi_after[r0:r1, c0:c1], sub_mask)
        dndwi_mean, _ = _safe_mean_std(segmentation.delta_ndwi[r0:r1, c0:c1], sub_mask)
        loss_mean, _ = _safe_mean_std(segmentation.loss_score[r0:r1, c0:c1], sub_mask)
        loss_max = _safe_max(segmentation.loss_score[r0:r1, c0:c1], sub_mask)

        b02_mean, _ = _safe_mean_std(b_after["B02"][r0:r1, c0:c1], sub_mask) if "B02" in b_after else (float("nan"), 0.0)
        b03_mean, _ = _safe_mean_std(b_after["B03"][r0:r1, c0:c1], sub_mask) if "B03" in b_after else (float("nan"), 0.0)
        b04_mean, _ = _safe_mean_std(b_after["B04"][r0:r1, c0:c1], sub_mask) if "B04" in b_after else (float("nan"), 0.0)
        b08_mean, _ = _safe_mean_std(b_after["B08"][r0:r1, c0:c1], sub_mask) if "B08" in b_after else (float("nan"), 0.0)

        # --- 3. Fitur Tekstur (GLCM & LBP — FROM SCRATCH) ---
        sub_q = tex_quant[r0:r1, c0:c1]
        glcm_mat = compute_glcm_scratch(
            sub_q,
            levels=glcm_levels,
            distances=glcm_distances,
            angles_deg=glcm_angles_deg,
            mask=sub_mask,
            symmetric=True,
            normed=True,
        )
        glcm_feat = extract_glcm_features_scratch(glcm_mat)

        sub_lbp = lbp_map[r0:r1, c0:c1]
        lbp_feat = extract_lbp_features_scratch(sub_lbp, mask=sub_mask)

        records.append(
            PatchFeatureRecord(
                patch_id=int(pid),
                area_px=area_px,
                area_m2=float(area_m2),
                area_ha=float(area_ha),
                perimeter_px=float(perim_px),
                perimeter_m=float(perim_m),
                perimeter_km=float(perim_km),
                compactness=float(compactness),
                rectangularity=float(rectangularity),
                obb_rectangularity=float(obb_rect),
                solidity=float(solidity),
                eccentricity=float(moments["eccentricity"]),
                major_axis_m=float(moments["major_axis_m"]),
                minor_axis_m=float(moments["minor_axis_m"]),
                aspect_ratio=float(moments["aspect_ratio"]),
                orientation_deg=float(moments["orientation_deg"]),
                regularity_class=reg_class,
                size_class=size_class,
                centroid_row=float(moments["centroid_row"]),
                centroid_col=float(moments["centroid_col"]),
                centroid_x=cx,
                centroid_y=cy,
                centroid_lon=clon,
                centroid_lat=clat,
                bbox_r0=int(r0),
                bbox_c0=int(c0),
                bbox_r1=int(r1),
                bbox_c1=int(c1),
                ndvi_before_mean=ndvi_b_mean,
                ndvi_before_std=ndvi_b_std,
                ndvi_after_mean=ndvi_a_mean,
                ndvi_after_std=ndvi_a_std,
                delta_ndvi_mean=dndvi_mean,
                delta_ndvi_std=dndvi_std,
                ndwi_before_mean=ndwi_b_mean,
                ndwi_after_mean=ndwi_a_mean,
                delta_ndwi_mean=dndwi_mean,
                loss_score_mean=loss_mean,
                loss_score_max=loss_max,
                b02_after_mean=b02_mean,
                b03_after_mean=b03_mean,
                b04_after_mean=b04_mean,
                b08_after_mean=b08_mean,
                glcm_contrast=glcm_feat.contrast,
                glcm_dissimilarity=glcm_feat.dissimilarity,
                glcm_homogeneity=glcm_feat.homogeneity,
                glcm_energy=glcm_feat.energy,
                glcm_asm=glcm_feat.asm,
                glcm_correlation=glcm_feat.correlation,
                glcm_entropy=glcm_feat.entropy,
                lbp_mean=lbp_feat.lbp_mean,
                lbp_std=lbp_feat.lbp_std,
                lbp_entropy=lbp_feat.lbp_entropy,
                lbp_uniform_ratio=lbp_feat.lbp_uniform_ratio,
            )
        )

    # Urutkan rekaman dari patch terluas ke terkecil agar mudah dibaca pada laporan
    records.sort(key=lambda r: r.area_ha, reverse=True)

    # Validasi silang terhadap scikit-image
    library_checks = validate_features_against_library(
        labels=labels,
        texture_quantized=tex_quant,
        texture_image=tex_img,
        records=records,
        glcm_levels=glcm_levels,
    )

    # Uji sensitivitas GLCM & separabilitas fitur Cleared vs Intact Vegetation
    intact_veg_mask = (
        segmentation.analysis_mask
        & (~clean_mask)
        & (segmentation.ndvi_before >= 0.40)
        & (segmentation.ndvi_after >= 0.40)
    )
    sensitivity_glcm: list[dict[str, Any]] = []
    class_separability: list[dict[str, Any]] = []
    if run_sensitivity and np.any(clean_mask) and np.any(intact_veg_mask):
        sensitivity_glcm = run_glcm_sensitivity_analysis(
            texture_image=tex_img,
            cleared_mask=clean_mask,
            intact_mask=intact_veg_mask,
            valid_mask=segmentation.analysis_mask,
            levels_list=(8, 16, 32),
        )
        feature_maps: dict[str, np.ndarray] = {
            "NDVI_after": segmentation.ndvi_after,
            "Delta_NDVI": segmentation.delta_ndvi,
            "Loss_Score": segmentation.loss_score,
            "NDWI_after": segmentation.ndwi_after,
            "Delta_NDWI": segmentation.delta_ndwi,
            "LBP_code": lbp_map.astype(np.float32),
        }
        for bname in ("B02", "B03", "B04", "B08"):
            if bname in b_after:
                feature_maps[f"{bname}_after"] = b_after[bname]
        class_separability = compute_class_separability(
            feature_maps=feature_maps,
            cleared_mask=clean_mask,
            intact_mask=intact_veg_mask,
        )

    result = FeatureExtractionResult(
        method_name=method_name,
        pixel_size_m=float(pixel_size_m),
        pixel_area_m2=float(pixel_area_m2),
        n_patches=len(records),
        records=records,
        glcm_levels=int(glcm_levels),
        glcm_distances=tuple(int(d) for d in glcm_distances),
        glcm_angles_deg=tuple(int(a) for a in glcm_angles_deg),
        texture_source_name=texture_source,
        texture_image=tex_img,
        lbp_map=lbp_map,
        library_checks=library_checks,
        sensitivity_glcm=sensitivity_glcm,
        class_separability=class_separability,
    )

    if output_csv_path is not None:
        _save_records_csv(records, Path(output_csv_path))

    return result


def _save_records_csv(records: Sequence[PatchFeatureRecord], path: Path) -> None:
    """Menyimpan daftar `PatchFeatureRecord` ke CSV tanpa bergantung wajib pada pandas."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = list(records[0].to_dict().keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_dict())


if __name__ == "__main__":
    print("Modul Tahap 5 (src/features.py) siap digunakan.")
    print("Fungsi utama: run_feature_extraction_pipeline(preprocessed, segmentation)")
