"""Tahap 6: Representation & Description (Merauke Food Estate — Wanam)

Modul ini mengimplementasikan tahapan representasi batas objek, deskripsi bentuk,
penyusunan tabel atribut dalam satuan fisik (ha, km, m), ekspor vektor GeoJSON,
serta visualisasi peta hasil kartografis di atas citra satelit Sentinel-2:
  1. Ekstraksi Kontur Luar — Moore-Neighbor Tracing (Jacob's Stopping Criterion)
     ditulis FROM SCRATCH dan divalidasi terhadap OpenCV / scikit-image.
  2. Freeman 8-Direction Chain Code & First Difference (invarian rotasi) — FROM SCRATCH.
  3. Boundary Signature (jarak radial terhadap centroid) — FROM SCRATCH.
  4. Complex Coordinate Fourier Descriptors (invarian translasi, skala, rotasi)
     beserta rekonstruksi bentuk multi-harmonik (M = 4, 8, 16, 32) — FROM SCRATCH.
  5. Tabel Atribut dalam Satuan Fisik (ha, m2, m, km) & Ringkasan Agregat AOI.
  6. Ekspor Poligon Patch ke GeoJSON (EPSG:4326) siap muat QGIS / WebGIS.
  7. Visualisasi Peta Hasil di atas citra True Color Sentinel-2 lengkap dengan
     legenda, scale bar fisik (km), panah utara (North Arrow), koordinat, dan
     atribusi wajib Copernicus Sentinel.

Ditulis oleh: Anggota 3 (Ekstraksi Fitur, Representasi & Dokumentasi)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    from skimage.measure import find_contours as sk_find_contours
except ImportError:  # pragma: no cover
    sk_find_contours = None  # type: ignore[assignment]

try:
    from rasterio.warp import transform as rio_transform_coords
except ImportError:  # pragma: no cover
    rio_transform_coords = None  # type: ignore[assignment]

try:
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:  # pragma: no cover
    mpatches = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    Line2D = None  # type: ignore[assignment]

from src.features import (
    FeatureExtractionResult,
    PatchFeatureRecord,
    SIZE_CLASS_BINS,
    extract_pixel_resolution_m,
)
from src.preprocessing import PreprocessedPair
from src.segmentation import SegmentationResult


# ---------------------------------------------------------------------------
# Konstanta Freeman 8-Direction Chain Code (Konvensi Gonzalez & Woods)
# ---------------------------------------------------------------------------

# Mapping offset (dr, dc) -> kode Freeman 0..7
#   3  2  1
#   4  P  0
#   5  6  7
FREEMAN_OFFSET_TO_CODE: dict[tuple[int, int], int] = {
    (0, 1): 0,    # Timur
    (-1, 1): 1,   # Timur Laut
    (-1, 0): 2,   # Utara
    (-1, -1): 3,  # Barat Laut
    (0, -1): 4,   # Barat
    (1, -1): 5,   # Barat Daya
    (1, 0): 6,    # Selatan
    (1, 1): 7,    # Tenggara
}

FREEMAN_CODE_TO_OFFSET: dict[int, tuple[int, int]] = {
    code: offset for offset, code in FREEMAN_OFFSET_TO_CODE.items()
}

# Urutan pencarian tetangga Moore searah jarum jam (8-tetangga):
# Barat -> Barat Laut -> Utara -> Timur Laut -> Timur -> Tenggara -> Selatan -> Barat Daya
MOORE_CLOCKWISE: tuple[tuple[int, int], ...] = (
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
)

COPERNICUS_ATTRIBUTION: str = "Contains modified Copernicus Sentinel data 2024–2026 (ESA / Copernicus Data Space Ecosystem)"


# ---------------------------------------------------------------------------
# Struktur Data Tahap 6
# ---------------------------------------------------------------------------


@dataclass
class ContourDescriptor:
    """Representasi kontur, Freeman Chain Code, Signature, dan Fourier Descriptor."""

    patch_id: int
    contour_global: np.ndarray            # (K, 2) koordinat (row, col) global citra
    chain_code: np.ndarray                # (K,) kode Freeman 0..7
    first_difference: np.ndarray          # (K,) selisih siklik mod 8 (invarian rotasi)
    chain_length_px: float
    chain_length_m: float
    chain_length_km: float
    direction_histogram: np.ndarray       # (8,) proporsi tiap arah Freeman 0..7
    orthogonal_ratio: float               # proporsi langkah genap {0, 2, 4, 6}
    signature_angles_deg: np.ndarray      # (N_sig,) sudut sampel [0, 360)
    signature_radii_norm: np.ndarray      # (N_sig,) jarak radial ternormalisasi
    radial_cv: float                      # koefisien variasi radius (std / mean)
    fourier_fft: np.ndarray               # spektrum FFT kompleks untuk rekonstruksi
    fourier_magnitudes_norm: np.ndarray   # |Z(u)| / |Z(1)| untuk harmonik u=1..H
    fd_low_freq_energy_ratio: float       # fraksi energi pada harmonik rendah
    fd_recon_rmse_8_m: float              # galat rekonstruksi (m) dengan 8 harmonik
    fd_recon_rmse_16_m: float             # galat rekonstruksi (m) dengan 16 harmonik
    centroid_row: float
    centroid_col: float


@dataclass
class RepresentationResult:
    """Kumpulan lengkap output Tahap 6 (Representation & Description)."""

    method_name: str
    descriptors: dict[int, ContourDescriptor]
    attribute_rows: list[dict[str, Any]]
    aoi_summary: dict[str, Any]
    size_distribution: list[dict[str, Any]]
    regularity_distribution: list[dict[str, Any]]
    library_checks: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 6.1 Algoritma Core #3 (FROM SCRATCH): Moore-Neighbor Tracing & Chain Code
# ---------------------------------------------------------------------------


def trace_outer_contour_scratch(
    binary_patch: np.ndarray,
    row_offset: int = 0,
    col_offset: int = 0,
) -> np.ndarray:
    """Mengekstrak kontur luar objek biner dari scratch (Moore-Neighbor Tracing).

    Algoritma (Gonzalez & Woods; Jacob's Stopping Criterion):
      1. Beri padding nol 1 piksel di semua sisi agar tidak ada akses keluar batas.
      2. Cari piksel objek pertama `s = (r0, c0)` dalam urutan pemindaian baris
         (atas ke bawah, kiri ke kanan). Dijamin piksel di kirinya `(r0, c0 - 1)`
         adalah background (0), sehingga menjadi titik backtrack awal `b`.
      3. Dari piksel batas aktif `p`, pindai 8 tetangga Moore searah jarum jam
         dimulai tepat setelah titik backtrack `b` hingga menemukan piksel objek
         berikutnya `p_next`, dengan tetangga nol tepat sebelumnya sebagai `b_next`.
      4. Ulangi hingga kembali ke titik awal `s` melalui arah backtrack awal yang
         sama (Jacob's stopping criterion), atau batas iterasi aman tercapai.

    Mengembalikan:
        Array int32 berbentuk (K, 2) berisi koordinat (row, col) global berurutan.
    """
    mask = np.asarray(binary_patch, dtype=bool)
    if not np.any(mask):
        return np.empty((0, 2), dtype=np.int32)

    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)

    # Cari titik awal s (baris terkecil, lalu kolom terkecil)
    nz_r, nz_c = np.nonzero(padded)
    start_r, start_c = int(nz_r[0]), int(nz_c[0])
    start = (start_r, start_c)
    init_backtrack = (start_r, start_c - 1)  # Dijamin background (0)

    # Cek apakah piksel terisolasi (tidak punya satupun tetangga objek 8-arah)
    has_neighbor = False
    for dr, dc in MOORE_CLOCKWISE:
        if padded[start_r + dr, start_c + dc]:
            has_neighbor = True
            break
    if not has_neighbor:
        return np.array([[start_r - 1 + row_offset, start_c - 1 + col_offset]], dtype=np.int32)

    # Map cepat dari offset tetangga ke indeks MOORE_CLOCKWISE
    offset_to_idx = {off: idx for idx, off in enumerate(MOORE_CLOCKWISE)}

    contour: list[tuple[int, int]] = [start]
    curr = start
    backtrack = init_backtrack

    # Batas iterasi aman: sebuah kontur pada N piksel tidak pernah melebihi 8*N langkah
    max_steps = int(np.sum(mask)) * 8 + 16
    for _ in range(max_steps):
        rel_b = (backtrack[0] - curr[0], backtrack[1] - curr[1])
        b_idx = offset_to_idx[rel_b]

        next_pixel: tuple[int, int] | None = None
        next_backtrack = backtrack

        # Telusuri 8 tetangga searah jarum jam dimulai setelah posisi backtrack
        prev_cand = backtrack
        for step in range(1, 9):
            cand_off = MOORE_CLOCKWISE[(b_idx + step) % 8]
            cand = (curr[0] + cand_off[0], curr[1] + cand_off[1])
            if padded[cand[0], cand[1]]:
                next_pixel = cand
                next_backtrack = prev_cand
                break
            prev_cand = cand

        if next_pixel is None:
            break

        # Jacob's stopping criterion: kembali ke start dari arah backtrack awal
        if next_pixel == start and next_backtrack == init_backtrack:
            break

        # Cegah duplikasi beruntun pada ujung tipis selebar 1 piksel
        contour.append(next_pixel)
        curr = next_pixel
        backtrack = next_backtrack

        # Pengaman tambahan jika kembali ke start setelah menyelesaikan siklus penuh
        if curr == start and len(contour) > 2:
            # Cek apakah tetangga berikutnya sudah sama dengan titik kedua
            rel_chk = (backtrack[0] - curr[0], backtrack[1] - curr[1])
            chk_idx = offset_to_idx[rel_chk]
            for step in range(1, 9):
                off = MOORE_CLOCKWISE[(chk_idx + step) % 8]
                cand = (curr[0] + off[0], curr[1] + off[1])
                if padded[cand[0], cand[1]]:
                    if cand == contour[1]:
                        contour.pop()  # hapus duplikasi titik start
                        return _contour_to_global_array(contour, row_offset, col_offset)
                    break

    return _contour_to_global_array(contour, row_offset, col_offset)


def _contour_to_global_array(
    padded_contour: Sequence[tuple[int, int]],
    row_offset: int,
    col_offset: int,
) -> np.ndarray:
    arr = np.asarray(padded_contour, dtype=np.int32)
    arr[:, 0] = arr[:, 0] - 1 + int(row_offset)
    arr[:, 1] = arr[:, 1] - 1 + int(col_offset)
    return arr


def freeman_chain_code_scratch(
    contour: np.ndarray,
    dx_m: float = 10.0,
    dy_m: float = 10.0,
) -> dict[str, Any]:
    """Menghitung Freeman 8-Direction Chain Code & First Difference dari scratch.

    Konvensi arah:
      0: Timur (0, +1)       | 4: Barat (0, -1)
      1: Timur Laut (-1, +1) | 5: Barat Daya (+1, -1)
      2: Utara (-1, 0)       | 6: Selatan (+1, 0)
      3: Barat Laut (-1, -1) | 7: Tenggara (+1, +1)

    First Difference:
      d_k = (c_{(k+1) mod K} - c_k) mod 8
      Bersifat invarian terhadap rotasi kelipatan 45 derajat.
    """
    pts = np.asarray(contour, dtype=np.int32)
    n = pts.shape[0]
    if n < 2:
        return {
            "chain_code": np.empty(0, dtype=np.int8),
            "first_difference": np.empty(0, dtype=np.int8),
            "chain_length_px": 0.0,
            "chain_length_m": 0.0,
            "chain_length_km": 0.0,
            "direction_histogram": np.zeros(8, dtype=np.float64),
            "orthogonal_ratio": 0.0,
        }

    # Hitung langkah siklik dari p_k -> p_{(k+1) mod n}
    next_pts = np.roll(pts, -1, axis=0)
    diffs = next_pts - pts

    codes: list[int] = []
    len_px = 0.0
    len_m = 0.0
    diag_px = math.sqrt(2.0)
    diag_m = math.hypot(dx_m, dy_m)

    for dr, dc in diffs:
        dr_i, dc_i = int(dr), int(dc)
        if dr_i == 0 and dc_i == 0:
            continue
        # Jika loncatan > 1 piksel (jarang), pecah menjadi langkah satuan
        step_r = 0 if dr_i == 0 else (1 if dr_i > 0 else -1)
        step_c = 0 if dc_i == 0 else (1 if dc_i > 0 else -1)
        code = FREEMAN_OFFSET_TO_CODE.get((step_r, step_c))
        if code is None:
            continue
        codes.append(code)
        if code in (0, 4):
            len_px += 1.0
            len_m += dx_m
        elif code in (2, 6):
            len_px += 1.0
            len_m += dy_m
        else:
            len_px += diag_px
            len_m += diag_m

    code_arr = np.asarray(codes, dtype=np.int8)
    if code_arr.size == 0:
        first_diff = np.empty(0, dtype=np.int8)
        hist = np.zeros(8, dtype=np.float64)
        ortho_ratio = 0.0
    else:
        first_diff = ((np.roll(code_arr, -1) - code_arr) % 8).astype(np.int8)
        counts = np.bincount(code_arr.astype(np.int32), minlength=8).astype(np.float64)
        hist = counts / float(code_arr.size)
        ortho_ratio = float(hist[0] + hist[2] + hist[4] + hist[6])

    return {
        "chain_code": code_arr,
        "first_difference": first_diff,
        "chain_length_px": float(len_px),
        "chain_length_m": float(len_m),
        "chain_length_km": float(len_m / 1_000.0),
        "direction_histogram": hist,
        "orthogonal_ratio": ortho_ratio,
    }


def extract_contour_library(binary_patch: np.ndarray) -> dict[str, Any] | None:
    """Pembanding ekstraksi kontur luar menggunakan OpenCV atau scikit-image."""
    mask_u8 = np.asarray(binary_patch, dtype=np.uint8)
    if not np.any(mask_u8):
        return None

    if cv2 is not None:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        perim_cv = float(cv2.arcLength(largest, closed=True))
        pts = largest[:, 0, :]  # (x, y) -> konversi ke (row, col)
        contour_rc = np.column_stack([pts[:, 1], pts[:, 0]]).astype(np.int32)
        return {
            "library": "cv2.findContours",
            "contour": contour_rc,
            "n_points": int(contour_rc.shape[0]),
            "perimeter_px": perim_cv,
        }

    if sk_find_contours is not None:
        padded = np.pad(mask_u8.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
        contours = sk_find_contours(padded, level=0.5)
        if not contours:
            return None
        largest = max(contours, key=len) - 1.0
        diffs = np.diff(largest, axis=0)
        perim_sk = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        return {
            "library": "skimage.measure.find_contours",
            "contour": largest,
            "n_points": int(largest.shape[0]),
            "perimeter_px": perim_sk,
        }

    return None


# ---------------------------------------------------------------------------
# 6.2 Boundary Signature & Fourier Descriptors (FROM SCRATCH)
# ---------------------------------------------------------------------------


def resample_contour_uniform(contour: np.ndarray, n_samples: int = 128) -> np.ndarray:
    """Melakukan resampling kontur tertutup menjadi `n_samples` titik berjarak busur seragam."""
    pts = np.asarray(contour, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts, n_samples, axis=0) if pts.shape[0] == 1 else np.zeros((n_samples, 2))

    # Tutup kurva dengan menambahkan titik awal di akhir
    closed = np.vstack([pts, pts[0:1]])
    seg_lens = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])
    if total_len <= 1e-12:
        return np.repeat(pts[0:1], n_samples, axis=0)

    target_s = np.linspace(0.0, total_len, n_samples, endpoint=False)
    r_interp = np.interp(target_s, cum_len, closed[:, 0])
    c_interp = np.interp(target_s, cum_len, closed[:, 1])
    return np.column_stack([r_interp, c_interp])


def compute_boundary_signature_scratch(
    contour: np.ndarray,
    centroid_row: float,
    centroid_col: float,
    n_samples: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Menghitung Centroid-Distance Boundary Signature r(s) secara seragam (from scratch).

    Signature mengukur jarak setiap titik batas terhadap centroid objek,
    dinormalisasi oleh jarak rata-ratanya agar invarian terhadap skala.
    Untuk bentuk persegi/persegi panjang yang beraturan, kurva signature
    menampilkan 4 puncak periodik (sudut) dan 4 lembah (titik tengah sisi).

    Mengembalikan:
        (angles_deg, radii_norm, radial_cv)
    """
    sampled = resample_contour_uniform(contour, n_samples=n_samples)
    dr = sampled[:, 0] - float(centroid_row)
    dc = sampled[:, 1] - float(centroid_col)
    radii = np.hypot(dr, dc)
    mean_r = float(np.mean(radii))
    if mean_r > 1e-12:
        radii_norm = radii / mean_r
        radial_cv = float(np.std(radii) / mean_r)
    else:
        radii_norm = np.ones(n_samples, dtype=np.float64)
        radial_cv = 0.0

    # Parameter progres sepanjang batas [0, 360) derajat agar plot terurut halus
    angles_deg = np.linspace(0.0, 360.0, n_samples, endpoint=False)
    return angles_deg, radii_norm, radial_cv


def compute_fourier_descriptors_scratch(
    contour: np.ndarray,
    centroid_row: float,
    centroid_col: float,
    n_samples: int = 128,
    n_harmonics: int = 32,
    pixel_size_m: float = 10.0,
) -> dict[str, Any]:
    """Menghitung Complex Coordinate Fourier Descriptors dari scratch.

    Definisi (Gonzalez & Woods, Bab Representasi & Deskripsi):
      1. Resampling kontur menjadi N titik seragam (pangkat dua, default N=128).
      2. Representasi bilangan kompleks berpusat pada centroid (invarian translasi):
            z(k) = (c_k - c_bar) + j * (r_k - r_bar),  k = 0, ..., N-1
      3. Transformasi Fourier Diskret:
            Z(u) = sum_{k=0}^{N-1} z(k) * exp(-j * 2*pi * u * k / N)
      4. Normalisasi invarian skala, rotasi, dan titik awal:
            FD(u) = |Z(u)| / scale, dengan scale = max(|Z(1)|, |Z(N-1)|)
      5. Rekonstruksi kontur dengan M harmonik terendah (positif & negatif)
         serta pengukuran galat rekonstruksi RMSE (meter).
    """
    sampled = resample_contour_uniform(contour, n_samples=n_samples)
    z = (sampled[:, 1] - float(centroid_col)) + 1j * (sampled[:, 0] - float(centroid_row))
    fft_coeffs = np.fft.fft(z)
    mags = np.abs(fft_coeffs)

    # Harmonik fundamental (frekuensi +1 atau -1 bergantung arah penelusuran CW/CCW)
    fund_mag = max(float(mags[1]), float(mags[-1]), 1e-12)

    # Kumpulkan pasangan harmonik rendah k = 1..n_harmonics (ambil energi total +k & -k)
    max_h = min(n_harmonics, n_samples // 2 - 1)
    harm_mags = np.zeros(max_h, dtype=np.float64)
    for k in range(1, max_h + 1):
        harm_mags[k - 1] = math.hypot(float(mags[k]), float(mags[-k])) / fund_mag

    # Energi spektral total (tanpa komponen DC u=0)
    ac_energy = float(np.sum(mags[1:] ** 2))
    low_k = min(16, max_h)
    if ac_energy > 1e-12:
        low_energy = float(
            np.sum(mags[1 : low_k + 1] ** 2) + np.sum(mags[-low_k:] ** 2)
        )
        low_freq_energy_ratio = float(min(1.0, low_energy / ac_energy))
    else:
        low_freq_energy_ratio = 1.0

    # Hitung galat rekonstruksi (meter) untuk M=8 dan M=16 harmonik
    rmse_8_m = _fourier_reconstruction_rmse_m(
        sampled, fft_coeffs, n_keep=8, centroid_row=centroid_row, centroid_col=centroid_col, pixel_size_m=pixel_size_m
    )
    rmse_16_m = _fourier_reconstruction_rmse_m(
        sampled, fft_coeffs, n_keep=16, centroid_row=centroid_row, centroid_col=centroid_col, pixel_size_m=pixel_size_m
    )

    return {
        "sampled_contour": sampled,
        "fft_coeffs": fft_coeffs,
        "magnitudes_norm": harm_mags,
        "low_freq_energy_ratio": low_freq_energy_ratio,
        "recon_rmse_8_m": rmse_8_m,
        "recon_rmse_16_m": rmse_16_m,
    }


def reconstruct_contour_from_fourier(
    fft_coeffs: np.ndarray,
    n_keep: int,
    centroid_row: float,
    centroid_col: float,
) -> np.ndarray:
    """Merekonstruksi kontur tertutup (N, 2) dari `n_keep` harmonik Fourier terendah."""
    n = len(fft_coeffs)
    filtered = np.zeros(n, dtype=np.complex128)
    k = min(max(int(n_keep), 1), n // 2 - 1)
    filtered[0] = fft_coeffs[0]
    filtered[1 : k + 1] = fft_coeffs[1 : k + 1]
    filtered[-k:] = fft_coeffs[-k:]
    z_rec = np.fft.ifft(filtered)
    rows = np.imag(z_rec) + float(centroid_row)
    cols = np.real(z_rec) + float(centroid_col)
    return np.column_stack([rows, cols])


def _fourier_reconstruction_rmse_m(
    sampled_contour: np.ndarray,
    fft_coeffs: np.ndarray,
    n_keep: int,
    centroid_row: float,
    centroid_col: float,
    pixel_size_m: float,
) -> float:
    rec = reconstruct_contour_from_fourier(fft_coeffs, n_keep, centroid_row, centroid_col)
    err_px = np.hypot(sampled_contour[:, 0] - rec[:, 0], sampled_contour[:, 1] - rec[:, 1])
    return float(math.sqrt(float(np.mean(err_px ** 2))) * pixel_size_m)


# ---------------------------------------------------------------------------
# 6.3 Validasi Silang Kontur Terhadap Library (OpenCV / scikit-image)
# ---------------------------------------------------------------------------


def validate_contours_against_library(
    labels: np.ndarray,
    records: Sequence[PatchFeatureRecord],
    descriptors: Mapping[int, ContourDescriptor],
    top_n: int = 10,
) -> dict[str, Any]:
    """Membandingkan kontur Moore-Neighbor from scratch dengan OpenCV / scikit-image."""
    if not records or (cv2 is None and sk_find_contours is None):
        return {}

    sample_recs = list(records[: min(top_n, len(records))])
    perim_rel_diffs: list[float] = []
    point_count_ratios: list[float] = []
    lib_name = ""

    for rec in sample_recs:
        desc = descriptors.get(rec.patch_id)
        if desc is None:
            continue
        sub_mask = labels[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1] == rec.patch_id
        lib_out = extract_contour_library(sub_mask)
        if lib_out is None:
            continue
        lib_name = str(lib_out["library"])
        lib_perim = float(lib_out["perimeter_px"])
        if lib_perim > 1e-6:
            perim_rel_diffs.append(abs(desc.chain_length_px - lib_perim) / lib_perim * 100.0)
        if lib_out["n_points"] > 0:
            point_count_ratios.append(len(desc.contour_global) / float(lib_out["n_points"]))

    if not perim_rel_diffs:
        return {}

    return {
        "library": lib_name,
        "n_patches_compared": len(perim_rel_diffs),
        "mean_perimeter_rel_diff_pct": float(np.mean(perim_rel_diffs)),
        "max_perimeter_rel_diff_pct": float(np.max(perim_rel_diffs)),
        "mean_point_count_ratio": float(np.mean(point_count_ratios)) if point_count_ratios else 1.0,
    }


# ---------------------------------------------------------------------------
# 6.4 Tabel Atribut Satuan Fisik (ha, km, m), Ringkasan AOI & Ekspor GeoJSON
# ---------------------------------------------------------------------------


def build_physical_attribute_table(
    feature_result: FeatureExtractionResult,
    descriptors: Mapping[int, ContourDescriptor],
) -> list[dict[str, Any]]:
    """Menyusun tabel atribut lengkap per patch dalam satuan fisik (ha, m2, m, km)."""
    rows: list[dict[str, Any]] = []
    for rec in feature_result.records:
        row = rec.to_dict()
        desc = descriptors.get(rec.patch_id)
        if desc is not None:
            row["contour_n_points"] = int(len(desc.contour_global))
            row["chain_code_len"] = int(len(desc.chain_code))
            row["chain_perimeter_m"] = float(desc.chain_length_m)
            row["chain_perimeter_km"] = float(desc.chain_length_km)
            row["orthogonal_ratio"] = float(desc.orthogonal_ratio)
            row["radial_cv"] = float(desc.radial_cv)
            row["fd_low_freq_energy_ratio"] = float(desc.fd_low_freq_energy_ratio)
            row["fd_recon_rmse_8_m"] = float(desc.fd_recon_rmse_8_m)
            row["fd_recon_rmse_16_m"] = float(desc.fd_recon_rmse_16_m)
            # Cuplikan 20 kode rantai pertama agar terbaca ringkas di tabel laporan
            preview_codes = "".join(str(int(c)) for c in desc.chain_code[:20])
            row["chain_code_preview"] = preview_codes + ("..." if len(desc.chain_code) > 20 else "")
        else:
            row["contour_n_points"] = 0
            row["chain_code_len"] = 0
            row["chain_perimeter_m"] = 0.0
            row["chain_perimeter_km"] = 0.0
            row["orthogonal_ratio"] = 0.0
            row["radial_cv"] = 0.0
            row["fd_low_freq_energy_ratio"] = 0.0
            row["fd_recon_rmse_8_m"] = 0.0
            row["fd_recon_rmse_16_m"] = 0.0
            row["chain_code_preview"] = ""
        rows.append(row)
    return rows


def build_aoi_summaries(
    feature_result: FeatureExtractionResult,
    descriptors: Mapping[int, ContourDescriptor],
    analysis_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Menyusun ringkasan agregat AOI, distribusi kelas ukuran, dan distribusi keteraturan."""
    recs = feature_result.records
    total_area_ha = float(sum(r.area_ha for r in recs))
    total_area_km2 = total_area_ha / 100.0
    total_perim_km = float(sum(r.perimeter_km for r in recs))

    valid_area_ha = (
        float(np.sum(analysis_mask) * feature_result.pixel_area_m2 / 10_000.0)
        if analysis_mask is not None
        else float("nan")
    )
    cleared_pct_of_valid = (
        (total_area_ha / valid_area_ha * 100.0)
        if (np.isfinite(valid_area_ha) and valid_area_ha > 0.0)
        else float("nan")
    )

    areas = np.array([r.area_ha for r in recs], dtype=np.float64) if recs else np.array([0.0])
    comps = np.array([r.compactness for r in recs], dtype=np.float64) if recs else np.array([0.0])
    obb_rects = np.array([r.obb_rectangularity for r in recs], dtype=np.float64) if recs else np.array([0.0])
    solids = np.array([r.solidity for r in recs], dtype=np.float64) if recs else np.array([0.0])
    eccs = np.array([r.eccentricity for r in recs], dtype=np.float64) if recs else np.array([0.0])
    orthos = np.array(
        [descriptors[r.patch_id].orthogonal_ratio for r in recs if r.patch_id in descriptors],
        dtype=np.float64,
    )

    # Bobot rata-rata berdasarkan luas (area-weighted) lebih mencerminkan dominasi spasial petak besar
    weights = areas / total_area_ha if total_area_ha > 0.0 else np.ones_like(areas) / max(len(areas), 1)

    aoi_summary: dict[str, Any] = {
        "method": feature_result.method_name,
        "pixel_size_m": feature_result.pixel_size_m,
        "pixel_area_m2": feature_result.pixel_area_m2,
        "n_patches": len(recs),
        "total_cleared_area_ha": total_area_ha,
        "total_cleared_area_km2": total_area_km2,
        "valid_analysis_area_ha": valid_area_ha,
        "cleared_percent_of_valid_aoi": cleared_pct_of_valid,
        "total_perimeter_km": total_perim_km,
        "mean_patch_area_ha": float(np.mean(areas)) if recs else 0.0,
        "median_patch_area_ha": float(np.median(areas)) if recs else 0.0,
        "largest_patch_area_ha": float(np.max(areas)) if recs else 0.0,
        "smallest_patch_area_ha": float(np.min(areas)) if recs else 0.0,
        "mean_compactness": float(np.mean(comps)) if recs else 0.0,
        "area_weighted_compactness": float(np.sum(comps * weights)) if recs else 0.0,
        "mean_obb_rectangularity": float(np.mean(obb_rects)) if recs else 0.0,
        "area_weighted_obb_rectangularity": float(np.sum(obb_rects * weights)) if recs else 0.0,
        "mean_solidity": float(np.mean(solids)) if recs else 0.0,
        "mean_eccentricity": float(np.mean(eccs)) if recs else 0.0,
        "mean_orthogonal_ratio": float(np.mean(orthos)) if orthos.size > 0 else 0.0,
    }

    # Distribusi kelas ukuran (ha)
    size_dist: list[dict[str, Any]] = []
    for _, _, label in SIZE_CLASS_BINS:
        sub = [r for r in recs if r.size_class == label]
        sub_ha = float(sum(r.area_ha for r in sub))
        size_dist.append(
            {
                "size_class": label,
                "n_patches": len(sub),
                "patch_pct": (len(sub) / len(recs) * 100.0) if recs else 0.0,
                "total_area_ha": sub_ha,
                "total_area_km2": sub_ha / 100.0,
                "area_pct": (sub_ha / total_area_ha * 100.0) if total_area_ha > 0.0 else 0.0,
                "mean_compactness": float(np.mean([r.compactness for r in sub])) if sub else float("nan"),
                "mean_obb_rectangularity": float(np.mean([r.obb_rectangularity for r in sub])) if sub else float("nan"),
            }
        )

    # Distribusi kelas keteraturan bentuk
    reg_order = [
        "Beraturan (Blok Geometris)",
        "Semi-Beraturan",
        "Koridor / Memanjang",
        "Tidak Beraturan / Fragmentasi",
    ]
    reg_dist: list[dict[str, Any]] = []
    for label in reg_order:
        sub = [r for r in recs if r.regularity_class == label]
        sub_ha = float(sum(r.area_ha for r in sub))
        reg_dist.append(
            {
                "regularity_class": label,
                "n_patches": len(sub),
                "patch_pct": (len(sub) / len(recs) * 100.0) if recs else 0.0,
                "total_area_ha": sub_ha,
                "total_area_km2": sub_ha / 100.0,
                "area_pct": (sub_ha / total_area_ha * 100.0) if total_area_ha > 0.0 else 0.0,
                "mean_area_ha": (sub_ha / len(sub)) if sub else 0.0,
                "mean_compactness": float(np.mean([r.compactness for r in sub])) if sub else float("nan"),
                "mean_obb_rectangularity": float(np.mean([r.obb_rectangularity for r in sub])) if sub else float("nan"),
            }
        )

    return aoi_summary, size_dist, reg_dist


def export_patches_geojson(
    feature_result: FeatureExtractionResult,
    descriptors: Mapping[int, ContourDescriptor],
    profile: Mapping[str, Any] | None,
    output_path: Path | str,
    max_vertices_per_polygon: int = 400,
) -> Path:
    """Mengekspor poligon kontur patch beserta atribut fisiknya ke file GeoJSON (EPSG:4326)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    transform = profile.get("transform") if profile else None
    crs = profile.get("crs") if profile else None

    features: list[dict[str, Any]] = []
    for rec in feature_result.records:
        desc = descriptors.get(rec.patch_id)
        if desc is None or len(desc.contour_global) < 3:
            continue

        pts = desc.contour_global
        # Subsampling ringan bila jumlah titik kontur terlalu besar agar ukuran GeoJSON ringkas
        if len(pts) > max_vertices_per_polygon:
            idx = np.linspace(0, len(pts) - 1, max_vertices_per_polygon, dtype=int)
            pts = pts[idx]

        rows = pts[:, 0].astype(np.float64) + 0.5
        cols = pts[:, 1].astype(np.float64) + 0.5

        if transform is not None:
            xs = transform.c + cols * transform.a + rows * transform.b
            ys = transform.f + cols * transform.d + rows * transform.e
            if crs is not None and rio_transform_coords is not None:
                try:
                    lons, lats = rio_transform_coords(crs, "EPSG:4326", xs.tolist(), ys.tolist())
                    ring = [[round(float(x), 6), round(float(y), 6)] for x, y in zip(lons, lats)]
                except Exception:  # pragma: no cover
                    ring = [[round(float(x), 3), round(float(y), 3)] for x, y in zip(xs, ys)]
            else:
                ring = [[round(float(x), 3), round(float(y), 3)] for x, y in zip(xs, ys)]
        else:
            ring = [[float(c), float(r)] for r, c in zip(rows, cols)]

        if ring[0] != ring[-1]:
            ring.append(ring[0])

        props = {
            "patch_id": int(rec.patch_id),
            "area_ha": round(float(rec.area_ha), 4),
            "area_m2": round(float(rec.area_m2), 2),
            "perimeter_m": round(float(rec.perimeter_m), 2),
            "perimeter_km": round(float(rec.perimeter_km), 4),
            "compactness": round(float(rec.compactness), 4),
            "obb_rectangularity": round(float(rec.obb_rectangularity), 4),
            "solidity": round(float(rec.solidity), 4),
            "eccentricity": round(float(rec.eccentricity), 4),
            "major_axis_m": round(float(rec.major_axis_m), 2),
            "minor_axis_m": round(float(rec.minor_axis_m), 2),
            "regularity_class": rec.regularity_class,
            "size_class": rec.size_class,
            "delta_ndvi_mean": round(float(rec.delta_ndvi_mean), 4) if np.isfinite(rec.delta_ndvi_mean) else None,
            "glcm_contrast": round(float(rec.glcm_contrast), 4),
            "glcm_homogeneity": round(float(rec.glcm_homogeneity), 4),
            "lbp_entropy": round(float(rec.lbp_entropy), 4),
            "orthogonal_ratio": round(float(desc.orthogonal_ratio), 4),
            "fd_low_freq_energy_ratio": round(float(desc.fd_low_freq_energy_ratio), 4),
        }

        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )

    fc = {
        "type": "FeatureCollection",
        "name": f"wanam_land_clearing_{feature_result.method_name.lower().replace(' ', '_')}",
        "attribution": COPERNICUS_ATTRIBUTION,
        "features": features,
    }
    out.write_text(json.dumps(fc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 6.5 Visualisasi Kartografis Peta Hasil, Kontur & Distribusi Fitur
# ---------------------------------------------------------------------------


def _require_matplotlib() -> None:
    if plt is None:
        raise ImportError("Library 'matplotlib' belum terpasang. Pasang dengan: pip install matplotlib")


def _compute_map_extent_km(
    shape: tuple[int, int],
    profile: Mapping[str, Any] | None,
    pixel_size_m: float,
) -> tuple[list[float], str, str]:
    """Menentukan extent peta [xmin, xmax, ymin, ymax] dalam kilometer relatif atau UTM km."""
    h, w = shape
    if profile and profile.get("transform") is not None:
        tr = profile["transform"]
        x0 = float(tr.c) / 1_000.0
        x1 = float(tr.c + w * tr.a) / 1_000.0
        y1 = float(tr.f) / 1_000.0
        y0 = float(tr.f + h * tr.e) / 1_000.0
        crs_str = str(profile.get("crs", "UTM"))
        return [x0, x1, y0, y1], f"Easting (km, {crs_str})", f"Northing (km, {crs_str})"
    return (
        [0.0, w * pixel_size_m / 1_000.0, 0.0, h * pixel_size_m / 1_000.0],
        "Jarak Timur–Barat (km)",
        "Jarak Utara–Selatan (km)",
    )


def _add_scalebar_and_north_arrow(
    ax: Any,
    extent_km: Sequence[float],
    bar_length_km: float = 5.0,
) -> None:
    """Menambahkan scale bar fisik (km) dan panah utara (North Arrow) ke sumbu peta."""
    x0, x1, y0, y1 = extent_km
    width_km = abs(x1 - x0)
    height_km = abs(y1 - y0)

    # Pilih panjang scale bar proporsional (~20-25% lebar peta)
    if bar_length_km > 0.35 * width_km:
        bar_length_km = max(1.0, round(width_km * 0.25))

    # Scale bar di sudut kiri bawah
    sx = x0 + 0.05 * width_km
    sy = y0 + 0.055 * height_km
    bar_h = 0.014 * height_km

    # Latar belakang semi-transparan agar scale bar kontras di atas citra satelit
    bg_pad_x = 0.015 * width_km
    bg_pad_y = 0.018 * height_km
    ax.add_patch(
        mpatches.Rectangle(
            (sx - bg_pad_x, sy - bg_pad_y),
            bar_length_km + 2 * bg_pad_x,
            bar_h + 2.8 * bg_pad_y,
            facecolor="black",
            alpha=0.58,
            edgecolor="white",
            linewidth=0.7,
            zorder=8,
        )
    )
    # Dua segmen hitam-putih
    half = bar_length_km / 2.0
    ax.add_patch(
        mpatches.Rectangle((sx, sy), half, bar_h, facecolor="white", edgecolor="black", linewidth=0.6, zorder=9)
    )
    ax.add_patch(
        mpatches.Rectangle((sx + half, sy), half, bar_h, facecolor="#222222", edgecolor="white", linewidth=0.6, zorder=9)
    )
    ax.text(sx, sy + bar_h + 0.008 * height_km, "0", color="white", fontsize=8, fontweight="bold", ha="center", zorder=10)
    ax.text(
        sx + half,
        sy + bar_h + 0.008 * height_km,
        f"{half:g}",
        color="white",
        fontsize=8,
        fontweight="bold",
        ha="center",
        zorder=10,
    )
    ax.text(
        sx + bar_length_km,
        sy + bar_h + 0.008 * height_km,
        f"{bar_length_km:g} km",
        color="white",
        fontsize=8,
        fontweight="bold",
        ha="center",
        zorder=10,
    )

    # Panah Utara di sudut kanan atas
    nx = x1 - 0.065 * width_km
    ny_bot = y1 - 0.145 * height_km
    ny_top = y1 - 0.055 * height_km
    ax.annotate(
        "",
        xy=(nx, ny_top),
        xytext=(nx, ny_bot),
        arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.4", color="white", lw=2.0),
        zorder=10,
    )
    ax.text(
        nx,
        ny_top + 0.012 * height_km,
        "U",
        color="white",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.55, edgecolor="none"),
        zorder=10,
    )


def _rc_to_extent_km(
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
    extent_km: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Memetakan koordinat piksel (row, col) ke koordinat plot `extent_km`."""
    h, w = shape
    x0, x1, y0, y1 = extent_km
    xs = x0 + (np.asarray(cols, dtype=np.float64) + 0.5) / w * (x1 - x0)
    ys = y1 - (np.asarray(rows, dtype=np.float64) + 0.5) / h * (y1 - y0)
    return xs, ys


def plot_land_clearing_map(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    feature_result: FeatureExtractionResult,
    representation: RepresentationResult,
    output_path: Path | str | None = None,
    annotate_top_n: int = 8,
    dpi: int = 200,
) -> Any:
    """Membuat peta hasil kartografis pembukaan lahan (Before vs After + Overlay Kontur).

    Mencakup elemen wajib rubrik dosen:
      - Citra True Color Before (2024) dan After (2026) dengan overlay kontur patch
      - Pewarnaan patch berdasarkan kelas ukuran fisik (ha)
      - Anotasi ID & luas (ha) untuk patch-patch terbesar
      - Legenda lengkap (kelas ukuran, awan/tidak valid, badan air)
      - Scale bar fisik (km), Panah Utara, grid koordinat, dan atribusi Copernicus
    """
    _require_matplotlib()

    rgb_before = np.clip(preprocessed.rgb_before_stretched, 0.0, 1.0)
    rgb_after = np.clip(preprocessed.rgb_after_stretched, 0.0, 1.0)
    shape = rgb_after.shape[:2]
    extent_km, xlabel, ylabel = _compute_map_extent_km(
        shape, preprocessed.profile, feature_result.pixel_size_m
    )

    # Palet warna jelas & ramah buta warna untuk kelas ukuran (ha)
    size_colors: dict[str, tuple[float, float, float]] = {
        "< 1 ha": (1.00, 0.92, 0.23),      # Kuning terang
        "1–5 ha": (1.00, 0.65, 0.00),      # Oranye
        "5–20 ha": (0.95, 0.26, 0.21),     # Merah
        "20–100 ha": (0.85, 0.11, 0.55),   # Magenta
        ">= 100 ha": (0.00, 0.90, 0.95),   # Sian terang (kontras tinggi pada blok raksasa)
    }

    # Bangun lapisan overlay semi-transparan berdasarkan kelas ukuran
    labels = segmentation.otsu_labels if "otsu" in feature_result.method_name.lower() else segmentation.adaptive_labels
    overlay_rgba = np.zeros((*shape, 4), dtype=np.float32)
    for rec in feature_result.records:
        col = size_colors.get(rec.size_class, (1.0, 0.0, 0.0))
        sub = labels[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1] == rec.patch_id
        overlay_rgba[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1, 0][sub] = col[0]
        overlay_rgba[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1, 1][sub] = col[1]
        overlay_rgba[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1, 2][sub] = col[2]
        overlay_rgba[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1, 3][sub] = 0.40

    # Tandai piksel awan/invalid (abu-abu muda tipis) & badan air (biru)
    cloud_invalid = ~preprocessed.common_valid_mask
    overlay_rgba[cloud_invalid] = (0.75, 0.75, 0.75, 0.45)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8.2), constrained_layout=True)

    # Panel Kiri: Citra Before (2024)
    axes[0].imshow(rgb_before, extent=extent_km, origin="upper")
    axes[0].set_title(
        f"Citra Sebelum ({preprocessed.before_id})\nKondisi Tutupan Lahan Awal (True Color p2–p98)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_xlabel(xlabel, fontsize=9.5)
    axes[0].set_ylabel(ylabel, fontsize=9.5)
    axes[0].grid(color="white", alpha=0.25, linestyle="--", linewidth=0.5)
    _add_scalebar_and_north_arrow(axes[0], extent_km, bar_length_km=5.0)

    # Panel Kanan: Citra After (2026) + Overlay Patch & Kontur Moore-Neighbor
    axes[1].imshow(rgb_after, extent=extent_km, origin="upper")
    axes[1].imshow(overlay_rgba, extent=extent_km, origin="upper")

    for rec in feature_result.records:
        desc = representation.descriptors.get(rec.patch_id)
        if desc is None or len(desc.contour_global) < 3:
            continue
        pts = np.vstack([desc.contour_global, desc.contour_global[0:1]])
        xs, ys = _rc_to_extent_km(pts[:, 0], pts[:, 1], shape, extent_km)
        col = size_colors.get(rec.size_class, (1.0, 0.0, 0.0))
        lw = 1.35 if rec.area_ha >= 20.0 else 0.75
        axes[1].plot(xs, ys, color=col, linewidth=lw, alpha=0.95)

    # Anotasi top-N patch terbesar
    for rank, rec in enumerate(feature_result.records[:annotate_top_n], start=1):
        cx_arr, cy_arr = _rc_to_extent_km(
            np.array([rec.centroid_row]), np.array([rec.centroid_col]), shape, extent_km
        )
        axes[1].text(
            float(cx_arr[0]),
            float(cy_arr[0]),
            f"#{rec.patch_id}\n({rec.area_ha:.1f} ha)",
            color="white",
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.68, edgecolor="white", lw=0.6),
            zorder=11,
        )

    summary = representation.aoi_summary
    axes[1].set_title(
        f"Peta Hasil Pembukaan Lahan ({preprocessed.after_id}) — {feature_result.method_name}\n"
        f"Total: {summary['total_cleared_area_ha']:,.2f} ha ({summary['total_cleared_area_km2']:.2f} km²) | "
        f"{summary['n_patches']} Patch | Batas: {summary['total_perimeter_km']:.1f} km",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel(xlabel, fontsize=9.5)
    axes[1].set_ylabel(ylabel, fontsize=9.5)
    axes[1].grid(color="white", alpha=0.25, linestyle="--", linewidth=0.5)
    _add_scalebar_and_north_arrow(axes[1], extent_km, bar_length_km=5.0)

    # Legenda bersama di bawah panel peta
    legend_handles = [
        mpatches.Patch(facecolor=col, edgecolor=col, alpha=0.75, label=f"Patch {lbl}")
        for lbl, col in size_colors.items()
    ]
    legend_handles.append(
        mpatches.Patch(facecolor=(0.75, 0.75, 0.75), edgecolor="gray", alpha=0.65, label="Awan / Tidak Valid (SCL)")
    )
    legend_handles.append(
        Line2D([0], [0], color="white", lw=1.4, label="Kontur Luar (Moore-Neighbor)")
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#1e1e1e",
        edgecolor="#555555",
        labelcolor="white",
        fontsize=9,
        bbox_to_anchor=(0.5, -0.075),
    )

    fig.suptitle(
        "Peta Deteksi & Representasi Kontur Pembukaan Lahan Food Estate Wanam, Merauke (2024–2026)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.11,
        f"Atribusi Data: {COPERNICUS_ATTRIBUTION} | Resolusi Piksel: {feature_result.pixel_size_m:.2f} m (1 piksel ≈ {feature_result.pixel_area_m2/10_000:.4f} ha)",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_contour_descriptors_gallery(
    preprocessed: PreprocessedPair,
    feature_result: FeatureExtractionResult,
    representation: RepresentationResult,
    top_n: int = 4,
    output_path: Path | str | None = None,
    dpi: int = 180,
) -> Any:
    """Memvisualisasikan kontur, rekonstruksi Fourier, Signature, dan Chain Code untuk top-N patch."""
    _require_matplotlib()

    recs = feature_result.records[: min(top_n, len(feature_result.records))]
    if not recs:
        raise ValueError("Tidak ada patch untuk divisualisasikan.")

    rgb_after = np.clip(preprocessed.rgb_after_stretched, 0.0, 1.0)
    h_img, w_img = rgb_after.shape[:2]

    fig, axes = plt.subplots(len(recs), 3, figsize=(15.5, 4.1 * len(recs)), constrained_layout=True)
    if len(recs) == 1:
        axes = np.asarray([axes])

    dir_labels = ["0(E)", "1(NE)", "2(N)", "3(NW)", "4(W)", "5(SW)", "6(S)", "7(SE)"]

    for idx, rec in enumerate(recs):
        desc = representation.descriptors[rec.patch_id]

        # Kolom 1: Zoom citra True Color + Kontur Asli + Rekonstruksi Fourier M=8 & M=16
        pad = max(12, int(0.12 * max(rec.bbox_r1 - rec.bbox_r0, rec.bbox_c1 - rec.bbox_c0)))
        r0 = max(0, rec.bbox_r0 - pad)
        c0 = max(0, rec.bbox_c0 - pad)
        r1 = min(h_img, rec.bbox_r1 + pad)
        c1 = min(w_img, rec.bbox_c1 + pad)

        ax0 = axes[idx, 0]
        ax0.imshow(rgb_after[r0:r1, c0:c1])
        pts_local = np.vstack([desc.contour_global, desc.contour_global[0:1]])
        ax0.plot(
            pts_local[:, 1] - c0,
            pts_local[:, 0] - r0,
            color="#00f5ff",
            lw=1.6,
            label="Kontur Asli (Moore)",
        )
        rec8 = reconstruct_contour_from_fourier(desc.fourier_fft, 8, desc.centroid_row, desc.centroid_col)
        rec8 = np.vstack([rec8, rec8[0:1]])
        ax0.plot(
            rec8[:, 1] - c0,
            rec8[:, 0] - r0,
            color="#ffea00",
            lw=1.3,
            linestyle="--",
            label=f"Fourier M=8 (RMSE {desc.fd_recon_rmse_8_m:.1f} m)",
        )
        rec16 = reconstruct_contour_from_fourier(desc.fourier_fft, 16, desc.centroid_row, desc.centroid_col)
        rec16 = np.vstack([rec16, rec16[0:1]])
        ax0.plot(
            rec16[:, 1] - c0,
            rec16[:, 0] - r0,
            color="#ff3d68",
            lw=1.1,
            linestyle=":",
            label=f"Fourier M=16 (RMSE {desc.fd_recon_rmse_16_m:.1f} m)",
        )
        ax0.plot(rec.centroid_col - c0, rec.centroid_row - r0, "w+", markersize=8, markeredgewidth=1.8)
        ax0.set_title(
            f"Patch #{rec.patch_id}: {rec.area_ha:.2f} ha | Keliling {rec.perimeter_km:.2f} km\n"
            f"{rec.regularity_class} (OBB Rect={rec.obb_rectangularity:.2f}, C={rec.compactness:.2f})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax0.legend(loc="lower right", fontsize=7.5, framealpha=0.75)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Kolom 2: Boundary Signature (Jarak Radial Ternormalisasi)
        ax1 = axes[idx, 1]
        ax1.plot(desc.signature_angles_deg, desc.signature_radii_norm, color="#1976d2", lw=1.8)
        ax1.axhline(1.0, color="gray", linestyle="--", lw=1.0, label="Rerata (r = 1.0)")
        ax1.fill_between(
            desc.signature_angles_deg,
            desc.signature_radii_norm,
            1.0,
            alpha=0.18,
            color="#1976d2",
        )
        ax1.set_xlim(0, 360)
        ax1.set_xlabel("Posisi Sepanjang Kontur (°)", fontsize=8.5)
        ax1.set_ylabel("Radius Ternormalisasi (r / r̄)", fontsize=8.5)
        ax1.set_title(
            f"Boundary Signature — CV Radial = {desc.radial_cv:.3f}\n"
            f"Energi Fourier Rendah (M≤16) = {desc.fd_low_freq_energy_ratio*100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax1.grid(alpha=0.3)
        ax1.legend(loc="upper right", fontsize=7.5)

        # Kolom 3: Histogram Arah Freeman Chain Code (8 Arah)
        ax2 = axes[idx, 2]
        bar_colors = ["#2e7d32" if i % 2 == 0 else "#ef6c00" for i in range(8)]
        ax2.bar(np.arange(8), desc.direction_histogram * 100.0, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax2.set_xticks(np.arange(8))
        ax2.set_xticklabels(dir_labels, fontsize=8)
        ax2.set_ylabel("Proporsi Langkah (%)", fontsize=8.5)
        ax2.set_title(
            f"Freeman 8-Direction Chain Code (N={len(desc.chain_code)} langkah)\n"
            f"Rasio Ortogonal (E/N/W/S) = {desc.orthogonal_ratio*100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax2.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Representasi Kontur, Boundary Signature, Freeman Chain Code & Rekonstruksi Fourier (Top Patch)",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(0.5, -0.015, f"Atribusi Data: {COPERNICUS_ATTRIBUTION}", ha="center", fontsize=8.5, style="italic")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_feature_analysis_summary(
    feature_result: FeatureExtractionResult,
    representation: RepresentationResult,
    output_path: Path | str | None = None,
    dpi: int = 180,
) -> Any:
    """Membuat ringkasan visual fitur bentuk, distribusi ukuran, spektral, dan tekstur."""
    _require_matplotlib()

    recs = feature_result.records
    size_dist = representation.size_distribution
    reg_dist = representation.regularity_distribution

    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)

    # 1. Distribusi Ukuran Patch: Jumlah Patch vs Total Luas (ha)
    ax0 = axes[0, 0]
    labels_sz = [d["size_class"] for d in size_dist]
    counts_sz = [d["n_patches"] for d in size_dist]
    areas_sz = [d["total_area_ha"] for d in size_dist]
    x = np.arange(len(labels_sz))
    w = 0.38
    b1 = ax0.bar(x - w / 2, counts_sz, width=w, color="#1565c0", label="Jumlah Patch")
    ax0.set_ylabel("Jumlah Patch", color="#1565c0", fontsize=9.5, fontweight="bold")
    ax0.set_ylim(0, max(counts_sz, default=1) * 1.24)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels_sz, fontsize=9)
    ax0_twin = ax0.twinx()
    b2 = ax0_twin.bar(x + w / 2, areas_sz, width=w, color="#d84315", alpha=0.85, label="Total Luas (ha)")
    ax0_twin.set_ylabel("Total Luas Terbuka (ha)", color="#d84315", fontsize=9.5, fontweight="bold")
    ax0_twin.set_ylim(0, max(areas_sz, default=1.0) * 1.24)
    ax0.set_title("Distribusi Ukuran Patch Pembukaan Lahan (Jumlah vs Luas ha)", fontsize=10.5, fontweight="bold")
    ax0.grid(axis="y", alpha=0.25)
    lines = [b1, b2]
    ax0.legend(lines, ["Jumlah Patch", "Total Luas (ha)"], loc="upper center", ncol=2, fontsize=8.5, framealpha=0.9)

    # 2. Scatter Keteraturan Bentuk: OBB Rectangularity vs Kompaktitas (ukuran = luas ha)
    ax1 = axes[0, 1]
    reg_palette = {
        "Beraturan (Blok Geometris)": "#2e7d32",
        "Semi-Beraturan": "#f9a825",
        "Koridor / Memanjang": "#6a1b9a",
        "Tidak Beraturan / Fragmentasi": "#c62828",
    }
    scatter_handles = []
    for cls, col in reg_palette.items():
        sub = [r for r in recs if r.regularity_class == cls]
        if not sub:
            continue
        sizes = [max(25.0, min(600.0, 22.0 * math.sqrt(r.area_ha) + 15.0)) for r in sub]
        ax1.scatter(
            [r.obb_rectangularity for r in sub],
            [r.compactness for r in sub],
            s=sizes,
            c=col,
            alpha=0.72,
            edgecolors="black",
            linewidths=0.5,
        )
        scatter_handles.append(
            Line2D(
                [0], [0], marker="o", color="w", label=f"{cls} (n={len(sub)})",
                markerfacecolor=col, markeredgecolor="black", markeredgewidth=0.6, markersize=7.5,
            )
        )
    ax1.axvline(0.65, color="#2e7d32", linestyle="--", lw=1.0, alpha=0.7)
    ax1.set_xlim(0.0, 1.05)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("OBB Rectangularity (Rasio Luas terhadap Kotak Pembatas Terorientasi)", fontsize=9)
    ax1.set_ylabel("Kompaktitas (Polsby–Popper 4πA / P²)", fontsize=9)
    ax1.set_title("Karakteristik Keteraturan Bentuk Patch (Ukuran Titik ∝ √Luas ha)", fontsize=10.5, fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(handles=scatter_handles, loc="upper left", fontsize=8, framealpha=0.9)

    # 3. Proporsi Luas & Jumlah menurut Kelas Keteraturan Bentuk
    ax2 = axes[1, 0]
    reg_labels = [d["regularity_class"].replace(" (", "\n(") for d in reg_dist]
    reg_area_pct = [d["area_pct"] for d in reg_dist]
    reg_cnt_pct = [d["patch_pct"] for d in reg_dist]
    xr = np.arange(len(reg_labels))
    ax2.bar(xr - 0.19, reg_cnt_pct, width=0.38, color="#455a64", label="% Jumlah Patch")
    ax2.bar(xr + 0.19, reg_area_pct, width=0.38, color="#00897b", label="% Total Luas (ha)")
    for i, (cp, ap) in enumerate(zip(reg_cnt_pct, reg_area_pct)):
        ax2.text(i - 0.19, cp + 1.0, f"{cp:.1f}%", ha="center", fontsize=8)
        ax2.text(i + 0.19, ap + 1.0, f"{ap:.1f}%", ha="center", fontsize=8)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(reg_labels, fontsize=8.5)
    ax2.set_ylim(0, max(max(reg_area_pct + reg_cnt_pct, default=50.0) + 12.0, 100.0))
    ax2.set_ylabel("Persentase (%)", fontsize=9.5)
    ax2.set_title("Proporsi Keteraturan Bentuk Petak (Berdasarkan Jumlah vs Luas)", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    # 4. Daya Pembeda Fitur Spektral & Tekstur (|Cohen's d| Cleared vs Intact)
    ax3 = axes[1, 1]
    sep = feature_result.class_separability
    if sep:
        names = [s["feature"] for s in sep][::-1]
        d_vals = [s["abs_cohen_d"] for s in sep][::-1]
        colors = ["#e65100" if "NDVI" in n or "Loss" in n else ("#283593" if "LBP" in n else "#00695c") for n in names]
        ax3.barh(names, d_vals, color=colors, edgecolor="black", linewidth=0.5)
        ax3.set_xlim(0.0, max(d_vals, default=1.0) * 1.15)
        for i, v in enumerate(d_vals):
            ax3.text(v + 0.06, i, f"{v:.2f}", va="center", fontsize=8.5, fontweight="bold")
        ax3.set_xlabel("|Cohen's d| (Lahan Terbuka vs Vegetasi Tetap)", fontsize=9)
        ax3.set_title("Daya Pembeda Fitur Spektral & Tekstur (Seleksi Fitur)", fontsize=10.5, fontweight="bold")
        ax3.grid(axis="x", alpha=0.3)
    else:
        # Fallback: scatter tekstur GLCM Contrast vs Homogeneity per patch
        ax3.scatter(
            [r.glcm_contrast for r in recs],
            [r.glcm_homogeneity for r in recs],
            c=[r.delta_ndvi_mean for r in recs],
            cmap="RdYlGn",
            alpha=0.8,
            edgecolors="black",
            linewidths=0.4,
        )
        ax3.set_xlabel("GLCM Contrast")
        ax3.set_ylabel("GLCM Homogeneity")
        ax3.set_title("Distribusi Tekstur GLCM per Patch")
        ax3.grid(alpha=0.3)

    fig.suptitle(
        f"Analisis Ekstraksi Fitur Bentuk, Spektral & Tekstur — {feature_result.method_name} (Wanam, Merauke)",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(0.5, -0.015, f"Atribusi Data: {COPERNICUS_ATTRIBUTION}", ha="center", fontsize=8.5, style="italic")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------
# Utilitas Penyimpanan CSV & Orchestrator Tahap 6 End-to-End
# ---------------------------------------------------------------------------


def _write_dict_rows_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def run_representation_pipeline(
    preprocessed: PreprocessedPair,
    segmentation: SegmentationResult,
    feature_result: FeatureExtractionResult,
    n_signature_samples: int = 128,
    n_fourier_harmonics: int = 32,
    output_tables_dir: Path | str | None = None,
    output_geojson_path: Path | str | None = None,
) -> RepresentationResult:
    """Menjalankan seluruh Tahap 6 (Representation & Description) secara end-to-end.

    Langkah:
      1. Ekstraksi kontur luar tiap patch dengan Moore-Neighbor Tracing (from scratch).
      2. Komputasi Freeman 8-Direction Chain Code & First Difference (from scratch).
      3. Komputasi Centroid-Distance Boundary Signature (from scratch).
      4. Komputasi Complex Fourier Descriptors & galat rekonstruksi (from scratch).
      5. Validasi silang kontur terhadap OpenCV / scikit-image.
      6. Penyusunan tabel atribut satuan fisik (ha, m2, m, km) & ringkasan AOI.
      7. (Opsional) Simpan tabel CSV & poligon vektor GeoJSON.
    """
    is_otsu = "otsu" in feature_result.method_name.lower()
    labels = np.asarray(
        segmentation.otsu_labels if is_otsu else segmentation.adaptive_labels,
        dtype=np.int32,
    )
    dx_m, dy_m, _ = extract_pixel_resolution_m(
        preprocessed.profile, fallback_pixel_area_m2=feature_result.pixel_area_m2
    )
    pixel_size_m = 0.5 * (dx_m + dy_m)

    descriptors: dict[int, ContourDescriptor] = {}
    for rec in feature_result.records:
        sub_mask = labels[rec.bbox_r0 : rec.bbox_r1, rec.bbox_c0 : rec.bbox_c1] == rec.patch_id
        contour = trace_outer_contour_scratch(sub_mask, row_offset=rec.bbox_r0, col_offset=rec.bbox_c0)
        cc = freeman_chain_code_scratch(contour, dx_m=dx_m, dy_m=dy_m)
        sig_ang, sig_rad, rad_cv = compute_boundary_signature_scratch(
            contour,
            centroid_row=rec.centroid_row,
            centroid_col=rec.centroid_col,
            n_samples=n_signature_samples,
        )
        fd = compute_fourier_descriptors_scratch(
            contour,
            centroid_row=rec.centroid_row,
            centroid_col=rec.centroid_col,
            n_samples=n_signature_samples,
            n_harmonics=n_fourier_harmonics,
            pixel_size_m=pixel_size_m,
        )

        descriptors[rec.patch_id] = ContourDescriptor(
            patch_id=rec.patch_id,
            contour_global=contour,
            chain_code=cc["chain_code"],
            first_difference=cc["first_difference"],
            chain_length_px=cc["chain_length_px"],
            chain_length_m=cc["chain_length_m"],
            chain_length_km=cc["chain_length_km"],
            direction_histogram=cc["direction_histogram"],
            orthogonal_ratio=cc["orthogonal_ratio"],
            signature_angles_deg=sig_ang,
            signature_radii_norm=sig_rad,
            radial_cv=rad_cv,
            fourier_fft=fd["fft_coeffs"],
            fourier_magnitudes_norm=fd["magnitudes_norm"],
            fd_low_freq_energy_ratio=fd["low_freq_energy_ratio"],
            fd_recon_rmse_8_m=fd["recon_rmse_8_m"],
            fd_recon_rmse_16_m=fd["recon_rmse_16_m"],
            centroid_row=rec.centroid_row,
            centroid_col=rec.centroid_col,
        )

    attribute_rows = build_physical_attribute_table(feature_result, descriptors)
    aoi_summary, size_dist, reg_dist = build_aoi_summaries(
        feature_result, descriptors, analysis_mask=segmentation.analysis_mask
    )
    library_checks = validate_contours_against_library(
        labels=labels,
        records=feature_result.records,
        descriptors=descriptors,
        top_n=10,
    )

    if output_tables_dir is not None:
        tdir = Path(output_tables_dir)
        suffix = "otsu" if is_otsu else "adaptive"
        _write_dict_rows_csv(attribute_rows, tdir / f"patch_attributes_{suffix}.csv")
        _write_dict_rows_csv([aoi_summary], tdir / f"aoi_summary_{suffix}.csv")
        _write_dict_rows_csv(size_dist, tdir / f"size_distribution_{suffix}.csv")
        _write_dict_rows_csv(reg_dist, tdir / f"regularity_distribution_{suffix}.csv")
        if feature_result.sensitivity_glcm:
            _write_dict_rows_csv(feature_result.sensitivity_glcm, tdir / f"glcm_sensitivity_{suffix}.csv")
        if feature_result.class_separability:
            _write_dict_rows_csv(feature_result.class_separability, tdir / f"feature_separability_{suffix}.csv")

    if output_geojson_path is not None:
        export_patches_geojson(
            feature_result=feature_result,
            descriptors=descriptors,
            profile=preprocessed.profile,
            output_path=output_geojson_path,
        )

    return RepresentationResult(
        method_name=feature_result.method_name,
        descriptors=descriptors,
        attribute_rows=attribute_rows,
        aoi_summary=aoi_summary,
        size_distribution=size_dist,
        regularity_distribution=reg_dist,
        library_checks=library_checks,
    )


if __name__ == "__main__":
    print("Modul Tahap 6 (src/representation.py) siap digunakan.")
    print("Fungsi utama: run_representation_pipeline(preprocessed, segmentation, feature_result)")
