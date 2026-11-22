"""Tahap 2: Dataset Exploration

Menghitung statistik channel, histogram, deteksi cloud/blank pixel,
dan perbandingan temporal antara citra sebelum dan sesudah.

Ditulis oleh: Anggota 1 (Pengumpulan Data & Preprocessing Citra)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.plot import show_hist
import matplotlib.pyplot as plt


@dataclass
class BandStats:
    """Statistik deskriptif untuk satu band citra."""
    band_name: str
    min: float
    max: float
    mean: float
    std: float
    median: float
    pct_2: float
    pct_98: float
    nodata_count: int
    valid_count: int


@dataclass
class CloudStats:
    """Statistik deteksi cloud berdasarkan SCL band (Sentinel-2 L2A)."""
    total_pixels: int
    cloud_pixels: int
    cloud_percentage: float
    cloud_shadow_pixels: int
    cirrus_pixels: int


def read_band(path: Path, band_index: int = 1) -> np.ndarray:
    """Membaca satu band dari file GeoTIFF menggunakan rasterio."""
    with rasterio.open(path) as src:
        data = src.read(band_index).astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        data = np.where(data == nodata, np.nan, data)
    return data


def compute_band_stats(data: np.ndarray, band_name: str) -> BandStats:
    """Menghitung statistik deskriptif dari array band citra."""
    valid = data[~np.isnan(data)]
    if valid.size == 0:
        return BandStats(
            band_name=band_name,
            min=np.nan, max=np.nan, mean=np.nan, std=np.nan,
            median=np.nan, pct_2=np.nan, pct_98=np.nan,
            nodata_count=int(np.isnan(data).sum()), valid_count=0,
        )
    return BandStats(
        band_name=band_name,
        min=float(np.min(valid)),
        max=float(np.max(valid)),
        mean=float(np.mean(valid)),
        std=float(np.std(valid)),
        median=float(np.median(valid)),
        pct_2=float(np.percentile(valid, 2)),
        pct_98=float(np.percentile(valid, 98)),
        nodata_count=int(np.isnan(data).sum()),
        valid_count=int(valid.size),
    )


def detect_cloud_from_scl(scl_path: Path) -> CloudStats:
    """
    Deteksi cloud menggunakan band SCL (Scene Classification Layer)
    dari Sentinel-2 L2A.

    Kode SCL relevan:
      3 = Cloud shadow
      8 = Cloud medium probability
      9 = Cloud high probability
      10 = Thin cirrus
    """
    with rasterio.open(scl_path) as src:
        scl = src.read(1).astype(np.int16)
    total = scl.size
    cloud_mask = np.isin(scl, [8, 9])
    cirrus_mask = scl == 10
    shadow_mask = scl == 3
    return CloudStats(
        total_pixels=int(total),
        cloud_pixels=int(cloud_mask.sum()),
        cloud_percentage=float(cloud_mask.sum() / total * 100),
        cloud_shadow_pixels=int(shadow_mask.sum()),
        cirrus_pixels=int(cirrus_mask.sum()),
    )


def plot_histogram(data: np.ndarray, band_name: str, save_path: Optional[Path] = None) -> None:
    """Membuat dan menyimpan histogram untuk satu band citra."""
    valid = data[~np.isnan(data)]
    plt.figure(figsize=(8, 4))
    plt.hist(valid, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    plt.title(f"Histogram — {band_name}")
    plt.xlabel("Reflectance value")
    plt.ylabel("Pixel count")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def compare_temporal(
    before_path: Path,
    after_path: Path,
    band_index: int = 1,
    band_name: str = "Band",
    save_path: Optional[Path] = None,
) -> None:
    """Membuat plot perbandingan temporal (before vs after) untuk satu band."""
    before = read_band(before_path, band_index)
    after = read_band(after_path, band_index)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    vmin = np.nanmin([before.min(), after.min()])
    vmax = np.nanmax([before.max(), after.max()])

    im0 = axes[0].imshow(before, cmap="RdYlGn", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"Before — {band_name}")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(after, cmap="RdYlGn", vmin=vmin, vmax=vmax)
    axes[1].set_title(f"After — {band_name}")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def explore_scene(scene_path: Path, band_names: list[str]) -> list[BandStats]:
    """
    Mengeksplorasi satu scene Sentinel-2/Landsat:
    membaca semua band yang ditentukan dan menghitung statistik masing-masing.
    """
    stats: list[BandStats] = []
    with rasterio.open(scene_path) as src:
        count = src.count
        for i, name in enumerate(band_names, start=1):
            if i > count:
                break
            data = read_band(scene_path, i)
            stats.append(compute_band_stats(data, name))
    return stats


if __name__ == "__main__":
    print("Modul exploration siap digunakan.")
    print("Contoh:")
    print("  stats = explore_scene(Path('data/raw/S2_before.tif'), ['B2', 'B3', 'B4', 'B8'])")
    print("  for s in stats: print(s)")