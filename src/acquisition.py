"""Tahap 1: Image Acquisition

Mengelola unduhan dan pemotongan citra satelit (Sentinel-2 / Landsat 8-9)
untuk area Food Estate Merauke, periode sebelum dan sesudah pembukaan lahan.

Ditulis oleh: Anggota 1 (Pengumpulan Data & Preprocessing Citra)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AOI:
    """Area of Interest untuk Food Estate Merauke."""
    name: str
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @property
    def geojson(self) -> dict:
        return {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [self.min_lon, self.min_lat],
                    [self.max_lon, self.min_lat],
                    [self.max_lon, self.max_lat],
                    [self.min_lon, self.max_lat],
                    [self.min_lon, self.min_lat],
                ]],
            },
            "properties": {"name": self.name},
        }


@dataclass(frozen=True)
class Acquisition:
    """Metadata satu tanggal akuisisi citra."""
    date: str          # YYYY-MM-DD
    satellite: str     # "Sentinel-2" atau "Landsat-8/9"
    path: Path         # Lokasi file citra yang sudah diunduh
    bands: list[str]   # Channel yang digunakan, misal ["B4", "B3", "B2", "B8"]


# Contoh AOI Food Estate Merauke (koordinat placeholder — perlu diperbaiki)
MERAUKE_AOI = AOI(
    name="Food Estate Merauke",
    min_lon=140.0,
    min_lat=-8.5,
    max_lon=140.2,
    max_lat=-8.3,
)

if __name__ == "__main__":
    print("Modul acquisition siap digunakan.")
    print(f"AOI: {MERAUKE_AOI.name}")
    print(f"GeoJSON: {MERAUKE_AOI.geojson}")